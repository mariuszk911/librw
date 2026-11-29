#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <proto/ogles2.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "rwogles2.h"
#include "ogles2shader.h"

namespace rw {
namespace ogles2 {

// ---------------------------------------------------------------------------
// Logging & stats
// ---------------------------------------------------------------------------

void
ogles2Log(const char *fmt, ...)
{
	char buf[256];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	rwogles2HostLog(buf);
}

Ogles2StatsAccum ogles2RenderStats;
int ogles2StatsEnabled = 0;

extern "C" void
rwogles2StatsEnable(int on)
{
	ogles2StatsEnabled = on ? 1 : 0;
	if(!ogles2StatsEnabled){
		unsigned int maxTex = ogles2RenderStats.last.maxTextureSize;
		memset(&ogles2RenderStats, 0, sizeof(ogles2RenderStats));
		ogles2RenderStats.last.maxTextureSize = maxTex;
		ogles2RenderStats.cur.maxTextureSize = maxTex;
	}
}

extern "C" void
rwogles2GetFrameStats(RwOgles2Stats *out)
{
	if(out == nil)
		return;
	*out = ogles2RenderStats.last;
}

// ---------------------------------------------------------------------------
// Context, display modes & globals
// ---------------------------------------------------------------------------

#define MAX_VIDEOMODES 64

struct VideoModeEntry
{
	int32 width;
	int32 height;
	int32 depth;
	uint32 flags;
	unsigned long modeID;
};

static VideoModeEntry g_modes[MAX_VIDEOMODES];
static int32 g_numModes = 0;
static int32 g_currMode = 0;
static bool  g_modesEnumerated = false;

extern "C" {
	BOOL OGLES2Open(void);
	void OGLES2Close(void);
}

static void *g_ctx = NULL;
static void *g_window = NULL;

float32 camView[16];
float32 camProj[16];
float32 camVP[16];
float32 camFogStart = 10.0f;
float32 camFogEnd = 100.0f;
int32   presentWidth = 640;
int32   presentHeight = 480;
uint32  whiteTex = 0;
uint32  frameSerial = 1;

RenderStateCache rsCache;

extern "C" void *
rwogles2GetWindowHandle(void)
{
	return g_window;
}

static void
enumerateVideoModes(void)
{
	if(g_modesEnumerated)
		return;
	g_modesEnumerated = true;

	int widths[MAX_VIDEOMODES];
	int heights[MAX_VIDEOMODES];
	unsigned long modeIDs[MAX_VIDEOMODES];
	int n = rwogles2HostGetModes(widths, heights, modeIDs, MAX_VIDEOMODES);
	g_numModes = 0;
	for(int i = 0; i < n && g_numModes < MAX_VIDEOMODES; i++){
		g_modes[g_numModes].width = widths[i];
		g_modes[g_numModes].height = heights[i];
		g_modes[g_numModes].depth = 32;
		g_modes[g_numModes].flags = VIDEOMODEEXCLUSIVE;
		g_modes[g_numModes].modeID = modeIDs[i];
		g_numModes++;
	}
	if(g_numModes == 0){
		g_modes[0].width = 640;
		g_modes[0].height = 480;
		g_modes[0].depth = 32;
		g_modes[0].flags = 0;
		g_modes[0].modeID = 0;
		g_numModes = 1;
	}
}

// ---------------------------------------------------------------------------
// Global GL state mirror
// ---------------------------------------------------------------------------

static uint32 appliedProg = 0;
static uint32 appliedVbo = 0;
static uint32 appliedIbo = 0;
static uint32 appliedAttribMask = 0;
static int    appliedBlend = -1;
static uint32 appliedSrcFactor = 0;
static uint32 appliedDstFactor = 0;
static int    appliedDepthTest = -1;
static uint32 appliedDepthFunc = 0;
static int    appliedDepthMask = -1;
static int    appliedCullEnable = -1;
static uint32 appliedCullFace = 0;
static int32  lastVpW = -1, lastVpH = -1;

void
resetGLStateCache(void)
{
	appliedProg = 0;
	appliedVbo = 0;
	appliedIbo = 0;
	appliedAttribMask = 0;
	appliedBlend = -1;
	appliedSrcFactor = 0;
	appliedDstFactor = 0;
	appliedDepthTest = -1;
	appliedDepthFunc = 0;
	appliedDepthMask = -1;
	appliedCullEnable = -1;
	appliedCullFace = 0;
	lastVpW = -1;
	lastVpH = -1;
	invalidateAttribCache(0);
	resetTextureCache();
}

void
bindProgram(uint32 prog)
{
	if(appliedProg == prog)
		return;
	appliedProg = prog;
	glUseProgram(prog);
	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.stateChanges++;
}

void
bindVBO(uint32 vbo)
{
	if(appliedVbo == vbo)
		return;
	appliedVbo = vbo;
	glBindBuffer(GL_ARRAY_BUFFER, vbo);
}

void
bindIBO(uint32 ibo)
{
	if(appliedIbo == ibo)
		return;
	appliedIbo = ibo;
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
}

void
setAttribMask(uint32 mask)
{
	uint32 diff = appliedAttribMask ^ mask;
	if(diff == 0)
		return;
	for(uint32 i = 0; i < 6; i++){
		uint32 bit = 1u << i;
		if(diff & bit){
			if(mask & bit)
				glEnableVertexAttribArray(i);
			else
				glDisableVertexAttribArray(i);
		}
	}
	appliedAttribMask = mask;
}

void
setBlendEnabled(int on)
{
	on = on ? 1 : 0;
	if(appliedBlend == on)
		return;
	appliedBlend = on;
	if(on)
		glEnable(GL_BLEND);
	else
		glDisable(GL_BLEND);
	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.stateChanges++;
}

void
setBlendFunc(uint32 src, uint32 dst)
{
	if(appliedSrcFactor == src && appliedDstFactor == dst)
		return;
	appliedSrcFactor = src;
	appliedDstFactor = dst;
	glBlendFunc(src, dst);
}

void
setDepthTest(int on)
{
	on = on ? 1 : 0;
	if(appliedDepthTest == on)
		return;
	appliedDepthTest = on;
	if(on)
		glEnable(GL_DEPTH_TEST);
	else
		glDisable(GL_DEPTH_TEST);
	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.stateChanges++;
}

void
setDepthFunc(uint32 func)
{
	if(appliedDepthFunc == func)
		return;
	appliedDepthFunc = func;
	glDepthFunc(func);
}

void
setDepthMask(int on)
{
	on = on ? 1 : 0;
	if(appliedDepthMask == on)
		return;
	appliedDepthMask = on;
	glDepthMask(on ? GL_TRUE : GL_FALSE);
}

void
setCullMode(int mode)
{
	if(mode == CULLNONE){
		if(appliedCullEnable != 0){
			appliedCullEnable = 0;
			glDisable(GL_CULL_FACE);
		}
		return;
	}
	if(appliedCullEnable != 1){
		appliedCullEnable = 1;
		glEnable(GL_CULL_FACE);
	}
	uint32 face = (mode == CULLBACK) ? GL_BACK : GL_FRONT;
	if(appliedCullFace != face){
		appliedCullFace = face;
		glCullFace(face);
	}
}

// ---------------------------------------------------------------------------
// Render states
// ---------------------------------------------------------------------------

static uint32
mapBlend(int32 rwBlend)
{
	switch(rwBlend){
	case BLENDZERO:         return GL_ZERO;
	case BLENDONE:          return GL_ONE;
	case BLENDSRCCOLOR:     return GL_SRC_COLOR;
	case BLENDINVSRCCOLOR:  return GL_ONE_MINUS_SRC_COLOR;
	case BLENDSRCALPHA:     return GL_SRC_ALPHA;
	case BLENDINVSRCALPHA:  return GL_ONE_MINUS_SRC_ALPHA;
	case BLENDDESTALPHA:    return GL_DST_ALPHA;
	case BLENDINVDESTALPHA: return GL_ONE_MINUS_DST_ALPHA;
	case BLENDDESTCOLOR:    return GL_DST_COLOR;
	case BLENDINVDESTCOLOR: return GL_ONE_MINUS_DST_COLOR;
	case BLENDSRCALPHASAT:  return GL_SRC_ALPHA_SATURATE;
	default:                return GL_ONE;
	}
}

static Raster *currentTextureRaster = nil;
static int32 currentFilterMode = Texture::NEAREST;
static int32 currentAddressU = Texture::WRAP;
static int32 currentAddressV = Texture::WRAP;
static int32 currentAlphaTestFunc = ALPHAGREATEREQUAL;
static int32 currentZTest = 1;
static int32 currentZWrite = 1;
static uint32 currentFogColorInt = 0;
static int32 currentVertexAlpha = 0;
static int32 currentSrcBlend = BLENDSRCALPHA;
static int32 currentDstBlend = BLENDINVSRCALPHA;
static int32 currentCullMode = CULLNONE;

static void
updateAlphaTest(void)
{
	rsCache.alphaTestEnable = (rsCache.alphaRef > 0 && currentAlphaTestFunc != ALPHAALWAYS);
	rsCache.alphaRefNorm = rsCache.alphaRef / 255.0f;
}

static void
bindRenderStateTexture(void)
{
	if(currentTextureRaster){
		Texture tmp;
		memset(&tmp, 0, sizeof(tmp));
		tmp.raster = currentTextureRaster;
		tmp.filterAddressing =
			(currentFilterMode & 0xFF) |
			((currentAddressU & 0xF) << 8) |
			((currentAddressV & 0xF) << 12);
		setTexture(0, &tmp);
	}else{
		setTexture(0, nil);
	}
}

static void
updateDepthState(void)
{
	if(currentZTest){
		setDepthTest(1);
		setDepthFunc(GL_LEQUAL);
		setDepthMask(currentZWrite ? 1 : 0);
	}else if(currentZWrite){
		// Radar mask: ztest off, zwrite on requires GL_DEPTH_TEST enabled + GL_ALWAYS.
		setDepthTest(1);
		setDepthFunc(GL_ALWAYS);
		setDepthMask(1);
	}else{
		setDepthTest(0);
		setDepthMask(0);
	}
}

void
setRenderState(int32 state, void *value)
{
	uint32 v = (uint32)(uintptr)value;
	switch(state){
	case TEXTURERASTER:
		if((Raster*)value != currentTextureRaster){
			im2dFlush();
			currentTextureRaster = (Raster*)value;
			bindRenderStateTexture();
		}
		break;
	case TEXTUREADDRESS:
		if((int32)v != currentAddressU || (int32)v != currentAddressV){
			im2dFlush();
			currentAddressU = (int32)v;
			currentAddressV = (int32)v;
			if(currentTextureRaster) bindRenderStateTexture();
		}
		break;
	case TEXTUREADDRESSU:
		if((int32)v != currentAddressU){
			im2dFlush();
			currentAddressU = (int32)v;
			if(currentTextureRaster) bindRenderStateTexture();
		}
		break;
	case TEXTUREADDRESSV:
		if((int32)v != currentAddressV){
			im2dFlush();
			currentAddressV = (int32)v;
			if(currentTextureRaster) bindRenderStateTexture();
		}
		break;
	case TEXTUREFILTER:
		if((int32)v != currentFilterMode){
			im2dFlush();
			currentFilterMode = (int32)v;
			if(currentTextureRaster) bindRenderStateTexture();
		}
		break;
	case ZTESTENABLE:
		if((int32)v != currentZTest){
			im2dFlush();
			currentZTest = (int32)v;
			rsCache.zTest = currentZTest;
			updateDepthState();
		}
		break;
	case ZWRITEENABLE:
		if((int32)v != currentZWrite){
			im2dFlush();
			currentZWrite = (int32)v;
			rsCache.zWrite = currentZWrite;
			updateDepthState();
		}
		break;
	case VERTEXALPHA:
		if((int32)v != currentVertexAlpha){
			im2dFlush();
			currentVertexAlpha = (int32)v;
			rsCache.vertexAlpha = currentVertexAlpha;
			setBlendEnabled(currentVertexAlpha);
		}
		break;
	case SRCBLEND:
		if((int32)v != currentSrcBlend){
			im2dFlush();
			currentSrcBlend = (int32)v;
			rsCache.srcBlend = currentSrcBlend;
			setBlendFunc(mapBlend(currentSrcBlend), mapBlend(currentDstBlend));
		}
		break;
	case DESTBLEND:
		if((int32)v != currentDstBlend){
			im2dFlush();
			currentDstBlend = (int32)v;
			rsCache.dstBlend = currentDstBlend;
			setBlendFunc(mapBlend(currentSrcBlend), mapBlend(currentDstBlend));
		}
		break;
	case FOGENABLE:
		rsCache.fogEnable = (int32)v;
		break;
	case FOGCOLOR:
		currentFogColorInt = v;
		rsCache.fogColor[0] = ((v) & 0xFF) / 255.0f;
		rsCache.fogColor[1] = ((v >> 8) & 0xFF) / 255.0f;
		rsCache.fogColor[2] = ((v >> 16) & 0xFF) / 255.0f;
		rsCache.fogColor[3] = ((v >> 24) & 0xFF) / 255.0f;
		break;
	case CULLMODE:
		currentCullMode = (int32)v;
		rsCache.cullMode = currentCullMode;
		setCullMode(currentCullMode);
		break;
	case ALPHATESTFUNC:
		if((int32)v != currentAlphaTestFunc){
			im2dFlush();
			currentAlphaTestFunc = (int32)v;
			updateAlphaTest();
		}
		break;
	case ALPHATESTREF:
		if((int32)v != rsCache.alphaRef){
			im2dFlush();
			rsCache.alphaRef = (int32)v;
			updateAlphaTest();
		}
		break;
	default:
		break;
	}
}

void *
getRenderState(int32 state)
{
	switch(state){
	case TEXTURERASTER:      return currentTextureRaster;
	case TEXTUREADDRESS:     return (void*)(uintptr)currentAddressU;
	case TEXTUREADDRESSU:    return (void*)(uintptr)currentAddressU;
	case TEXTUREADDRESSV:    return (void*)(uintptr)currentAddressV;
	case TEXTUREFILTER:      return (void*)(uintptr)currentFilterMode;
	case ZTESTENABLE:        return (void*)(uintptr)currentZTest;
	case ZWRITEENABLE:       return (void*)(uintptr)currentZWrite;
	case VERTEXALPHA:        return (void*)(uintptr)currentVertexAlpha;
	case SRCBLEND:           return (void*)(uintptr)currentSrcBlend;
	case DESTBLEND:          return (void*)(uintptr)currentDstBlend;
	case FOGENABLE:          return (void*)(uintptr)rsCache.fogEnable;
	case FOGCOLOR:           return (void*)(uintptr)currentFogColorInt;
	case CULLMODE:           return (void*)(uintptr)currentCullMode;
	case ALPHATESTFUNC:      return (void*)(uintptr)currentAlphaTestFunc;
	case ALPHATESTREF:       return (void*)(uintptr)rsCache.alphaRef;
	default:                 return nil;
	}
}

// ---------------------------------------------------------------------------
// Camera beginUpdate / endUpdate / clearCamera / showRaster
// ---------------------------------------------------------------------------

static void
setViewport(Raster *fb)
{
	int32 w = fb ? fb->width : presentWidth;
	int32 h = fb ? fb->height : presentHeight;
	if(w != lastVpW || h != lastVpH){
		glViewport(0, 0, w, h);
		lastVpW = w;
		lastVpH = h;
	}
}

static void
mulMat4(float32 out[16], const float32 a[16], const float32 b[16]);

static void
beginUpdate(Camera *cam)
{
	im2dFlush();
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	camView[0]  = -inv.right.x;
	camView[1]  =  inv.right.y;
	camView[2]  =  inv.right.z;
	camView[3]  =  0.0f;
	camView[4]  = -inv.up.x;
	camView[5]  =  inv.up.y;
	camView[6]  =  inv.up.z;
	camView[7]  =  0.0f;
	camView[8]  = -inv.at.x;
	camView[9]  =  inv.at.y;
	camView[10] =  inv.at.z;
	camView[11] =  0.0f;
	camView[12] = -inv.pos.x;
	camView[13] =  inv.pos.y;
	camView[14] =  inv.pos.z;
	camView[15] =  1.0f;
	memcpy(&cam->devView, camView, sizeof(RawMatrix));

	float32 invwx = 1.0f / cam->viewWindow.x;
	float32 invwy = 1.0f / cam->viewWindow.y;
	float32 invz = 1.0f / (cam->farPlane - cam->nearPlane);
	camProj[0] = invwx;
	camProj[1] = 0.0f;
	camProj[2] = 0.0f;
	camProj[3] = 0.0f;
	camProj[4] = 0.0f;
	camProj[5] = invwy;
	camProj[6] = 0.0f;
	camProj[7] = 0.0f;
	camProj[8] = cam->viewOffset.x * invwx;
	camProj[9] = cam->viewOffset.y * invwy;
	camProj[12] = -camProj[8];
	camProj[13] = -camProj[9];
	if(cam->projection == Camera::PERSPECTIVE){
		camProj[10] = (cam->farPlane + cam->nearPlane) * invz;
		camProj[11] = 1.0f;
		camProj[14] = -2.0f * cam->nearPlane * cam->farPlane * invz;
		camProj[15] = 0.0f;
	}else{
		camProj[10] = 2.0f * invz;
		camProj[11] = 0.0f;
		camProj[14] = -(cam->farPlane + cam->nearPlane) * invz;
		camProj[15] = 1.0f;
	}
	memcpy(&cam->devProj, camProj, sizeof(RawMatrix));
	mulMat4(camVP, camProj, camView);

	presentWidth = cam->frameBuffer->parent->width;
	presentHeight = cam->frameBuffer->parent->height;
	setViewport(cam->frameBuffer);

	camFogStart = cam->fogPlane;
	camFogEnd = cam->farPlane;
}

static void
endUpdate(Camera *cam)
{
	(void)cam;
}

static void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	(void)cam;
	im2dFlush();
	GLbitfield mask = 0;
	if(mode & Camera::CLEARIMAGE)
		mask |= GL_COLOR_BUFFER_BIT;
	if(mode & Camera::CLEARZ)
		mask |= GL_DEPTH_BUFFER_BIT;
	if(mask == 0)
		return;
	glClearColor(col->red / 255.0f, col->green / 255.0f,
	             col->blue / 255.0f, col->alpha / 255.0f);
	if(mask & GL_DEPTH_BUFFER_BIT)
		setDepthMask(1);
	glClear(mask);
	if(mask & GL_DEPTH_BUFFER_BIT)
		updateDepthState();
}

static void
showRaster(Raster *raster, uint32 flags)
{
	(void)raster;
	(void)flags;
	im2dFlush();
	if(ogles2StatsEnabled){
		ogles2RenderStats.last = ogles2RenderStats.cur;
		unsigned int maxTex = ogles2RenderStats.cur.maxTextureSize;
		memset(&ogles2RenderStats.cur, 0, sizeof(ogles2RenderStats.cur));
		ogles2RenderStats.cur.maxTextureSize = maxTex;
	}
	frameSerial++;
	aglSwapBuffers();
}

// ---------------------------------------------------------------------------
// Im2D / Im3D
// ---------------------------------------------------------------------------

static GLuint im2dVbo = 0;
static GLuint im2dIbo = 0;
static GLuint im3dVbo = 0;
static GLuint im3dIbo = 0;
static Im2DVertex tmpIm2dBuf[3];

static GLenum
mapPrimType(PrimitiveType primType)
{
	switch(primType){
	case PRIMTYPELINELIST:     return GL_LINES;
	case PRIMTYPEPOLYLINE:     return GL_LINE_STRIP;
	case PRIMTYPETRILIST:      return GL_TRIANGLES;
	case PRIMTYPETRISTRIP:     return GL_TRIANGLE_STRIP;
	case PRIMTYPETRIFAN:       return GL_TRIANGLE_FAN;
	default:                   return GL_POINTS;
	}
}

static int32
im2DOpen(void)
{
	glGenBuffers(1, &im2dVbo);
	glGenBuffers(1, &im2dIbo);
	return 1;
}

static void
im2DClose(void)
{
	if(im2dVbo){ glDeleteBuffers(1, &im2dVbo); im2dVbo = 0; }
	if(im2dIbo){ glDeleteBuffers(1, &im2dIbo); im2dIbo = 0; }
}

#define IM2D_BATCH_CAP 2048
static Im2DVertex im2dBatch[IM2D_BATCH_CAP];
static int32 im2dBatchCount = 0;

void
im2dFlush(void)
{
	if(im2dBatchCount <= 0)
		return;

	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;

	bindProgram(g_progs[PROG_IM2D].prog);
	setUniformIm2DXform(PROG_IM2D,
	                    2.0f / (float)presentWidth, -2.0f / (float)presentHeight,
	                    -1.0f, 1.0f);
	setUniformAlphaRef(PROG_IM2D, rsCache.alphaTestEnable ? rsCache.alphaRefNorm : 0.0f);
	setCullMode(CULLNONE);
	updateDepthState();

	bindRenderStateTexture();

	bindVBO(im2dVbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(im2dBatchCount * sizeof(Im2DVertex)),
	             im2dBatch, GL_STREAM_DRAW);
	invalidateAttribCache(0);
	setAttribMask((1u << ATTRIB_POS) | (1u << ATTRIB_COLOR) | (1u << ATTRIB_TEXCOORDS0));
	glVertexAttribPointer(ATTRIB_POS, 3, GL_FLOAT, GL_FALSE, sizeof(Im2DVertex), (void*)0);
	glVertexAttribPointer(ATTRIB_COLOR, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Im2DVertex), (void*)16);
	glVertexAttribPointer(ATTRIB_TEXCOORDS0, 2, GL_FLOAT, GL_FALSE, sizeof(Im2DVertex), (void*)20);

	glDrawArrays(GL_TRIANGLES, 0, im2dBatchCount);

	if(ogles2StatsEnabled){
		ogles2RenderStats.cur.im2dUs += rwogles2HostMicros() - t0;
		ogles2RenderStats.cur.drawCalls++;
		ogles2RenderStats.cur.verts += (unsigned int)im2dBatchCount;
	}
	im2dBatchCount = 0;
}

static void
im2DSubmit(PrimitiveType primType, const Im2DVertex *verts, int32 numVertices,
           const void *indices, int32 numIndices)
{
	if(rwogles2GetOptions()->batchIm2d &&
	   (primType == PRIMTYPETRILIST || primType == PRIMTYPETRISTRIP || primType == PRIMTYPETRIFAN)){
		int32 tris = 0;
		if(indices != nil && numIndices > 0){
			if(primType == PRIMTYPETRILIST) tris = numIndices / 3;
			else if(numIndices >= 3) tris = numIndices - 2;
		}else{
			if(primType == PRIMTYPETRILIST) tris = numVertices / 3;
			else if(numVertices >= 3) tris = numVertices - 2;
		}
		int32 need = tris * 3;
		if(need > 0 && need <= IM2D_BATCH_CAP){
			if(im2dBatchCount + need > IM2D_BATCH_CAP)
				im2dFlush();
			Im2DVertex *dst = im2dBatch + im2dBatchCount;
			const uint16 *idx = (const uint16*)indices;
			if(primType == PRIMTYPETRILIST){
				if(idx){
					for(int32 i = 0; i < need; i++)
						dst[i] = verts[idx[i]];
				}else{
					memcpy(dst, verts, (size_t)need * sizeof(Im2DVertex));
				}
			}else if(primType == PRIMTYPETRISTRIP){
				for(int32 t = 0; t < tris; t++){
					int32 i0 = t, i1 = (t & 1) ? (t + 2) : (t + 1), i2 = (t & 1) ? (t + 1) : (t + 2);
					dst[t*3 + 0] = verts[idx ? idx[i0] : i0];
					dst[t*3 + 1] = verts[idx ? idx[i1] : i1];
					dst[t*3 + 2] = verts[idx ? idx[i2] : i2];
				}
			}else{ /* PRIMTYPETRIFAN */
				for(int32 t = 0; t < tris; t++){
					dst[t*3 + 0] = verts[idx ? idx[0] : 0];
					dst[t*3 + 1] = verts[idx ? idx[t + 1] : (t + 1)];
					dst[t*3 + 2] = verts[idx ? idx[t + 2] : (t + 2)];
				}
			}
			im2dBatchCount += need;
			return;
		}
	}

	im2dFlush();
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;

	bindProgram(g_progs[PROG_IM2D].prog);
	setUniformIm2DXform(PROG_IM2D,
	                    2.0f / (float)presentWidth, -2.0f / (float)presentHeight,
	                    -1.0f, 1.0f);
	setUniformAlphaRef(PROG_IM2D, rsCache.alphaTestEnable ? rsCache.alphaRefNorm : 0.0f);
	setCullMode(CULLNONE);
	updateDepthState();

	bindRenderStateTexture();

	bindVBO(im2dVbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(numVertices * sizeof(Im2DVertex)),
	             verts, GL_STREAM_DRAW);
	invalidateAttribCache(0);
	setAttribMask((1u << ATTRIB_POS) | (1u << ATTRIB_COLOR) | (1u << ATTRIB_TEXCOORDS0));
	glVertexAttribPointer(ATTRIB_POS, 3, GL_FLOAT, GL_FALSE, sizeof(Im2DVertex), (void*)0);
	glVertexAttribPointer(ATTRIB_COLOR, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Im2DVertex), (void*)16);
	glVertexAttribPointer(ATTRIB_TEXCOORDS0, 2, GL_FLOAT, GL_FALSE, sizeof(Im2DVertex), (void*)20);

	GLenum mode = mapPrimType(primType);
	if(indices != nil && numIndices > 0){
		bindIBO(im2dIbo);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(numIndices * sizeof(uint16)),
		             indices, GL_STREAM_DRAW);
		glDrawRangeElements(mode, 0, (GLuint)(numVertices - 1), numIndices,
		                    GL_UNSIGNED_SHORT, (void*)0);
	}else{
		glDrawArrays(mode, 0, numVertices);
	}

	if(ogles2StatsEnabled){
		ogles2RenderStats.cur.im2dUs += rwogles2HostMicros() - t0;
		ogles2RenderStats.cur.drawCalls++;
		ogles2RenderStats.cur.verts += (unsigned int)(indices ? numIndices : numVertices);
	}
}

static void
im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2)
{
	(void)numVertices;
	Im2DVertex *v = (Im2DVertex*)vertices;
	tmpIm2dBuf[0] = v[vert1];
	tmpIm2dBuf[1] = v[vert2];
	im2DSubmit(PRIMTYPELINELIST, tmpIm2dBuf, 2, nil, 0);
}

static void
im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3)
{
	(void)numVertices;
	Im2DVertex *v = (Im2DVertex*)vertices;
	tmpIm2dBuf[0] = v[vert1];
	tmpIm2dBuf[1] = v[vert2];
	tmpIm2dBuf[2] = v[vert3];
	im2DSubmit(PRIMTYPETRILIST, tmpIm2dBuf, 3, nil, 0);
}

static void
im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices)
{
	if(numVertices <= 0) return;
	im2DSubmit(primType, (const Im2DVertex*)vertices, numVertices, nil, 0);
}

static void
im2DRenderIndexedPrimitive(PrimitiveType primType, void *vertices, int32 numVertices,
                           void *indices, int32 numIndices)
{
	if(numVertices <= 0 || numIndices <= 0) return;
	im2DSubmit(primType, (const Im2DVertex*)vertices, numVertices, indices, numIndices);
}

static const Im3DVertex *im3dVerts = nil;
static int32 im3dNumVerts = 0;
static float32 im3dMvp[16];

static int32
im3DOpen(void)
{
	glGenBuffers(1, &im3dVbo);
	glGenBuffers(1, &im3dIbo);
	return 1;
}

static void
im3DClose(void)
{
	if(im3dVbo){ glDeleteBuffers(1, &im3dVbo); im3dVbo = 0; }
	if(im3dIbo){ glDeleteBuffers(1, &im3dIbo); im3dIbo = 0; }
}

static void
mulMat4(float32 out[16], const float32 a[16], const float32 b[16])
{
	for(int col = 0; col < 4; col++){
		const float32 b0 = b[col*4 + 0];
		const float32 b1 = b[col*4 + 1];
		const float32 b2 = b[col*4 + 2];
		const float32 b3 = b[col*4 + 3];
		out[col*4 + 0] = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
		out[col*4 + 1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
		out[col*4 + 2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
		out[col*4 + 3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
	}
}

static void
im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	(void)flags;
	im2dFlush();
	im3dVerts = (const Im3DVertex*)vertices;
	im3dNumVerts = numVertices;

	if(world){
		RawMatrix w;
		convMatrix(&w, world);
		float32 mv[16];
		mulMat4(mv, camView, (const float32*)&w);
		mulMat4(im3dMvp, camProj, mv);
	}else{
		mulMat4(im3dMvp, camProj, camView);
	}

	bindVBO(im3dVbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(numVertices * sizeof(Im3DVertex)),
	             im3dVerts, GL_STREAM_DRAW);
}

static void
im3DSetupDraw(void)
{
	bindProgram(g_progs[PROG_IM3D].prog);
	setUniformMVP(PROG_IM3D, im3dMvp);
	setUniformFog(PROG_IM3D, camFogStart, camFogEnd,
	              rsCache.fogEnable ? 0.0f : 1.0f, rsCache.fogColor);
	setBlendEnabled(rsCache.vertexAlpha);
	setCullMode(rsCache.cullMode);
	bindVBO(im3dVbo);
	invalidateAttribCache(0);
	setAttribMask((1u << ATTRIB_POS) | (1u << ATTRIB_COLOR) | (1u << ATTRIB_TEXCOORDS0));
	glVertexAttribPointer(ATTRIB_POS, 3, GL_FLOAT, GL_FALSE, sizeof(Im3DVertex), (void*)0);
	glVertexAttribPointer(ATTRIB_COLOR, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Im3DVertex), (void*)24);
	glVertexAttribPointer(ATTRIB_TEXCOORDS0, 2, GL_FLOAT, GL_FALSE, sizeof(Im3DVertex), (void*)28);
	bindRenderStateTexture();
}

static void
im3DRenderPrimitive(PrimitiveType primType)
{
	if(im3dNumVerts <= 0) return;
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;
	im3DSetupDraw();
	glDrawArrays(mapPrimType(primType), 0, im3dNumVerts);
	if(ogles2StatsEnabled){
		ogles2RenderStats.cur.im3dUs += rwogles2HostMicros() - t0;
		ogles2RenderStats.cur.drawCalls++;
		ogles2RenderStats.cur.verts += (unsigned int)im3dNumVerts;
	}
}

static void
im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	if(im3dNumVerts <= 0 || numIndices <= 0) return;
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;
	im3DSetupDraw();
	bindIBO(im3dIbo);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(numIndices * sizeof(uint16)),
	             indices, GL_STREAM_DRAW);
	glDrawRangeElements(mapPrimType(primType), 0, (GLuint)(im3dNumVerts - 1),
	                    numIndices, GL_UNSIGNED_SHORT, (void*)0);
	if(ogles2StatsEnabled){
		ogles2RenderStats.cur.im3dUs += rwogles2HostMicros() - t0;
		ogles2RenderStats.cur.drawCalls++;
		ogles2RenderStats.cur.verts += (unsigned int)numIndices;
	}
}

static void
im3DEnd(void)
{
	im3dVerts = nil;
	im3dNumVerts = 0;
}

// ---------------------------------------------------------------------------
// Device open / init / close
// ---------------------------------------------------------------------------

static int
openDevice(EngineOpenParams *params)
{
	ogles2Log("ogles2: OGLES2Open()...");
	if(!OGLES2Open()){
		ogles2Log("OGLES2Open failed (ogles2.library v%d+ not found)", OGLES2_VERSION);
		return 0;
	}

	enumerateVideoModes();
	const RwOgles2Options *opt = rwogles2GetOptions();
	ULONG depthBits = (ULONG)(opt->depthBits == 24 ? 24 : 16);
	ULONG vsync = opt->vsync ? TRUE : FALSE;
	ULONG err = OGLES2_CCE_OK;

	g_ctx = NULL;
	g_window = NULL;

	if(params && params->window != nil){
		ogles2Log("ogles2: creating windowed context (win=%p depth=%lu vsync=%lu)",
		          params->window, (unsigned long)depthBits, (unsigned long)vsync);
		g_ctx = aglCreateContextTags2(&err,
			OGLES2_CCT_WINDOW, (ULONG)params->window,
			OGLES2_CCT_DEPTH, depthBits,
			OGLES2_CCT_STENCIL, 0,
			OGLES2_CCT_VSYNC, vsync,
			TAG_DONE);
		g_window = params->window;
	}else{
		int w = (params && params->width > 0) ? params->width : g_modes[g_currMode].width;
		int h = (params && params->height > 0) ? params->height : g_modes[g_currMode].height;
		unsigned long cands[32];
		int nc = rwogles2HostGetModeCandidates(w, h, cands, 32);
		ogles2Log("ogles2: probing %d mode candidate(s) for %dx%d (depth=%lu vsync=%lu)",
		          nc, w, h, (unsigned long)depthBits, (unsigned long)vsync);
		for(int i = 0; i < nc && g_ctx == NULL; i++){
			err = OGLES2_CCE_OK;
			g_ctx = aglCreateContextTags2(&err,
				OGLES2_CCT_MODEID, (ULONG)cands[i],
				OGLES2_CCT_DEPTH, depthBits,
				OGLES2_CCT_STENCIL, 0,
				OGLES2_CCT_VSYNC, vsync,
				TAG_DONE);
			if(g_ctx != NULL){
				ogles2Log("ogles2: accepted modeID 0x%lx", (unsigned long)cands[i]);
			}else{
				ogles2Log("ogles2: modeID 0x%lx rejected (err=%lu)",
				          (unsigned long)cands[i], (unsigned long)err);
			}
		}
		if(g_ctx == NULL){
			ogles2Log("ogles2: falling back to ogles2-owned %dx%d window", w, h);
			err = OGLES2_CCE_OK;
			g_ctx = aglCreateContextTags2(&err,
				OGLES2_CCT_PISTORM_WIDTH, (ULONG)w,
				OGLES2_CCT_PISTORM_HEIGHT, (ULONG)h,
				OGLES2_CCT_DEPTH, depthBits,
				OGLES2_CCT_STENCIL, 0,
				OGLES2_CCT_VSYNC, vsync,
				TAG_DONE);
		}
	}

	if(g_ctx == NULL){
		ogles2Log("aglCreateContextTags2 failed (err=%lu)", (unsigned long)err);
		OGLES2Close();
		return 0;
	}
	aglMakeCurrent(g_ctx);
	if(g_window == NULL){
		aglSetParamsTags2(OGLES2_CCT_PISTORM_GET_WINDOW, (ULONG)&g_window, TAG_DONE);
	}
	ogles2Log("ogles2: context ready (ctx=%p win=%p)", g_ctx, g_window);
	return 1;
}

static void
closeDevice(void)
{
	im2DClose();
	im3DClose();
	destroyShaders();
	if(whiteTex){
		glDeleteTextures(1, &whiteTex);
		whiteTex = 0;
	}
	if(g_ctx){
		aglMakeCurrent(NULL);
		aglDestroyContext(g_ctx);
		g_ctx = NULL;
	}
	OGLES2Close();
	g_window = NULL;
	resetGLStateCache();
}

static int
initDevice(void)
{
	resetGLStateCache();

	GLint maxTex = 1024;
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
	ogles2RenderStats.cur.maxTextureSize = (unsigned int)maxTex;
	ogles2RenderStats.last.maxTextureSize = (unsigned int)maxTex;
	ogles2RenderStats.cur.vertexArrays = 1;
	ogles2RenderStats.last.vertexArrays = 1;

	// Create 1x1 white fallback texture so untextured draws use the same shader.
	uint32 pixel = 0xFFFFFFFFu;
	glGenTextures(1, &whiteTex);
	glBindTexture(GL_TEXTURE_2D, whiteTex);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &pixel);

	if(!initShaders())
		return 0;
	if(!im2DOpen())
		return 0;
	if(!im3DOpen())
		return 0;

	memset(&rsCache, 0, sizeof(rsCache));
	rsCache.zTest = 1;
	rsCache.zWrite = 1;
	rsCache.srcBlend = BLENDSRCALPHA;
	rsCache.dstBlend = BLENDINVSRCALPHA;
	rsCache.cullMode = CULLNONE;
	setBlendEnabled(0);
	setBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	updateDepthState();
	setCullMode(CULLNONE);
	return 1;
}

static int
deviceSystem(DeviceReq req, void *arg, int32 n)
{
	switch(req){
	case DEVICEOPEN:
		return openDevice((EngineOpenParams*)arg);
	case DEVICECLOSE:
		closeDevice();
		return 1;
	case DEVICEINIT:
		return initDevice();
	case DEVICEFINALIZE:
		return 1;
	case DEVICEGETNUMSUBSYSTEMS:
		return 1;
	case DEVICEGETSUBSSYSTEMINFO: {
		SubSystemInfo *info = (SubSystemInfo*)arg;
		if(info){
			strncpy(info->name, "AmigaOS ogles2.library", sizeof(info->name) - 1);
			info->name[sizeof(info->name) - 1] = '\0';
		}
		return 1;
	}
	case DEVICEGETCURRENTVIDEOMODE:
		return g_currMode;
	case DEVICEGETNUMVIDEOMODES:
		enumerateVideoModes();
		return g_numModes;
	case DEVICEGETVIDEOMODEINFO: {
		enumerateVideoModes();
		VideoMode *vm = (VideoMode*)arg;
		if(vm && n >= 0 && n < g_numModes){
			vm->width = g_modes[n].width;
			vm->height = g_modes[n].height;
			vm->depth = g_modes[n].depth;
			vm->flags = g_modes[n].flags;
			return 1;
		}
		return 0;
	}
	case DEVICESETVIDEOMODE:
		enumerateVideoModes();
		if(n >= 0 && n < g_numModes){
			g_currMode = n;
			return 1;
		}
		return 0;
	case DEVICEGETCURRENTSUBSYSTEM:
		return 0;
	case DEVICESETSUBSYSTEM:
		return 1;
	default:
		return 0;
	}
}

// ---------------------------------------------------------------------------
// Driver registration
// ---------------------------------------------------------------------------

static void *
driverOpen(void *o, int32, int32)
{
	engine->driver[PLATFORM_OGLES2]->defaultPipeline = makeDefaultPipeline();
	engine->driver[PLATFORM_OGLES2]->rasterNativeOffset = nativeRasterOffset;
	engine->driver[PLATFORM_OGLES2]->rasterCreate = rasterCreate;
	engine->driver[PLATFORM_OGLES2]->rasterLock = rasterLock;
	engine->driver[PLATFORM_OGLES2]->rasterUnlock = rasterUnlock;
	engine->driver[PLATFORM_OGLES2]->rasterNumLevels = rasterNumLevels;
	engine->driver[PLATFORM_OGLES2]->imageFindRasterFormat = imageFindRasterFormat;
	engine->driver[PLATFORM_OGLES2]->rasterFromImage = rasterFromImage;
	engine->driver[PLATFORM_OGLES2]->rasterToImage = rasterToImage;
	return o;
}

static void *
driverClose(void *o, int32, int32)
{
	return o;
}

void
registerPlatformPlugins(void)
{
	Driver::registerPlugin(PLATFORM_OGLES2, 0, PLATFORM_OGLES2,
	                       driverOpen, driverClose);
	registerNativeRaster();
}

Device renderdevice = {
	-1.0f, 1.0f,
	ogles2::beginUpdate,
	ogles2::endUpdate,
	ogles2::clearCamera,
	ogles2::showRaster,
	nil,	// rasterRenderFast
	ogles2::setRenderState,
	ogles2::getRenderState,
	ogles2::im2DRenderLine,
	ogles2::im2DRenderTriangle,
	ogles2::im2DRenderPrimitive,
	ogles2::im2DRenderIndexedPrimitive,
	ogles2::im3DTransform,
	ogles2::im3DRenderPrimitive,
	ogles2::im3DRenderIndexedPrimitive,
	ogles2::im3DEnd,
	ogles2::deviceSystem,
};

}	// namespace ogles2
}	// namespace rw
