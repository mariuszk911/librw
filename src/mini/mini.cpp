#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stddef.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwrender.h"
#include "../rwengine.h"

// MiniGL via the PiStorm3D shared minigl.library 29.x (dispatch API); see
// mglapi.h. GL types/enums come from the SDK's <proto/minigl.h>.
#include "mglapi.h"

#include "rwmini.h"
#include "miniarray.h"

#define PLUGIN_ID 0

namespace rw {
namespace mini {

void
miniLog(const char *fmt, ...)
{
	char buf[320];
	va_list va;
	va_start(va, fmt);
	vsnprintf(buf, sizeof(buf), fmt, va);
	va_end(va);
	rwminiHostLog(buf);
}

// Lock the minigl.library display, retrying while the freshly opened fullscreen
// screen settles (the lock can fail before the screen is front).
static GLboolean
miniLock(void)
{
	int tries;
	for(tries = 0; tries < 50; tries++){
		if(mglLockDisplay())
			return GL_TRUE;
		rwminiHostFrontScreen();
		rwminiHostDelay(1);
	}
	miniLog("mini: miniLock: still unable to lock after %d tries", tries);
	return GL_FALSE;
}

MiniCaps miniCaps;

// Direct-fetch draw state (MGL_ARRAY_TRANSFORMATIONS). It is global GL state,
// so every client-array path must set it explicitly; the cache only skips a
// redundant GL call when consecutive draws agree. -1 means unknown: a fresh
// context does not document its default, so miniResetDirectArrays() forces the
// next path to issue the call instead of assuming "off".
static int miniDirectArrayState = -1;

void
miniResetDirectArrays(void)
{
	miniDirectArrayState = -1;
}

void
miniSetDirectArrays(int on)
{
	on = on != 0;
	if(on == miniDirectArrayState)
		return;
	miniDirectArrayState = on;
	if(on)
		glDisable(MGL_ARRAY_TRANSFORMATIONS);
	else
		glEnable(MGL_ARRAY_TRANSFORMATIONS);
}

static int appliedClientPos = -1;
static int appliedClientCol = -1;
static int appliedClientTex = -1;
static uint32 appliedMatrixMode = 0xFFFFFFFFu;

void
miniResetClientArrays(void)
{
	appliedClientPos = -1;
	appliedClientCol = -1;
	appliedClientTex = -1;
	appliedMatrixMode = 0xFFFFFFFFu;
}

void
miniSetMatrixMode(uint32 mode)
{
	if(mode != appliedMatrixMode){
		glMatrixMode((GLenum)mode);
		appliedMatrixMode = mode;
	}
}

void
miniSetClientArrays(int pos, int col, int tex)
{
	pos = pos != 0;
	col = col != 0;
	tex = tex != 0;
	if(pos != appliedClientPos){
		if(pos) glEnableClientState(GL_VERTEX_ARRAY);
		else glDisableClientState(GL_VERTEX_ARRAY);
		appliedClientPos = pos;
	}
	if(col != appliedClientCol){
		if(col) glEnableClientState(GL_COLOR_ARRAY);
		else glDisableClientState(GL_COLOR_ARRAY);
		appliedClientCol = col;
	}
	if(tex != appliedClientTex){
		if(tex) glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		else glDisableClientState(GL_TEXTURE_COORD_ARRAY);
		appliedClientTex = tex;
	}
}

// Per-frame render stats (rwministats.h). Collection is off by default: the
// render passes gate their counters and clock reads on miniStatsEnabled, so the
// shipping path never touches rwminiHostMicros(). showRaster publishes cur into
// last at the frame boundary.
MiniStatsAccum miniRenderStats;
int miniStatsEnabled;

// Static caps, resolved at DEVICEINIT from miniCaps and the chosen buffer sizes.
static unsigned int statsVertexBuf, statsTextureBuf;

// Layout pinned against the flat all-unsigned-int contract (68k ABI: no
// -malign-int, so 15 * 4 bytes and no padding).
static_assert(sizeof(RwMiniStats) == 60, "RwMiniStats layout changed");

void
miniStatsEnable(int on)
{
	miniStatsEnabled = on ? 1 : 0;
	miniStatsClearAll(&miniRenderStats);
}

void
miniStatsSnapshot(RwMiniStats *out)
{
	*out = miniRenderStats.last;
	out->maxTextureSize = (unsigned int)miniCaps.maxTextureSize;
	out->vertexBufferSize = statsVertexBuf;
	out->textureBufferSize = statsTextureBuf;
	out->vertexArrays = rwminiGetOptions()->vertexArrays ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Render state (RW -> fixed-function MiniGL). We keep the RW values so
// getRenderState can report them back; MiniGL is called immediately.
// ---------------------------------------------------------------------------

static Raster *currentTextureRaster;
static uint32 srcBlend = BLENDSRCALPHA;
static uint32 dstBlend = BLENDINVSRCALPHA;
static bool32 vertexAlpha;
static bool32 ztest = 1;
static bool32 zwrite = 1;
// Mirror of the depth state last pushed to MiniGL. GLDepthFunc/GLDepthMask are
// not cached by MiniGL (each is a W3D call), and applyDepthState() runs for
// every 2D primitive via im2DSetXform(), so only emit them on an actual change.
static int appliedDepthMode = -1;
static int appliedDepthMask = -1;
static bool32 fogEnable;
static uint32 fogColor = 0xFFFFFFFF;
static uint32 cullMode = CULLNONE;
static uint32 alphaTestFunc = ALPHAALWAYS;
static uint32 alphaTestRef = 0;
static uint8 addressU = Texture::WRAP;
static uint8 addressV = Texture::WRAP;
static uint8 filterMode = Texture::LINEAR;
static uint32 whiteTex;

// Mirrors of the GL state MiniGL does not cache itself. Each is only re-issued
// when the RW state actually changes; the renderCBs mutate blend through
// setBlendEnabled() so the blend mirror stays authoritative. Sentinels force
// the first application; initMiniGL() resets them to the state it pushes.
static int appliedBlend = -1;			// GL_BLEND enable (0/1)
static uint32 appliedBlendSrc = 0xFFFFFFFF, appliedBlendDst = 0xFFFFFFFF;
static int appliedFog = -1;			// GL_FOG enable (0/1)
static int appliedFogColorValid = 0;		// glFogfv issued at least once
static uint32 appliedFogColor = 0;
static int appliedCull = -1;			// cullMode last applied
static int appliedAlphaTest = -1;		// GL_ALPHA_TEST enable (0/1)
static uint32 appliedAlphaFunc = 0xFFFFFFFF;	// GL_* func last sent
static uint32 appliedAlphaRef = 0xFFFFFFFF;
static int appliedTex2D = -1;			// GL_TEXTURE_2D enable (0/1)

// A raster is safe to sample only when it has a GL name and glTexImage2D has
// defined its storage (rasterUnlock for a TEXTURE, the nil allocation at create
// time for NORMAL/CAMERATEXTURE). Everything else samples whiteTex. Keep this
// in one place: setTexture, TEXTURERASTER, TEXTUREADDRESS/FILTER re-apply and
// restoreTextureBinding must all agree on what is actually bound.
static inline bool32
textureRasterUsable(const MiniRaster *ras)
{
	return ras->texid != 0 && ras->hasStorage;
}

static inline uint32
textureNameToBind(const MiniRaster *ras)
{
	return textureRasterUsable(ras) ? ras->texid : whiteTex;
}

// 3D camera matrices, captured in beginUpdate(). MiniGL's fixed-function matrix
// stacks are global state; the 2D helpers (im2DSetXform) overwrite both the
// projection and the modelview with an ortho/identity pair. Any 2D draw between
// beginUpdate and a 3D draw (the sky/horizon gradient does this every frame)
// therefore leaves the world pass without a camera. These copies let
// applyCameraMatrices() restore the camera lazily before the next 3D draw.
static float32 mini3DView[16];
static float32 mini3DProj[16];
static bool32 mini3DValid = 0;
static bool32 mini2DDirty = 0;
// T4: true while the 2D ortho/identity pair is the current MiniGL transform.
// Set by im2DSetXform(); cleared by every 3D matrix load (setWorldMatrix /
// setViewMatrix / setProjectionMatrix) and on viewport changes, so the cached
// 2D transform is never reused after a 3D pass touched the matrix stacks.
static bool32 mini2DXformActive = 0;

// Push the RW zwrite state to the depth mask, but only when it changed: MiniGL
// does not cache GLDepthMask and applyDepthState() runs per 2D primitive.
static void
applyDepthMask(void)
{
	int mask = zwrite ? 1 : 0;
	if(mask != appliedDepthMask){
		glDepthMask(mask ? GL_TRUE : GL_FALSE);
		appliedDepthMask = mask;
	}
}

// Apply the RW depth state pair to MiniGL. OpenGL (and thus minigl.library)
// only updates the depth buffer while the depth test is enabled, so the RW
// idiom "ZWRITE on, ZTEST off" (used by CRadar::DrawRadarMask to stamp a depth
// mask for the circular radar cut-out) would otherwise write nothing. Keep the
// depth test enabled with GL_ALWAYS in that case, mirroring librw's gl3
// setDepthTest/setDepthWrite. Without this the radar map's square corners show
// through under the round frame.
static void
applyDepthState(void)
{
	int mode = miniDepthMode(ztest, zwrite);
	if(mode != appliedDepthMode){
		switch(mode){
		case MINI_DEPTH_LEQUAL:
			glEnable(GL_DEPTH_TEST);
			glDepthFunc(GL_LEQUAL);
			break;
		case MINI_DEPTH_ALWAYS:
			glEnable(GL_DEPTH_TEST);
			glDepthFunc(GL_ALWAYS);
			break;
		default:
			glDisable(GL_DEPTH_TEST);
			break;
		}
		appliedDepthMode = mode;
	}
	applyDepthMask();
}

static uint32 blendMap[] = {
	GL_ZERO,	// invalid
	GL_ZERO,	// BLENDZERO
	GL_ONE,		// BLENDONE
	GL_SRC_COLOR,	// BLENDSRCCOLOR
	GL_ONE_MINUS_SRC_COLOR,	// BLENDINVSRCCOLOR
	GL_SRC_ALPHA,	// BLENDSRCALPHA
	GL_ONE_MINUS_SRC_ALPHA,	// BLENDINVSRCALPHA
	GL_DST_ALPHA,	// BLENDDESTALPHA
	GL_ONE_MINUS_DST_ALPHA,	// BLENDINVDESTALPHA
	GL_DST_COLOR,	// BLENDDESTCOLOR
	GL_ONE_MINUS_DST_COLOR,	// BLENDINVDESTCOLOR
	GL_SRC_ALPHA_SATURATE,	// BLENDSRCALPHASAT
};

static int32 filterMapNoMip[] = {
	0, GL_NEAREST, GL_LINEAR,
	   GL_NEAREST, GL_LINEAR,
	   GL_NEAREST, GL_LINEAR
};
static int32 filterMapMip[] = {
	0, GL_NEAREST, GL_LINEAR,
	   GL_NEAREST_MIPMAP_NEAREST, GL_LINEAR_MIPMAP_NEAREST,
	   GL_NEAREST_MIPMAP_LINEAR, GL_LINEAR_MIPMAP_LINEAR
};
static int32 addressMap[] = {
	0, GL_REPEAT, GL_REPEAT,	// WRAP, MIRROR (no mirrored repeat in MiniGL)
	GL_CLAMP, GL_CLAMP,		// CLAMP, BORDER
};

static int32 primTypeMap[] = {
	GL_POINTS,	// invalid
	GL_LINES,
	GL_LINE_STRIP,
	GL_TRIANGLES,
	GL_TRIANGLE_STRIP,
	GL_TRIANGLE_FAN,
	GL_POINTS
};

// ---------------------------------------------------------------------------
// Cached fixed-function state
// ---------------------------------------------------------------------------
// MiniGL does not cache blend/cull/fog/alpha-test/texture-enable, and the
// engine (and the per-material renderCBs) set them far more often than they
// change -- e.g. every 2D sprite and every particle system. Mirror the last
// applied value so an unchanged state costs no GL call. Kept here (not inline)
// because setRenderState owns the RW mirrors and setBlendEnabled is called from
// minipipe.cpp, so there must be exactly one authority per state.

void
setBlendEnabled(int on)
{
	on = on ? 1 : 0;
	if(on != appliedBlend){
		if(on) glEnable(GL_BLEND);
		else glDisable(GL_BLEND);
		appliedBlend = on;
	}
}

static void
applyBlendFunc(void)
{
	if(srcBlend != appliedBlendSrc || dstBlend != appliedBlendDst){
		glBlendFunc(blendMap[srcBlend], blendMap[dstBlend]);
		appliedBlendSrc = srcBlend;
		appliedBlendDst = dstBlend;
	}
}

static void
applyCullMode(void)
{
	if((int)cullMode == appliedCull)
		return;
	if(cullMode == CULLNONE){
		glDisable(GL_CULL_FACE);
	}else{
		// Only toggle the enable when it is not already on; a face change on an
		// already-enabled cull just needs glCullFace.
		if(appliedCull == CULLNONE || appliedCull < 0)
			glEnable(GL_CULL_FACE);
		glCullFace(cullMode == CULLBACK ? GL_BACK : GL_FRONT);
	}
	appliedCull = (int)cullMode;
}

// Force culling off without disturbing the RW cull mirror: used by the 2D pass
// (sprites must not be back-face culled by a stale 3D state). A later
// SetCullMode() re-applies because cullMode and appliedCull then differ.
void
setCullNone(void)
{
	if(appliedCull == CULLNONE)
		return;
	glDisable(GL_CULL_FACE);
	appliedCull = CULLNONE;
}

static void
applyFogEnable(void)
{
	int on = fogEnable ? 1 : 0;
	if(on != appliedFog){
		if(on) glEnable(GL_FOG);
		else glDisable(GL_FOG);
		appliedFog = on;
	}
}

static void
applyFogColor(void)
{
	if(appliedFogColorValid && fogColor == appliedFogColor)
		return;
	GLfloat fc[4];
	fc[0] = (fogColor & 0xFF)/255.0f;
	fc[1] = ((fogColor>>8) & 0xFF)/255.0f;
	fc[2] = ((fogColor>>16) & 0xFF)/255.0f;
	fc[3] = ((fogColor>>24) & 0xFF)/255.0f;
	glFogfv(GL_FOG_COLOR, fc);
	appliedFogColor = fogColor;
	appliedFogColorValid = 1;
}

static void
applyAlphaTest(void)
{
	int on = alphaTestFunc != ALPHAALWAYS ? 1 : 0;
	uint32 func = alphaTestFunc == ALPHAGREATEREQUAL ? GL_GEQUAL :
	              alphaTestFunc == ALPHALESS ? GL_LESS : GL_ALWAYS;
	if(on != appliedAlphaTest){
		if(on) glEnable(GL_ALPHA_TEST);
		else glDisable(GL_ALPHA_TEST);
		appliedAlphaTest = on;
		appliedAlphaFunc = 0xFFFFFFFF;	// force func+ref re-apply below
	}
	// The comparison function/reference only matter while the test is enabled.
	if(on && (func != appliedAlphaFunc || alphaTestRef != appliedAlphaRef)){
		glAlphaFunc(func, alphaTestRef/255.0f);
		appliedAlphaFunc = func;
		appliedAlphaRef = alphaTestRef;
	}
}

// The enable is derived from the bound texture raster, so both setTexture and
// setRenderState(TEXTURERASTER) must keep currentTextureRaster up to date
// before calling this.
static void
applyTextureEnable(void)
{
	int on = currentTextureRaster != nil ? 1 : 0;
	if(on != appliedTex2D){
		if(on) glEnable(GL_TEXTURE_2D);
		else glDisable(GL_TEXTURE_2D);
		appliedTex2D = on;
	}
}

// Effective blending for 2D/direct draws, mirroring GL3's setRasterStage and
// setVertexAlpha (gl3device.cpp): blending is on when the caller asked for
// vertex alpha OR the bound texture has an alpha channel, and it is
// re-evaluated when either side changes. MINI needs the texture side here
// because CSprite2d binds the raster *after* CHud::Draw has cleared
// VERTEXALPHAENABLE: HUD weapon icons and other alpha sprites would otherwise
// render opaque. The 3D renderCBs decide per material via meshNeedsBlend()
// (vertex/material alpha) immediately after setTexture(); texture alpha is
// alpha-tested, matching GL3.
static void
applyTextureAlphaBlend(void)
{
	bool32 texAlpha = 0;
	if(currentTextureRaster != nil){
		MiniRaster *ras = GETMINIRASTEREXT(currentTextureRaster);
		// A storage-less raster samples the white texture (setTexture), which
		// is opaque, so it must not contribute texture alpha.
		texAlpha = textureRasterUsable(ras) && ras->hasAlpha;
	}
	setBlendEnabled(vertexAlpha || texAlpha);
}

// ---------------------------------------------------------------------------
// Texture binding
// ---------------------------------------------------------------------------

// MiniGL stores wrap/filter per texture object, but RenderWare exposes them as
// stage state: a TEXTURERASTER bind must inherit whatever was set by
// TEXTUREADDRESS/FILTER, and setTexture resets the stage from the texture.
// Applying only the texture's creation-time parameters left raster-bind users
// (CSprite2d and friends) on GL_REPEAT even when the frontend asked for CLAMP.
static void
applyTextureState(MiniRaster *ras)
{
	if(ras == nil)
		return;

	if(ras->filterMode != filterMode){
		ras->filterMode = filterMode;
		if(ras->numLevels > 1)
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filterMapMip[filterMode]);
		else
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filterMapNoMip[filterMode]);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filterMapNoMip[filterMode]);
	}
	if(ras->addressU != addressU){
		ras->addressU = addressU;
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, addressMap[addressU]);
	}
	if(ras->addressV != addressV){
		ras->addressV = addressV;
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, addressMap[addressV]);
	}
}

static void
applyCurrentTextureState(void)
{
	if(currentTextureRaster == nil)
		return;
	MiniRaster *ras = GETMINIRASTEREXT(currentTextureRaster);
	if(textureRasterUsable(ras))
		applyTextureState(ras);
}

void
setTexture(int32 stage, Texture *tex)
{
	if(stage != 0)
		return;	// multi-texture handled in MatFX
	if(tex == nil || tex->raster == nil){
		currentTextureRaster = nil;
		applyTextureEnable();
		return;
	}
	Raster *raster = tex->raster;
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	// A Raster::TEXTURE gets its texid at creation but its storage only in
	// rasterUnlock() (via rasterFromImage); a CAMERATEXTURE gets storage from
	// the nil allocation in rasterCreateTexture. Sampling a TEXTURE with a GL
	// name but no storage is the unlock-before-use violation. Dummy/missing
	// textures have no dimensions (or are explicitly DONTALLOCATE), are
	// deliberately storage-less and render white below.
	bool32 usable = textureRasterUsable(ras);
#ifdef DEBUG
	// Debug-only: the release path deliberately falls back to whiteTex, so an
	// engine loading-order slip must not abort a shipping build (the Amiga
	// build does not define NDEBUG, so a bare assert would be live there).
	assert(usable || ras->texid == 0 || raster->width == 0 || raster->height == 0 ||
	       (raster->flags & Raster::DONTALLOCATE));
#endif
	currentTextureRaster = raster;
	applyTextureEnable();
	// No GL name/storage (dummy/missing/not yet uploaded): sample the white
	// texture rather than an incomplete one, mirroring
	// setRenderState(TEXTURERASTER). Per-raster stage state is meaningless for
	// it, so do not apply it.
	glBindTexture(GL_TEXTURE_2D, textureNameToBind(ras));
	if(miniStatsEnabled)
		miniRenderStats.cur.texBinds++;

	addressU = tex->getAddressU();
	addressV = tex->getAddressV();
	filterMode = tex->getFilter();
	if(usable)
		applyTextureState(ras);
	// Deliberately no applyTextureAlphaBlend() here: setTexture is only used by
	// the 3D material loops, which set GL_BLEND from meshNeedsBlend() right
	// after this call. Toggling it here would defeat their per-renderCB
	// lastBlend dedup (a same-blend next mesh would keep the toggled value).
	// The 2D path binds through setRenderState(TEXTURERASTER), which does
	// re-evaluate the effective blend.
}

// A backend texture upload/copy binds its own texture (and may unbind to 0),
// leaving MiniGL's actual stage-0 binding out of sync with the RW state mirror.
// Re-issue the mirrored binding instead of clearing it: im2DSubmit and
// getRenderState(TEXTURERASTER) depend on currentTextureRaster as RW state.
void
restoreTextureBinding(void)
{
	if(currentTextureRaster == nil){
		glBindTexture(GL_TEXTURE_2D, 0);
		applyTextureEnable();
		applyTextureAlphaBlend();
		return;
	}
	MiniRaster *ras = GETMINIRASTEREXT(currentTextureRaster);
	applyTextureEnable();
	glBindTexture(GL_TEXTURE_2D, textureNameToBind(ras));
	if(textureRasterUsable(ras))
		applyTextureState(ras);
	// An upload can turn a storage-less (white-fallback) raster into a real
	// alpha texture; re-evaluate the effective blend so a draw that keeps using
	// this mirror without re-binding does not keep the fallback's blend state.
	// Safe here: restore is only called outside the 3D per-mesh blend loops.
	applyTextureAlphaBlend();
}

// The raster is going away (destroyNativeRaster). If the RW state mirror still
// points at it, a later restoreTextureBinding would dereference freed memory.
// Drop the mirror and match the state a no-texture draw expects; the next
// setTexture/setRenderState re-establishes whatever is actually used.
void
evictTextureBinding(Raster *raster)
{
	if(currentTextureRaster != raster)
		return;
	currentTextureRaster = nil;
	applyTextureEnable();
	applyTextureAlphaBlend();
}

// ---------------------------------------------------------------------------
// Render state
// ---------------------------------------------------------------------------

void
setRenderState(int32 state, void *pvalue)
{
	uint32 value = (uint32)(uintptr)pvalue;
	if(miniStatsEnabled)
		miniRenderStats.cur.stateChanges++;
	switch(state){
	case TEXTURERASTER:
		currentTextureRaster = (Raster*)pvalue;
		// Same bind/validity/blend logic as the post-upload refresh; keep one
		// authority so a storage-less raster always samples the white texture
		// and the stage state is only applied to a usable one.
		restoreTextureBinding();
		break;
	case TEXTUREADDRESS:
		addressU = value;
		addressV = value;
		applyCurrentTextureState();
		break;
	case TEXTUREADDRESSU:
		addressU = value;
		applyCurrentTextureState();
		break;
	case TEXTUREADDRESSV:
		addressV = value;
		applyCurrentTextureState();
		break;
	case TEXTUREFILTER:
		filterMode = value;
		applyCurrentTextureState();
		break;
	case VERTEXALPHA:
		vertexAlpha = value;
		// rwRENDERSTATEVERTEXALPHAENABLE controls alpha blending; without
		// this every alpha-blended texture (font glyphs, logos, effects)
		// renders opaque. Routed through the cached setter because the
		// renderCBs also toggle GL_BLEND per material. Combined with the
		// bound texture's alpha so binding the raster later cannot lose the
		// GL3 behaviour (see applyTextureAlphaBlend).
		applyTextureAlphaBlend();
		break;
	case SRCBLEND:
		srcBlend = value;
		applyBlendFunc();
		break;
	case DESTBLEND:
		dstBlend = value;
		applyBlendFunc();
		break;
	case ZTESTENABLE:
		ztest = value;
		applyDepthState();
		break;
	case ZWRITEENABLE:
		zwrite = value;
		applyDepthState();
		break;
	case FOGENABLE:
		fogEnable = value;
		applyFogEnable();
		break;
	case FOGCOLOR:
		fogColor = value;
		applyFogColor();
		break;
	case CULLMODE:
		cullMode = value;
		applyCullMode();
		break;
	case ALPHATESTFUNC:
		alphaTestFunc = value;
		applyAlphaTest();
		break;
	case ALPHATESTREF:
		alphaTestRef = value;
		applyAlphaTest();
		break;
	// Stencil and PS2 GS alpha test are not supported by MiniGL; ignore.
	case STENCILENABLE:
	case STENCILFAIL:
	case STENCILZFAIL:
	case STENCILPASS:
	case STENCILFUNCTION:
	case STENCILFUNCTIONREF:
	case STENCILFUNCTIONMASK:
	case STENCILFUNCTIONWRITEMASK:
	case GSALPHATEST:
	case GSALPHATESTREF:
		break;
	}
}

void*
getRenderState(int32 state)
{
	uint32 val = 0;
	switch(state){
	case TEXTURERASTER: return currentTextureRaster;
	case TEXTUREADDRESS: val = addressU == addressV ? addressU : 0; break;
	case TEXTUREADDRESSU: val = addressU; break;
	case TEXTUREADDRESSV: val = addressV; break;
	case TEXTUREFILTER: val = filterMode; break;
	case VERTEXALPHA: val = vertexAlpha; break;
	case SRCBLEND: val = srcBlend; break;
	case DESTBLEND: val = dstBlend; break;
	case ZTESTENABLE: val = ztest; break;
	case ZWRITEENABLE: val = zwrite; break;
	case FOGENABLE: val = fogEnable; break;
	case FOGCOLOR: val = fogColor; break;
	case CULLMODE: val = cullMode; break;
	case ALPHATESTFUNC: val = alphaTestFunc; break;
	case ALPHATESTREF: val = alphaTestRef; break;
	}
	return (void*)(uintptr)val;
}

// ---------------------------------------------------------------------------
// Matrix helpers (column-major, as MiniGL expects)
// ---------------------------------------------------------------------------

static float32 miniWorldMV[16];
static int miniWorldMVValid;

void
setWorldMatrix(Matrix *mat)
{
	// A 3D transform is now current; invalidate the cached 2D ortho (T4).
	mini2DXformActive = 0;
	miniSetMatrixMode(GL_MODELVIEW);
	if(mini3DValid){
		// Affine modelview = mini3DView * mat (both have last row 0,0,0,1):
		// 36 muls + 27 adds and a single glLoadMatrixf instead of
		// glPushMatrix + glMultMatrixf + glPopMatrix per atomic.
		const float32 *v = mini3DView;
		float32 mv[16];
		float32 rx = mat->right.x, ry = mat->right.y, rz = mat->right.z;
		float32 ux = mat->up.x,    uy = mat->up.y,    uz = mat->up.z;
		float32 ax = mat->at.x,    ay = mat->at.y,    az = mat->at.z;
		float32 px = mat->pos.x,   py = mat->pos.y,   pz = mat->pos.z;

		mv[0]  = v[0]*rx + v[4]*ry + v[8]*rz;
		mv[1]  = v[1]*rx + v[5]*ry + v[9]*rz;
		mv[2]  = v[2]*rx + v[6]*ry + v[10]*rz;
		mv[3]  = 0.0f;

		mv[4]  = v[0]*ux + v[4]*uy + v[8]*uz;
		mv[5]  = v[1]*ux + v[5]*uy + v[9]*uz;
		mv[6]  = v[2]*ux + v[6]*uy + v[10]*uz;
		mv[7]  = 0.0f;

		mv[8]  = v[0]*ax + v[4]*ay + v[8]*az;
		mv[9]  = v[1]*ax + v[5]*ay + v[9]*az;
		mv[10] = v[2]*ax + v[6]*ay + v[10]*az;
		mv[11] = 0.0f;

		mv[12] = v[0]*px + v[4]*py + v[8]*pz + v[12];
		mv[13] = v[1]*px + v[5]*py + v[9]*pz + v[13];
		mv[14] = v[2]*px + v[6]*py + v[10]*pz + v[14];
		mv[15] = 1.0f;

		glLoadMatrixf(mv);
		memcpy(miniWorldMV, mv, sizeof(miniWorldMV));
		miniWorldMVValid = 1;
		return;
	}
	miniWorldMVValid = 0;
	RawMatrix raw;
	convMatrix(&raw, mat);
	glMultMatrixf((GLfloat*)&raw);
}

const float32*
miniWorldModelView(void)
{
	return miniWorldMVValid ? miniWorldMV : nil;
}

static void
setViewMatrix(float32 *view)
{
	mini2DXformActive = 0;
	miniSetMatrixMode(GL_MODELVIEW);
	glLoadMatrixf(view);
}

static void
setProjectionMatrix(float32 *proj)
{
	mini2DXformActive = 0;
	miniSetMatrixMode(GL_PROJECTION);
	glLoadMatrixf(proj);
}

// Restore the camera projection/modelview clobbered by a 2D draw. Cheap no-op
// unless something set the 2D transform since the last 3D draw.
void
applyCameraMatrices(void)
{
	if(!mini3DValid || !mini2DDirty)
		return;
	mini2DDirty = 0;
	setProjectionMatrix(mini3DProj);
	setViewMatrix(mini3DView);
}

const float32*
miniViewMatrix(void)
{
	return mini3DValid ? mini3DView : nil;
}

// GL carries a light position into eye space by the modelview in force at the
// call, so the view matrix is loaded first: each directional is placed against
// its world-space direction of travel (w 0). The caller reloads its world
// matrix afterwards (setWorldMatrix).
void
miniSetGpuLightDirs(const float32 *dirs, int32 n)
{
	setViewMatrix(mini3DView);
	for(int32 i = 0; i < n; i++){
		GLfloat p[4] = { -dirs[i*3], -dirs[i*3+1], -dirs[i*3+2], 0.0f };
		glLightfv(GL_LIGHT0 + i, GL_POSITION, p);
	}
}

// ---------------------------------------------------------------------------
// Frame buffer / viewport
// ---------------------------------------------------------------------------

static int32 presentWidth, presentHeight;

// Windowed mode requested by the host. When it supplies a window, MiniGL
// adopts it with mglCreateContextFromWindow; otherwise it opens its own.
static bool32 miniWindowed = 0;
static void *miniAppWindow = 0;

static void
setViewport(Raster *frameBuffer)
{
	int32 x = 0, y = 0, w = frameBuffer->width, h = frameBuffer->height;
	Raster *fb = frameBuffer->parent;
	if(fb && fb->type == Raster::CAMERA){
		w = presentWidth;
		h = presentHeight;
	}
	if(frameBuffer != fb){
		x = frameBuffer->offsetX;
		y = h - frameBuffer->height - frameBuffer->offsetY;
		w = frameBuffer->width;
		h = frameBuffer->height;
	}
	glViewport(x, y, w, h);
	// The 2D ortho bakes in presentWidth/Height, so a viewport change
	// invalidates any cached 2D transform (T4).
	mini2DXformActive = 0;
}

// ---------------------------------------------------------------------------
// Device callbacks
// ---------------------------------------------------------------------------

void
beginUpdate(Camera *cam)
{
	// Ensure the minigl.library display is locked for this frame's GL calls.
	miniLock();

	float32 view[16], proj[16];
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	view[0]  = -inv.right.x;
	view[1]  =  inv.right.y;
	view[2]  =  inv.right.z;
	view[3]  =  0.0f;
	view[4]  = -inv.up.x;
	view[5]  =  inv.up.y;
	view[6]  =  inv.up.z;
	view[7]  =  0.0f;
	view[8]  =  -inv.at.x;
	view[9]  =   inv.at.y;
	view[10] =  inv.at.z;
	view[11] =  0.0f;
	view[12] = -inv.pos.x;
	view[13] =  inv.pos.y;
	view[14] =  inv.pos.z;
	view[15] =  1.0f;
	memcpy(&cam->devView, view, sizeof(RawMatrix));

	float32 invwx = 1.0f/cam->viewWindow.x;
	float32 invwy = 1.0f/cam->viewWindow.y;
	float32 invz = 1.0f/(cam->farPlane-cam->nearPlane);
	proj[0] = invwx;
	proj[1] = 0.0f;
	proj[2] = 0.0f;
	proj[3] = 0.0f;
	proj[4] = 0.0f;
	proj[5] = invwy;
	proj[6] = 0.0f;
	proj[7] = 0.0f;
	proj[8] = cam->viewOffset.x*invwx;
	proj[9] = cam->viewOffset.y*invwy;
	proj[12] = -proj[8];
	proj[13] = -proj[9];
	if(cam->projection == Camera::PERSPECTIVE){
		proj[10] = (cam->farPlane+cam->nearPlane)*invz;
		proj[11] = 1.0f;
		proj[14] = -2.0f*cam->nearPlane*cam->farPlane*invz;
		proj[15] = 0.0f;
	}else{
		proj[10] = 2.0f*invz;
		proj[11] = 0.0f;
		proj[14] = -(cam->farPlane+cam->nearPlane)*invz;
		proj[15] = 1.0f;
	}
	memcpy(&cam->devProj, proj, sizeof(RawMatrix));

	setProjectionMatrix(proj);
	setViewMatrix(view);

	// Remember the camera for applyCameraMatrices(): the 2D sky/horizon pass
	// that runs before the world geometry clobbers the global matrix stacks.
	memcpy(mini3DView, view, sizeof(view));
	memcpy(mini3DProj, proj, sizeof(proj));
	mini3DValid = 1;
	mini2DDirty = 0;

	presentWidth = cam->frameBuffer->parent->width;
	presentHeight = cam->frameBuffer->parent->height;
	setViewport(cam->frameBuffer);

	// Fog range per camera. Pin linear mode explicitly: rw's fog is a
	// start/end linear range (GL3 uses GL_LINEAR), and MiniGL's default mode is
	// not part of its documented state, so leaving it implicit made falloff
	// depend on whatever the library last had.
	glFogi(GL_FOG_MODE, GL_LINEAR);
	glFogf(GL_FOG_START, cam->fogPlane);
	glFogf(GL_FOG_END, cam->farPlane);
}

void
endUpdate(Camera *cam)
{
	// nothing to do
}

void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	GLbitfield mask = 0;
	if(mode & Camera::CLEARIMAGE)
		mask |= GL_COLOR_BUFFER_BIT;
	if(mode & Camera::CLEARZ)
		mask |= GL_DEPTH_BUFFER_BIT;
	glClearColor(col->red/255.0f, col->green/255.0f, col->blue/255.0f, col->alpha/255.0f);
	// Force depth writes for the clear regardless of the RW zwrite state, then
	// restore through the cache so applyDepthState() stays coherent.
	glDepthMask(GL_TRUE);
	appliedDepthMask = 1;
	glClear(mask);
	applyDepthMask();
}

// Periodic summary: average the per-frame MINI counters over 300 frames and
// report the CPU-lit coverage. Only called while REVC_PROFILE=1; the line
// itself needs REVC_MINILOG=1 to reach the log.
static void
logMiniStatsWindow(void)
{
	static uint32 frames, sumDrawUs, sumCalls, sumVerts, sumMeshes;
	static uint32 prevCpu, prevPre, prevPreMod, prevNonPreMod;
	const RwMiniStats *s = &miniRenderStats.last;

	frames++;
	sumDrawUs += s->drawUs;
	sumCalls  += s->drawCalls;
	sumVerts  += s->verts;
	sumMeshes += s->meshes;
	if(frames < 300)
		return;

	miniLog("mini: stats frames=%d avgDrawUs=%d avgCalls=%d avgVerts=%d avgMeshes=%d "
	        "cpuLit=%d pre=%d preMod=%d mod=%d",
	        (int)frames,
	        (int)(sumDrawUs / frames),
	        (int)(sumCalls / frames),
	        (int)(sumVerts / frames),
	        (int)(sumMeshes / frames),
	        (int)(miniCpuLitAtomics - prevCpu),
	        (int)(miniCpuPrelitAtomics - prevPre),
	        (int)(miniCpuPrelitModAtomics - prevPreMod),
	        (int)(miniCpuNonPrelitModAtomics - prevNonPreMod));
	prevCpu = miniCpuLitAtomics;
	prevPre = miniCpuPrelitAtomics;
	prevPreMod = miniCpuPrelitModAtomics;
	prevNonPreMod = miniCpuNonPrelitModAtomics;
	frames = sumDrawUs = sumCalls = sumVerts = sumMeshes = 0;
}

// mglEnableSync request: -1 = never set (keep the library default).
static int miniVsyncWanted = -1;
// What the live context was given; -1 = no context or not applied yet.
static int miniVsyncApplied = -1;
static int miniCtxLive = 0;

static void
miniApplyVsync(void)
{
	if(!miniCtxLive || miniVsyncWanted < 0 || miniVsyncApplied == miniVsyncWanted)
		return;
	mglEnableSync(miniVsyncWanted ? GL_TRUE : GL_FALSE);
	miniVsyncApplied = miniVsyncWanted;
	miniLog("mini: mglEnableSync(%d)", miniVsyncWanted);
}

extern "C" void
rwminiSetVsync(int on)
{
	miniVsyncWanted = on ? 1 : 0;
	miniApplyVsync();
}

void
showRaster(Raster *raster, uint32 flags)
{
	// Frame boundary: publish the frame just drawn, then clear the per-frame
	// fields so the next frame accumulates from zero. Single-threaded (the
	// render thread writes, the game thread reads at frame end), so no locking.
	if(miniStatsEnabled){
		miniStatsPublish(&miniRenderStats);
		logMiniStatsWindow();
	}
	// mglSwitchDisplay() unlocks the hardware and flips; re-lock afterwards so
	// the next frame / any texture upload stays locked. Whether the flip waits
	// for the vertical blank is the library's call (rwminiSetVsync); `flags`
	// cannot change it per frame.
	mglSwitchDisplay();
	miniLock();
	// Safe now: the flip has completed, so instance data retired two frames
	// ago cannot still be in a pipelined control list.
	miniRetireDeferredFrees();
}

bool32
rasterRenderFast(Raster *raster, int32 x, int32 y)
{
	// MINI has no GPU render-to-texture. glCopyTexSubImage2D is a full-screen
	// CPU readback + upload, so front-buffer capture is not supported. Report
	// failure so CMBlur never samples an uninitialised front buffer.
	(void)raster;
	(void)x;
	(void)y;
	return 0;
}

// ---------------------------------------------------------------------------
// Im2D
// ---------------------------------------------------------------------------

static Im2DVertex tmpprimbuf[3];

void im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices);

static void
im2DSetXform(void)
{
	// T4: the projection/modelview reload is only needed when the 2D transform
	// is not already current. Every 3D matrix load and viewport change clears
	// mini2DXformActive, so this only elides the repeated setup across
	// consecutive 2D draws (per sprite in RenderOneXLUSprite, many times a
	// frame for MBlur/post-FX). Gated on the same toggle so the classic
	// immediate default reloads exactly as before.
	if(!(rwminiGetOptions()->vertexArrays && mini2DXformActive)){
		miniSetMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		// zNear > zFar makes the ortho z axis pass through unchanged
		// (z_ndc = z_eye). RW's Im2D screen Z is already a world-matching NDC
		// value: CSprite builds it in device.zNear..device.zFar (= -1 at the
		// camera near clip, +1 at the far clip; see
		// CSprite::RenderOneXLUSprite) exactly like the GL3 backend, whose
		// im2d shader feeds z straight into gl_Position.z. glOrtho(-1,1)
		// instead maps it to -z_eye, i.e. the near clip becomes depth 1 (far)
		// and the far clip becomes depth 0 (near). With depth testing now
		// honoured that inversion made distant coronas test "in front" of
		// buildings (lights shone through walls) and made the radar map (true
		// 2D, but ZTESTENABLE=TRUE) test behind the world and disappear.
		glOrtho(0.0, presentWidth, presentHeight, 0.0, 1.0, -1.0);
		miniSetMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		// The 3D camera matrices have just been overwritten; force the next 3D
		// draw to restore them via applyCameraMatrices().
		mini2DDirty = 1;
	}
	mini2DXformActive = 1;
	// Ensure vertex colours modulate the texture (bring-up). MiniGL's
	// tex_SetEnv() caches CurTexEnv globally, so this may only take effect on
	// the first texture; see the bring-up notes.
	glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
	// Honour the RW Z-test state rather than forcing depth off. In-world
	// sprites (coronas, particles, rain) set ZTESTENABLE=TRUE and rely on the
	// depth buffer to be occluded by buildings, while true 2D HUD/frontend
	// passes set it FALSE. Forcing it off here let streetlamp/car-light
	// coronas glow through buildings. This only works because the ortho above
	// now maps CSprite's screen Z to the same NDC depth the world projection
	// produces; with the old glOrtho(-1,1) the comparison was inverted.
	// Re-apply through applyDepthState(), not a bare ztest test: the radar
	// cut-out mask draws with ZWRITE on / ZTEST off and needs depth writes,
	// which a plain glDisable(GL_DEPTH_TEST) would suppress here.
	applyDepthState();
	// 2D sprites must not be back-face culled by a stale 3D cull state either.
	setCullNone();
}

// ---------------------------------------------------------------------------
// Im2D/Im3D client-array submission (T1/T2)
// ---------------------------------------------------------------------------
// The world path already submits interleaved client arrays on PiStorm3D; these
// helpers apply the same strategy to the Im2D/Im3D entry points, which were the
// last per-vertex glBegin/glEnd users. Everything is gated at runtime by
// RwMiniOptions::vertexArrays, so the toggle-off path is the original immediate
// code (kept verbatim below).

static bool
isTrianglePrim(PrimitiveType t)
{
	return t == PRIMTYPETRILIST || t == PRIMTYPETRISTRIP || t == PRIMTYPETRIFAN;
}

// The array path points glVertexPointer/glColorPointer/glTexCoordPointer at
// fields inside these structs with an explicit stride, so the offsets are part
// of the contract. Pin them at compile time (a layout change must be a
// deliberate update here, not a silent visual corruption).
static_assert(sizeof(Im2DVertex) == 28, "Im2DVertex layout changed");
static_assert(offsetof(Im2DVertex, x) == 0, "Im2DVertex x offset changed");
static_assert(offsetof(Im2DVertex, r) == 16, "Im2DVertex colour offset changed");
static_assert(offsetof(Im2DVertex, u) == 20, "Im2DVertex texcoord offset changed");
static_assert(sizeof(Im3DVertex) == 36, "Im3DVertex layout changed");
static_assert(offsetof(Im3DVertex, position) == 0, "Im3DVertex position offset changed");
static_assert(offsetof(Im3DVertex, r) == 24, "Im3DVertex colour offset changed");
static_assert(offsetof(Im3DVertex, u) == 28, "Im3DVertex texcoord offset changed");

// Sequential index scratch for non-indexed triangle draws. glDrawArrays exists
// in both MiniGL flavours, but its strictness on PiStorm3D HW is unverified, so
// non-indexed draws are submitted through the validated glDrawElements path
// with a materialised 0..n-1 index list (T1/D3). Grow-on-demand.
static uint16 *imSeqIndexBuf;
static int32 imSeqIndexCap;

static uint16*
imSeqIndexEnsure(int32 n)
{
	if(n <= imSeqIndexCap)
		return imSeqIndexBuf;
	if(imSeqIndexBuf){
		rwFree(imSeqIndexBuf);
		imSeqIndexBuf = nil;
		imSeqIndexCap = 0;
	}
	imSeqIndexBuf = rwNewT(uint16, n, MEMDUR_GLOBAL);
	if(imSeqIndexBuf){
		imSeqIndexCap = n;
		// Populate 0..n-1 once on growth instead of refilling every draw.
		miniSeqIndices(imSeqIndexBuf, n);
	}
	return imSeqIndexBuf;
}

// Log the GL error of the very first arrayed Im2D/Im3D draw once, mirroring the
// world path's bring-up probe. glGetError clears the flag.
static void
imArrayProbeOnce(void)
{
	static bool done = false;
	if(done)
		return;
	done = true;
	GLenum err = glGetError();
	miniLog("mini: im array path: first draw glGetError=0x%04x (%s)",
	        (unsigned)err, err == GL_NO_ERROR ? "ok" : "ERROR");
}

// Submit an Im2D primitive. `indices` may be nil (non-indexed). Must be called
// AFTER im2DSetXform() so the 2D ortho is current.
static void
im2DSubmit(PrimitiveType primType, Im2DVertex *verts, int32 numVertices,
           const uint16 *indices, int32 numIndices)
{
	int32 count = indices ? numIndices : numVertices;
	// Fans are submitted as a single draw (drawIndexedChunks), so an oversize
	// fan would not fit the library scratch; keep those on the immediate path.
	if(miniArrayEligible(rwminiGetOptions()->vertexArrays, isTrianglePrim(primType),
	                     (int)count, indices != nil) &&
	   miniArrayPrimFits(primType == PRIMTYPETRIFAN, (int)count) &&
	   miniArrayIndicesFit(indices, (int)count) &&
	   (indices != nil || imSeqIndexEnsure(count) != nil)){
		miniSetDirectArrays(0);
		miniSetClientArrays(1, 1, currentTextureRaster != nil);
		glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(Im2DVertex), &verts[0].x);
		glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)sizeof(Im2DVertex), &verts[0].r);
		if(currentTextureRaster)
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(Im2DVertex), &verts[0].u);

		const uint16 *idx = indices ? indices : imSeqIndexBuf;
		drawIndexedChunks(primTypeMap[primType], idx, count);
		imArrayProbeOnce();
		return;
	}

	miniSetClientArrays(0, 0, 0);

	// Immediate fallback: MiniGL's immediate vertex buffer is fixed at 256
	// entries; chunk triangle lists to 192 (64 tris) to leave clipping room.
	int32 chunk = count;
	if(primType == PRIMTYPETRILIST && count > 192)
		chunk = 192;
	for(int32 first = 0; first < count; first += chunk){
		int32 n = count - first;
		if(n > chunk) n = chunk;
		glBegin(primTypeMap[primType]);
		for(int32 i = 0; i < n; i++){
			Im2DVertex *v = indices ? &verts[indices[first+i]] : &verts[first+i];
			glColor4ub(v->r, v->g, v->b, v->a);
			if(currentTextureRaster)
				glTexCoord2f(v->u, v->v);
			glVertex3f(v->x, v->y, v->z);
		}
		glEnd();
	}
}

void
im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	im2DRenderPrimitive(PRIMTYPELINELIST, tmpprimbuf, 2);
}

void
im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	tmpprimbuf[2] = verts[vert3];
	im2DRenderPrimitive(PRIMTYPETRILIST, tmpprimbuf, 3);
}

void
im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices)
{
	unsigned int t0 = miniStatsEnabled ? rwminiHostMicros() : 0;
	im2DSetXform();
	im2DSubmit(primType, (Im2DVertex*)vertices, numVertices, nil, 0);
	if(miniStatsEnabled)
		miniRenderStats.cur.im2dUs += rwminiHostMicros() - t0;
}

void
im2DRenderIndexedPrimitive(PrimitiveType primType,
	void *vertices, int32 numVertices,
	void *indices, int32 numIndices)
{
	unsigned int t0 = miniStatsEnabled ? rwminiHostMicros() : 0;
	im2DSetXform();
	im2DSubmit(primType, (Im2DVertex*)vertices, numVertices,
	           (const uint16*)indices, numIndices);
	if(miniStatsEnabled)
		miniRenderStats.cur.im2dUs += rwminiHostMicros() - t0;
}

// ---------------------------------------------------------------------------
// Im3D
// ---------------------------------------------------------------------------

static int32 num3DVertices;
static Im3DVertex *im3DVertices;

RGBA im3dMaterialColor = { 255, 255, 255, 255 };
SurfaceProperties im3dSurfaceProps = { 1.0f, 1.0f, 1.0f };

void
im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	applyCameraMatrices();
	if(world == nil){
		mini2DXformActive = 0;
		miniSetMatrixMode(GL_MODELVIEW);
		if(mini3DValid)
			glLoadMatrixf(mini3DView);
	}else{
		setWorldMatrix(world);
	}
	im3DVertices = (Im3DVertex*)vertices;
	num3DVertices = numVertices;
	if((flags & im3d::VERTEXUV) == 0)
		currentTextureRaster = nil;
}

// Submit an Im3D primitive from the statics captured by im3DTransform (which
// already loaded the camera+world matrices, so arrays stay in model space).
// `indices` may be nil (non-indexed). Same policy as im2DSubmit.
static void
im3DSubmit(PrimitiveType primType, const uint16 *indices, int32 numIndices)
{
	Im3DVertex *verts = im3DVertices;
	int32 count = indices ? numIndices : num3DVertices;
	// See im2DSubmit: oversize fans stay immediate (single-call fan draw).
	if(miniArrayEligible(rwminiGetOptions()->vertexArrays, isTrianglePrim(primType),
	                     (int)count, indices != nil) &&
	   miniArrayPrimFits(primType == PRIMTYPETRIFAN, (int)count) &&
	   miniArrayIndicesFit(indices, (int)count) &&
	   (indices != nil || imSeqIndexEnsure(count) != nil)){
		miniSetDirectArrays(0);
		miniSetClientArrays(1, 1, currentTextureRaster != nil);
		glVertexPointer(3, GL_FLOAT, (GLsizei)sizeof(Im3DVertex), &verts[0].position.x);
		glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)sizeof(Im3DVertex), &verts[0].r);
		if(currentTextureRaster)
			glTexCoordPointer(2, GL_FLOAT, (GLsizei)sizeof(Im3DVertex), &verts[0].u);

		const uint16 *idx = indices ? indices : imSeqIndexBuf;
		drawIndexedChunks(primTypeMap[primType], idx, count);
		imArrayProbeOnce();
		return;
	}

	miniSetClientArrays(0, 0, 0);

	// Immediate fallback: chunk triangle lists to MiniGL's 256-entry buffer
	// (Weather/Skidmarks can submit hundreds of indices in one call).
	int32 chunk = count;
	if(primType == PRIMTYPETRILIST && count > 192)
		chunk = 192;
	for(int32 first = 0; first < count; first += chunk){
		int32 n = count - first;
		if(n > chunk) n = chunk;
		glBegin(primTypeMap[primType]);
		for(int32 i = 0; i < n; i++){
			Im3DVertex *v = indices ? &verts[indices[first+i]] : &verts[first+i];
			glColor4ub(v->r, v->g, v->b, v->a);
			if(currentTextureRaster)
				glTexCoord2f(v->u, v->v);
			glVertex3f(v->position.x, v->position.y, v->position.z);
		}
		glEnd();
	}
}

void
im3DRenderPrimitive(PrimitiveType primType)
{
	// Never called by the engine (only the indexed variant is); converted for
	// completeness alongside it.
	unsigned int t0 = miniStatsEnabled ? rwminiHostMicros() : 0;
	im3DSubmit(primType, nil, 0);
	if(miniStatsEnabled)
		miniRenderStats.cur.im3dUs += rwminiHostMicros() - t0;
}

void
im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	unsigned int t0 = miniStatsEnabled ? rwminiHostMicros() : 0;
	im3DSubmit(primType, (const uint16*)indices, numIndices);
	if(miniStatsEnabled)
		miniRenderStats.cur.im3dUs += rwminiHostMicros() - t0;
}

void
im3DEnd(void)
{
	// setWorldMatrix() loads mini3DView * world directly (no matrix push).
}

// ---------------------------------------------------------------------------
// Device open / close / init
// ---------------------------------------------------------------------------

static int winWidth, winHeight;

// ---------------------------------------------------------------------------
// Video modes. minigl.library owns the RTG screen/window (mglCreateContext
// opens it); PiStorm3D creates its own display at an explicit size, so the RW
// video-mode list is synthetic (the requested size + common modes) and chosen
// in DEVICESETVIDEOMODE.
// ---------------------------------------------------------------------------

#define MINIMAXMODES 64

static VideoMode miniModes[MINIMAXMODES];
static int32 miniNumModes = 0;
static int32 miniCurrentMode = -1;

// PiStorm3D's minigl.library renders through its own display at an explicit size
// (mglCreateContext(w,h)); the host's P96/CGX screen-mode list is not the set of
// context sizes it can open, so the mode list is synthetic (see ensureMiniLib).
static void
miniAddSyntheticMode(int w, int h)
{
	int32 i;
	if(w <= 0 || h <= 0 || miniNumModes >= MINIMAXMODES)
		return;
	for(i = 0; i < miniNumModes; i++)
		if(miniModes[i].width == w && miniModes[i].height == h)
			return;	// already present (incl. the requested size)
	miniModes[miniNumModes].width = w;
	miniModes[miniNumModes].height = h;
	miniModes[miniNumModes].depth = 32;
	miniModes[miniNumModes].flags = VIDEOMODEEXCLUSIVE;
	miniNumModes++;
}

static bool32 miniLibInited = 0;

// mglApiOpen() only opens libraries, so it is safe at DEVICEOPEN. Doing it
// there lets DEVICEGETNUMVIDEOMODES/DEVICESETVIDEOMODE (called by psSelectDevice
// before DEVICEINIT) see the real screen-mode list.
static int
ensureMiniLib(void)
{
	if(!miniLibInited){
		miniLog("mini: mglApiOpen()");
		if(!mglApiOpen()){
			miniLog("mini: mglApiOpen FAILED (MiniGL library missing?)");
			RWERROR((ERR_GENERAL, "mglApiOpen failed"));
			return 0;
		}
		// PiStorm3D renders through its own display: the P96/CGX screen-mode
		// list (frequently a single 640x480 entry) is not the set of context
		// sizes mglCreateContext(w,h) can open. Present the requested size plus
		// the common modes as synthetic fullscreen modes so the requested
		// resolution is honoured.
		{
			static const struct { int w, h; } common[] = {
				{ 640, 480 }, { 800, 600 }, { 1024, 768 }, { 1280, 720 },
				{ 1280, 1024 }, { 1600, 1200 }, { 1920, 1080 },
			};
			int32 i;
			int reqW = winWidth > 0 ? winWidth : 640;
			int reqH = winHeight > 0 ? winHeight : 480;
			int hostW[MINIMAXMODES], hostH[MINIMAXMODES];
			int hostModes;
			miniNumModes = 0;
			miniAddSyntheticMode(reqW, reqH);
			hostModes = rwminiHostGetModes(hostW, hostH, MINIMAXMODES);
			if(hostModes < 0)
				hostModes = 0;
			else if(hostModes > MINIMAXMODES)
				hostModes = MINIMAXMODES;
			for(i = 0; i < hostModes; i++)
				miniAddSyntheticMode(hostW[i], hostH[i]);
			// The hardcoded list is only a last resort when the system has no
			// usable display-database modes.
			if(hostModes == 0){
				for(i = 0; i < (int32)(sizeof(common)/sizeof(common[0])); i++)
					miniAddSyntheticMode(common[i].w, common[i].h);
			}
		}
		miniLibInited = 1;
		miniLog("mini: mglApiOpen ok, %d screen mode(s)", (int)miniNumModes);
	}
	return 1;
}

static GLcontext
createMiniContext(void)
{
	GLcontext ctx;

	if(miniWindowed && miniAppWindow){
		// The host owns the fixed-size window; MiniGL allocates its offscreen
		// render target from the window's inner size and presents with ClipBlit.
		miniLog("mini: mglCreateContextFromWindow(app window)");
		ctx = mglApiCreateContextFromWindow(miniAppWindow);
	}else if(miniWindowed){
		// Windowed mode without a host window: ask MiniGL to open a window on
		// the Workbench screen instead of a fullscreen RTG screen.
		miniLog("mini: mglChooseWindowMode(GL_TRUE) + mglCreateContext(%dx%d)",
		        (int)winWidth, (int)winHeight);
		mglApiChooseWindowMode(GL_TRUE);
		ctx = mglApiCreateContext(0, 0, winWidth, winHeight);
	}else{
		// Fullscreen: clear any windowed request left by a previous context.
		miniLog("mini: mglCreateContext(%dx%d)", (int)winWidth, (int)winHeight);
		mglApiChooseWindowMode(GL_FALSE);
		ctx = mglApiCreateContext(0, 0, winWidth, winHeight);
	}
	miniLog("mini: context %s", ctx ? "created" : "FAILED");
	return ctx;
}

static int
openMiniGL(EngineOpenParams *openparams)
{
	winWidth = openparams->width;
	winHeight = openparams->height;
	miniWindowed = rwminiGetOptions()->windowed != 0;
	miniAppWindow = openparams->window;
	miniLog("mini: DEVICEOPEN %dx%d %s%s", (int)winWidth, (int)winHeight,
	        miniWindowed ? "(windowed)" : "(fullscreen)",
	        miniAppWindow ? " app-window" : "");
	// The RTG screen/window is opened by minigl.library's mglCreateContext
	// (called from DEVICEINIT), or supplied by the host above.
	return ensureMiniLib();
}

static int
closeMiniGL(void)
{
	return 1;
}

static int
initMiniGL(void)
{
	miniLog("mini: DEVICEINIT");
	memset(&miniCaps, 0, sizeof(miniCaps));

	if(!ensureMiniLib())
		return 0;

	// MiniGL's immediate-mode vertex buffer defaults to 256 entries and glVertex
	// has no bounds check; a single batch larger than that (unindexed Im3D line
	// strips / fans, for instance, which the librw Im2D/Im3D wrappers do not
	// chunk) overruns the heap. Enlarge it before the context allocates its
	// buffers. Must precede mglCreateContext.
	//
	// The client-array path (RwMiniOptions::vertexArrays) needs a lot more:
	// the glDrawElements pipeline stores each
	// transformed vertex at VertexBuffer[absoluteIndex] and starts clipping at
	// VertexBufferSize/2, so the buffer must be >= 2*maxVertexIndex. 32768
	// supports meshes up to 16383 vertices (arrayGeometryFits() falls back to
	// immediate above that). The immediate path only needs the 4096 used before.
	const int vbufSize = rwminiGetOptions()->vertexArrays ? 32768 : 4096;
	mglChooseVertexBufferSize(vbufSize);
	statsVertexBuf = (unsigned int)vbufSize;
	miniLog("mini: vertex array path %s (buffer %d)",
	        rwminiGetOptions()->vertexArrays ? "ON - client arrays + glDrawElements" : "OFF - immediate mode",
	        vbufSize);

	// MiniGL's texture-OBJECT table is a separate fixed array from the vertex
	// buffer and defaults to 2048 entries on classic MiniGL; once full,
	// glGenTextures only sets GL_INVALID_OPERATION (never checked here) and
	// leaves the returned name 0, which presents as missing/garbage textures
	// deep into a session. GTA VC streams far more TXDs than that over a run, so
	// raise it well clear of the default. Harmless where the backend already
	// allocates texture names dynamically (PiStorm3D).
	const int texbufSize = 8192;
	mglChooseTextureBufferSize(texbufSize);
	statsTextureBuf = (unsigned int)texbufSize;
	miniLog("mini: texture buffer size %d", texbufSize);

	// createMiniContext() installs the new context as MiniGLDispatch's current
	// context (the lowercase gl* wrappers use it implicitly).
	GLcontext ctx = createMiniContext();
	if(ctx == nil){
		miniLog("mini: DEVICEINIT failed: no context");
		RWERROR((ERR_GENERAL, "mglCreateContext failed"));
		return 0;
	}
	// Buffer-object names made before this context are not its own.
	miniVboGeneration++;
	miniVboAlive = 1;

	miniCtxLive = 1;
	miniVsyncApplied = -1;
	miniApplyVsync();

	miniLog("mini: GL_VERSION=%s", (const char*)glGetString(GL_VERSION));
	// The renderer string identifies the direct-fetch backend (VideoCore.card
	// 2.0 vs the 29.x fallback); a bring-up log is not complete without it.
	miniLog("mini: GL_RENDERER=%s", (const char*)glGetString(GL_RENDERER));
	// A fresh context's MGL_ARRAY_TRANSFORMATIONS default is undocumented; make
	// the first array path issue the call rather than trust the cache.
	miniResetDirectArrays();
	miniResetClientArrays();

	// minigl.library defaults to MGL_LOCK_MANUAL: the display must be locked
	// before any hardware-touching GL call (texture upload, draw, clear).
	// Lock here and keep it held; showRaster() unlocks for the flip and
	// re-locks afterwards.
	miniLog("mini: mglLockDisplay()");
	{
		GLboolean locked = miniLock();
		miniLog("mini: mglLockDisplay -> %d", (int)locked);
	}

	// caps probe
	miniLog("mini: caps probe ...");
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &miniCaps.maxTextureSize);
	miniLog("mini: maxTextureSize=%d", (int)miniCaps.maxTextureSize);
	{
		const char *ext = (const char*)glGetString(GL_EXTENSIONS);
		miniCaps.s3tc = (ext != nil && strstr(ext, "GL_EXT_texture_compression_s3tc") != nil);
		miniLog("mini: s3tc=%d, hardware DXT upload %s", (int)miniCaps.s3tc,
		        (miniCaps.s3tc && rwminiGetOptions()->hwDxt) ? "ON" : "OFF");
	}
	miniCaps.clientArrays = 1;
	{
		GLint units = 1;
		glGetIntegerv(GL_MAX_TEXTURE_UNITS_ARB, &units);
		if(units < 1)
			units = 1;
		miniCaps.maxTextureUnits = (int32)units;
		miniCaps.multitexture = units > 1;
	}
	miniCaps.alphaTest = 1;
	miniCaps.texgen = 1;
	// minigl.library 29.x has glReadPixels but no glGetTexImage, so raster
	// readback (rasterLock(LOCKREAD) on a texture) cannot restore contents.
	// Do not advertise it: feature gating must not enable a readback path.
	miniCaps.readback = 0;
	miniLog("mini: maxTextureUnits=%d multitexture=%d", (int)miniCaps.maxTextureUnits,
	        (int)miniCaps.multitexture);
	// If the library does not recognise GL_MAX_TEXTURE_UNITS_ARB it latches
	// GL_INVALID_ENUM until cleared; drop it here so the one-shot array-path
	// bring-up probe does not report it as a draw error.
	glGetError();

	// white texture
	miniLog("mini: white texture ...");
	byte whitepixel[4] = {0xFF, 0xFF, 0xFF, 0xFF};
	miniLog("mini:   glGenTextures");
	glGenTextures(1, &whiteTex);
	miniLog("mini:   glGenTextures -> %u", (unsigned)whiteTex);
	miniLog("mini:   glBindTexture");
	glBindTexture(GL_TEXTURE_2D, whiteTex);
	miniLog("mini:   glTexParameteri");
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	miniLog("mini:   glTexImage2D");
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, whitepixel);
	miniLog("mini: white texture ok (id=%d)", (int)whiteTex);

	miniLog("mini: initial render state ...");
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LEQUAL);
	glDepthMask(GL_TRUE);
	// Record the state just pushed (ztest/zwrite both default to 1 below) so the
	// first applyDepthState() does not re-issue it.
	appliedDepthMode = MINI_DEPTH_LEQUAL;
	appliedDepthMask = 1;
	glShadeModel(GL_SMOOTH);
	// Front faces are counter-clockwise on screen. The X-mirror baked into the
	// view matrix does flip the winding, but the left-handed projection
	// (proj[11]=+1, w=z) flips it back, so the net handedness is the standard
	// OpenGL one and GL_CCW is correct. With GL_CW the front faces were culled,
	// which is why world geometry looked see-through/missing and peds looked
	// inside-out ("back to front").
	glFrontFace(GL_CCW);
	glDisable(GL_CULL_FACE);
	glDisable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
	glDisable(GL_FOG);
	glDisable(GL_ALPHA_TEST);
	glAlphaFunc(GL_GEQUAL, 0.0f);
	glDisable(GL_TEXTURE_2D);
	miniLog("mini: initial render state ok");

	ztest = 1;
	zwrite = 1;
	cullMode = CULLNONE;
	vertexAlpha = 0;
	fogEnable = 0;
	fogColor = 0xFFFFFFFF;
	srcBlend = BLENDSRCALPHA;
	dstBlend = BLENDINVSRCALPHA;
	alphaTestFunc = ALPHAALWAYS;
	alphaTestRef = 0;
	currentTextureRaster = nil;
	addressU = Texture::WRAP;
	addressV = Texture::WRAP;
	filterMode = Texture::LINEAR;
	// Re-sync every GL-state mirror to the block pushed above so the first
	// setRenderState() after a (re)init does not skip a needed change.
	appliedBlend = 0;			// glDisable(GL_BLEND)
	appliedBlendSrc = BLENDSRCALPHA;	// glBlendFunc(SRC_ALPHA, 1-SRC_ALPHA)
	appliedBlendDst = BLENDINVSRCALPHA;
	appliedFog = 0;				// glDisable(GL_FOG)
	appliedFogColorValid = 0;		// no glFogfv yet
	appliedCull = CULLNONE;			// glDisable(GL_CULL_FACE)
	appliedAlphaTest = 0;			// glDisable(GL_ALPHA_TEST)
	appliedAlphaFunc = 0xFFFFFFFF;
	appliedAlphaRef = 0xFFFFFFFF;
	appliedTex2D = 0;			// glDisable(GL_TEXTURE_2D)
	// A (re)initialised context has no 2D transform loaded; drop any cache from
	// a previous context/mode (T4).
	mini2DXformActive = 0;
	mini3DValid = 0;
	mini2DDirty = 0;

	miniLog("mini: DEVICEINIT done");
	return 1;
}

static int
termMiniGL(void)
{
	// The delete frees every buffer object with the context.
	miniVboAlive = 0;
	mglDeleteContext();
	miniCtxLive = 0;
	miniVsyncApplied = -1;
	// No flip follows this teardown, so nothing would retire the queued
	// instance buffers. Free both generations now, after the context is gone:
	// otherwise a video-mode switch carries the old world's buffers alongside
	// the new one until the new session's first two flips.
	miniRetireDeferredFrees();
	miniRetireDeferredFrees();
	mglApiClose();
	// mglApiClose() closed the MiniGL backend libraries; force a fresh
	// mglApiOpen + mode enumeration on the next DEVICEOPEN (see _psSetVideoMode).
	miniLibInited = 0;
	miniCurrentMode = -1;
	miniNumModes = 0;
	// The host owns the window and closes it after RW teardown.
	miniAppWindow = 0;
	return 1;
}

static int
finalizeMiniGL(void)
{
	miniLog("mini: DEVICEFINALIZE");
	return 1;
}

// ---------------------------------------------------------------------------
// DeviceSystem
// ---------------------------------------------------------------------------

static int
deviceSystem(DeviceReq req, void *arg, int32 n)
{
	VideoMode *rwmode;
	switch(req){
	case DEVICEOPEN:
		return openMiniGL((EngineOpenParams*)arg);
	case DEVICECLOSE:
		return closeMiniGL();
	case DEVICEINIT:
		return initMiniGL();
	case DEVICETERM:
		return termMiniGL();
	case DEVICEFINALIZE:
		return finalizeMiniGL();

	case DEVICEGETNUMSUBSYSTEMS:
		return 1;
	case DEVICEGETCURRENTSUBSYSTEM:
		return 0;
	case DEVICESETSUBSYSTEM:
		// Must succeed: psSelectDevice() aborts RW init if this returns 0.
		return 1;
	case DEVICEGETSUBSSYSTEMINFO:
		strncpy(((SubSystemInfo*)arg)->name, "MiniGL", sizeof(SubSystemInfo::name));
		return 1;

	case DEVICEGETNUMVIDEOMODES:
		return miniNumModes > 0 ? miniNumModes : 1;
	case DEVICEGETCURRENTVIDEOMODE:
		return miniCurrentMode < 0 ? 0 : miniCurrentMode;
	case DEVICESETVIDEOMODE:
		if(miniNumModes > 0){
			if(n < 0 || n >= miniNumModes)
				return 0;
			miniCurrentMode = n;
			// Explicit-size path: carry the chosen size into createMiniContext
			// (and into a runtime mode change, whose DEVICEOPEN saw the
			// previous size).
			winWidth = miniModes[n].width;
			winHeight = miniModes[n].height;
		}else{
			miniCurrentMode = 0;
		}
		return 1;
	case DEVICEGETVIDEOMODEINFO:
		rwmode = (VideoMode*)arg;
		if(miniNumModes > 0 && n >= 0 && n < miniNumModes){
			*rwmode = miniModes[n];
		}else{
			// No P96/CyberGraphX screen modes (PiStorm3D's minigl.library
			// renders through its own display). Present
			// the requested size as a single fullscreen mode; psSelectDevice()
			// ignores any mode that is not flagged exclusive, so this must be
			// set or RW init aborts with "no exclusive mode found".
			rwmode->width = winWidth;
			rwmode->height = winHeight;
			rwmode->depth = 32;
			rwmode->flags = VIDEOMODEEXCLUSIVE;
		}
		return 1;

	case DEVICEGETMAXMULTISAMPLINGLEVELS:
		return 1;
	case DEVICEGETMULTISAMPLINGLEVELS:
		return 1;
	case DEVICESETMULTISAMPLINGLEVELS:
		return 1;
	}
	return 1;
}

// ---------------------------------------------------------------------------
// Driver registration
// ---------------------------------------------------------------------------

static void*
driverOpen(void *o, int32, int32)
{
	miniLog("mini: driverOpen: makeDefaultPipeline");
	engine->driver[PLATFORM_MINI]->defaultPipeline = makeDefaultPipeline();
	engine->driver[PLATFORM_MINI]->rasterNativeOffset = nativeRasterOffset;
	engine->driver[PLATFORM_MINI]->rasterCreate = rasterCreate;
	engine->driver[PLATFORM_MINI]->rasterLock = rasterLock;
	engine->driver[PLATFORM_MINI]->rasterUnlock = rasterUnlock;
	engine->driver[PLATFORM_MINI]->rasterNumLevels = rasterNumLevels;
	engine->driver[PLATFORM_MINI]->imageFindRasterFormat = imageFindRasterFormat;
	engine->driver[PLATFORM_MINI]->rasterFromImage = rasterFromImage;
	engine->driver[PLATFORM_MINI]->rasterToImage = rasterToImage;
	miniLog("mini: driverOpen done");
	return o;
}

static void*
driverClose(void *o, int32, int32)
{
	return o;
}

void
registerPlatformPlugins(void)
{
	miniLog("mini: registerPlatformPlugins");
	Driver::registerPlugin(PLATFORM_MINI, 0, PLATFORM_MINI,
	                       driverOpen, driverClose);
	miniLog("mini: registerNativeRaster");
	registerNativeRaster();
	// Skin and MatFX driver plugins are registered by the host's
	// registerSkinPlugin()/registerMatFXPlugin() (which call mini::initSkin()/
	// mini::initMatFX() under RW_MINI); registering them here as well would
	// duplicate the driver entries (open twice, close twice).
	miniLog("mini: registerPlatformPlugins done");
}

Device renderdevice = {
	-1.0f, 1.0f,
	mini::beginUpdate,
	mini::endUpdate,
	mini::clearCamera,
	mini::showRaster,
	mini::rasterRenderFast,
	mini::setRenderState,
	mini::getRenderState,
	mini::im2DRenderLine,
	mini::im2DRenderTriangle,
	mini::im2DRenderPrimitive,
	mini::im2DRenderIndexedPrimitive,
	mini::im3DTransform,
	mini::im3DRenderPrimitive,
	mini::im3DRenderIndexedPrimitive,
	mini::im3DEnd,
	mini::deviceSystem
};

}
}

// ---------------------------------------------------------------------------
// Render-stats pull API (strong definitions): override rwminihost.cpp's weak
// zero/no-op defaults when the MINI backend is linked. reVC's facade pulls a
// snapshot through rwminiGetFrameStats().
// ---------------------------------------------------------------------------

extern "C" void
rwminiStatsEnable(int on)
{
	rw::mini::miniStatsEnable(on);
}

extern "C" void
rwminiGetFrameStats(RwMiniStats *out)
{
	rw::mini::miniStatsSnapshot(out);
}

// ---------------------------------------------------------------------------
// Platform-layer helper (C linkage): the MiniGL window handle for IDCMP.
// src/skel/amigaos uses this without pulling in the MiniGL headers (whose
// `Matrix` typedef would clash with the game's Matrix class).
// ---------------------------------------------------------------------------

extern "C" void *
rwMiniGetWindowHandle(void)
{
	return mglGetWindowHandle();
}
