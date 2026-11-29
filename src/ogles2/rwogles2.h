#ifndef RW_OGLES2_H
#define RW_OGLES2_H

/*
 * AmigaOS ogles2.library (GLES2 / V3D 4.2) lean backend (RW_OGLES2 / PLATFORM_OGLES2).
 *
 * Designed around ogles2.library internals:
 * - Static GL_STATIC_DRAW interleaved VBOs + native-strip IBOs per Geometry
 * - glDrawRangeElements using precomputed [minVert, minVert+numVertices-1]
 * - 6 minimal GLSL ES 1.00 shaders with fixed attribute locations and 1x1 whiteTex
 * - Global GL state mirror + per-program uniform dirty tracking
 * - Single-job frames (no mid-frame FBOs, no glFinish, no WaitTOF)
 *
 * <proto/ogles2.h> is only included by the .cpp implementation files so its
 * gl* macros never leak into librw core.
 */

#include "rwogles2host.h"

namespace rw {

#ifdef RW_OGLES2

struct EngineOpenParams
{
	void *window;
	int width, height;
	const char *windowtitle;
};

namespace ogles2 {

void ogles2Log(const char *fmt, ...);
void registerPlatformPlugins(void);

extern Device renderdevice;

struct Ogles2StatsAccum
{
	RwOgles2Stats cur;
	RwOgles2Stats last;
};
extern Ogles2StatsAccum ogles2RenderStats;
extern int ogles2StatsEnabled;

struct Im3DVertex
{
	V3d     position;
	V3d     normal;
	uint8   r, g, b, a;
	float32 u, v;

	void setX(float32 x) { this->position.x = x; }
	void setY(float32 y) { this->position.y = y; }
	void setZ(float32 z) { this->position.z = z; }
	void setNormalX(float32 x) { this->normal.x = x; }
	void setNormalY(float32 y) { this->normal.y = y; }
	void setNormalZ(float32 z) { this->normal.z = z; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u) { this->u = u; }
	void setV(float32 v) { this->v = v; }

	float getX(void) { return this->position.x; }
	float getY(void) { return this->position.y; }
	float getZ(void) { return this->position.z; }
	float getNormalX(void) { return this->normal.x; }
	float getNormalY(void) { return this->normal.y; }
	float getNormalZ(void) { return this->normal.z; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

struct Im2DVertex
{
	float32 x, y, z, w;
	uint8   r, g, b, a;
	float32 u, v;

	void setScreenX(float32 x) { this->x = x; }
	void setScreenY(float32 y) { this->y = y; }
	void setScreenZ(float32 z) { this->z = z; }
	void setCameraZ(float32 z) { this->w = z; }
	void setRecipCameraZ(float32 recipz) { this->w = 1.0f/recipz; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u, float recipz) { (void)recipz; this->u = u; }
	void setV(float32 v, float recipz) { (void)recipz; this->v = v; }

	float getScreenX(void) { return this->x; }
	float getScreenY(void) { return this->y; }
	float getScreenZ(void) { return this->z; }
	float getCameraZ(void) { return this->w; }
	float getRecipCameraZ(void) { return 1.0f/this->w; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

enum AttribIndices
{
	ATTRIB_POS = 0,
	ATTRIB_COLOR = 1,
	ATTRIB_TEXCOORDS0 = 2,
	ATTRIB_NORMAL = 3,
	ATTRIB_WEIGHTS = 4,
	ATTRIB_INDICES = 5,
};

struct AttribDesc
{
	uint32 index;
	int32  type;       // GL_FLOAT or GL_UNSIGNED_BYTE
	bool32 normalized;
	int32  size;
	uint32 stride;
	uint32 offset;
};

struct InstanceData
{
	uint32    numIndex;
	uint32    minVert;
	int32     numVertices;
	Material *material;
	bool32    vertexAlpha;
	uint32    offset;	// byte offset into IBO
};

struct InstanceDataHeader : rw::InstanceDataHeader
{
	uint32      serialNumber;
	uint32      numMeshes;
	uint32      primType;	// GL_TRIANGLES / GL_TRIANGLE_STRIP
	uint32      vbo;
	uint32      ibo;
	int32       numAttribs;
	AttribDesc *attribDesc;
	uint32      totalNumIndex;
	uint32      totalNumVertex;
	uint32      attribMask;	// bitmask of ATTRIB_* present in VBO
	uint32      stride;
	InstanceData *inst;
};

class ObjPipeline : public rw::ObjPipeline
{
public:
	void init(void);
	static ObjPipeline *create(void);

	void (*instanceCB)(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
	void (*uninstanceCB)(Geometry *geo, InstanceDataHeader *header);
	void (*renderCB)(Atomic *atomic, InstanceDataHeader *header);
};

void defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header);
void defaultRenderCB(Atomic *atomic, InstanceDataHeader *header);

ObjPipeline *makeDefaultPipeline(void);
ObjPipeline *makeSkinPipeline(void);
ObjPipeline *makeMatFXPipeline(void);
void initSkin(void);
void initMatFX(void);
void *destroyNativeData(void *object, int32, int32);

// Camera & matrix state (defined in ogles2.cpp)
extern float32 camView[16];
extern float32 camProj[16];
extern float32 camVP[16];
extern float32 camFogStart;
extern float32 camFogEnd;
extern int32   presentWidth;
extern int32   presentHeight;
extern uint32  whiteTex;
extern uint32  frameSerial;

void im2dFlush(void);

// Cached GL state helpers (defined in ogles2.cpp)
void bindProgram(uint32 prog);
void bindVBO(uint32 vbo);
void bindIBO(uint32 ibo);
void setAttribMask(uint32 mask);
void setBlendEnabled(int on);
void setBlendFunc(uint32 src, uint32 dst);
void setDepthTest(int on);
void setDepthFunc(uint32 func);
void setDepthMask(int on);
void setCullMode(int mode);	// rw::CULLNONE / CULLBACK / CULLFRONT
void resetGLStateCache(void);
void invalidateAttribCache(uint32 vbo);	// 0 = unconditional
void resetTextureCache(void);

// Render state getters/setters (defined in ogles2.cpp)
void setRenderState(int32 state, void *value);
void *getRenderState(int32 state);

// Current RW render state mirrors needed by pipes (defined in ogles2.cpp)
struct RenderStateCache
{
	bool32 vertexAlpha;
	int32  alphaRef;        // 0..255
	float32 alphaRefNorm;   // 0.0..1.0
	bool32 alphaTestEnable; // true when alphaRef > 0 && alphaTest != ALPHATESTNEVER
	int32  fogEnable;
	float32 fogColor[4];
	int32  cullMode;
	int32  zTest;
	int32  zWrite;
	int32  srcBlend;
	int32  dstBlend;
};
extern RenderStateCache rsCache;

// Raster / texture
struct Ogles2Raster
{
	int32  format;      // GL_RGBA / GL_RGB / GL_COMPRESSED_RGB_S3TC_DXT1_EXT
	int32  type;        // GL_UNSIGNED_BYTE
	int32  bpp;
	uint32 texid;
	bool32 hasAlpha;
	bool32 hasSmoothAlpha;
	bool32 hasStorage;
	bool32 autogenMipmap;
	bool32 isCompressed;
	int8   numLevels;
	uint8  filterMode;
	uint8  addressU;
	uint8  addressV;
};

extern int32 nativeRasterOffset;
void registerNativeRaster(void);
#define GETOGLES2RASTEREXT(raster) PLUGINOFFSET(Ogles2Raster, raster, rw::ogles2::nativeRasterOffset)

Raster *rasterCreate(Raster*);
uint8 *rasterLock(Raster*, int32 level, int32 lockMode);
void   rasterUnlock(Raster*, int32 level);
int32  rasterNumLevels(Raster*);
bool32 imageFindRasterFormat(Image *img, int32 type,
	int32 *width, int32 *height, int32 *depth, int32 *format);
bool32 rasterFromImage(Raster*, Image*);
Image *rasterToImage(Raster*);
Texture *readNativeTexture(Stream *stream);
void writeNativeTexture(Texture *tex, Stream *stream);
uint32 getSizeNativeTexture(Texture *tex);

void setTexture(int32 stage, Texture *tex);
void restoreTextureBinding(int32 stage);
void evictTextureBinding(Raster *raster);

}	// namespace ogles2

#endif	/* RW_OGLES2 */

}	// namespace rw

#endif	/* RW_OGLES2_H */
