#ifndef RW_MINI_H
#define RW_MINI_H

/*
 * AmigaOS fixed-function MiniGL backend (RW_MINI / PLATFORM_MINI).
 *
 * Targets the PiStorm3D shared minigl.library 29.x (`proto/minigl.h` dispatch
 * ABI). The backend is fixed-function only: no shaders, no VBOs, no vertex
 * shader lighting. Geometry is instanced into interleaved client arrays and
 * drawn with glVertexPointer/glColorPointer/glTexCoordPointer + glDrawElements;
 * Im2D/Im3D use immediate mode.
 *
 * The MiniGL headers are included by the implementation files (not here) so the
 * lowercase `gl*` wrapper layer does not leak into librw core.
 *
 * This header assumes the includer has already pulled in rwbase.h, rwplg.h,
 * rwpipeline.h, rwobjects.h and rwengine.h (the core headers have no include
 * guards, so they must not be re-included from here).
 */

#include "rwminihost.h"		// host services + feature options (the only seam)
#include "rwministats.h"	// per-frame render-stats aggregation

namespace rw {

#ifdef RW_MINI

struct EngineOpenParams
{
	void *window;		// application-owned Intuition window (IDCMP)
	int width, height;
	const char *windowtitle;
};

namespace mini {

// Writes a line through the host's boot log (rwminiHostLog).
void miniLog(const char *fmt, ...);

void registerPlatformPlugins(void);

extern Device renderdevice;

// Per-frame render-stats aggregation (rwministats.h), defined in mini.cpp. The
// render passes add to miniRenderStats.cur while miniStatsEnabled (collection
// on); showRaster publishes it into .last and clears the per-frame fields. The
// flag is a plain extern so the hot paths test it with a load, not a call.
extern MiniStatsAccum miniRenderStats;
extern int miniStatsEnabled;

// Vertex formats. Mirrors the RWDEVICE layout gl3/d3d expose; the memory layout
// is identical to rw::gl3's Im3DVertex/Im2DVertex so fakerw's wrappers can
// treat them interchangeably.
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
	void setU(float32 u, float recipz) { this->u = u; }
	void setV(float32 v, float recipz) { this->v = v; }

	float getScreenX(void) { return this->x; }
	float getScreenY(void) { return this->y; }
	float getScreenZ(void) { return this->z; }
	float getCameraZ(void) { return this->w; }
	float getRecipCameraZ(void) { return 1.0f/this->w; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

// MiniGL capability flags probed once at device open.
struct MiniCaps
{
	int32 maxTextureSize;
	bool32 clientArrays;
	bool32 multitexture;
	int32 maxTextureUnits;
	bool32 alphaTest;
	bool32 texgen;
	bool32 readback;	// glReadPixels
	bool32 s3tc;		// GL_EXT_texture_compression_s3tc: glCompressedTexImage2D takes DXT
};
extern MiniCaps miniCaps;

// Instance data: interleaved client vertex arrays, no GL buffer objects.
struct AttribDesc
{
	uint32 index;	// 0=pos 1=color 2=tex0 (see AttribIndices)
	int32  type;	// 0 float, 2 ubyte
	bool32 normalized;
	int32  size;
	uint32 stride;
	uint32 offset;
};

enum AttribIndices
{
	ATTRIB_POS = 0,
	ATTRIB_COLOR,
	ATTRIB_TEXCOORDS0,
};

// Direct-fetch vertex layout: 3 big-endian float words for the position
// followed by 2 for UV0. Fixed by the library, not a free choice.
#define MINI_LE_STRIDE	20
#define MINI_LE_TEXOFF	12

struct LockWindow
{
	uint32 idxOffset;	// index offset relative to the mesh's index range
	uint32 numIndex;	// number of indices (multiple of 3)
	uint16 firstVert;	// glLockArrays first
	uint16 numVerts;	// glLockArrays count (0 => unlocked fallback)
};

struct InstanceData
{
	uint32    numIndex;
	uint32    minVert;
	int32     numVertices;
	Material *material;
	bool32    vertexAlpha;
	uint32    offset;	// byte offset into indexBuffer
	uint32    winStart;	// first entry in header->lockWindows
	uint32    winCount;	// number of precomputed LockWindow entries
};

struct InstanceDataHeader : rw::InstanceDataHeader
{
	uint32      serialNumber;
	uint32      numMeshes;
	uint16     *indexBuffer;
	uint32      primType;	// MiniGL GL_TRIANGLES / GL_TRIANGLE_STRIP
	uint8      *vertexBuffer;
	int32       numAttribs;
	AttribDesc *attribDesc;
	uint32      totalNumIndex;
	uint32      totalNumVertex;
	// Highest absolute vertex index + 1 over all meshes (max of
	// minVert+numVertices). Computed once at instancing; the client-array path
	// uses it to bound the library's absolute-index vertex buffer and to size
	// the skinned-position scratch.
	uint32      maxIndexBound;

	// CPU-lighting cache: identity of the atomic whose lit colours currently sit
	// in the shared colour attribute, plus the light-state hash they were built
	// for. Lets a single-atomic geometry skip the per-frame re-store; geometry
	// shared by several atomics re-stores per atomic. Reset when the slot
	// changes. 0/ nil = none yet (lightStateHash() never returns 0).
	// litMaterial is the material-state stamp the slot was tinted with (see
	// litMaterialStamp in minipipe.cpp): material colour/alpha is written into
	// the shared colour attribute too, and the engine mutates shared materials
	// every frame (vehicle respray, alpha fading), so it must invalidate the
	// store independently of the light and atomic identities.
	uint32      litStamp;
	void       *litAtomic;
	uint32      litMaterial;
	// Per-geometry lighting-input serial, bumped when normals or prelit colours
	// are re-uploaded. It is mixed into the per-atomic lit-colour key so every
	// atomic sharing this geometry recomputes, without invalidating unrelated
	// geometries (a global epoch made per-frame water normal edits thrash the
	// whole scene's CPU lighting).
	uint32      litSerial;

	InstanceData *inst;
	// Precomputed <=1024-vertex locked-window descriptors for GL_TRIANGLES
	// meshes, built once at instancing so draw time never scans or copies
	// indices on the 68k CPU.
	LockWindow *lockWindows;
	// Linear-format copy of positions and UV0 for minigl.library 30.x direct
	// fetch: three big-endian words per position, then two per texcoord, so
	// the library can read 20 bytes per vertex instead of the native
	// interleaved layout. Built lazily by the instance callback and only for
	// unskinned geometry with directFetch + vertexArrays on. nil = native path.
	uint8 *leBuffer;
	// Buffer objects for unlit geometry: vertexBuffer and indexBuffer uploaded
	// once, drawn from the library's GPU copies. vboGen is the context
	// generation the names belong to (miniVboGeneration); vboDirty asks for a
	// re-upload after a re-instance. 0 = none yet.
	uint32 vbo, ibo;
	uint32 vboGen;
	uint32 vboDirty;
	// GPU-lit geometry: its normals as a third buffer object (nbo), uploaded
	// when nboDirty, like the vertex buffer.
	uint32 nbo;
	uint32 nboDirty;
	// GPU-lit prelit geometry: its baked colours (geo->colors) as a fourth
	// buffer object (cbo), uploaded when cboDirty.
	uint32 cbo;
	uint32 cboDirty;
	// Skinned geometry on the GPU: its weights, then its bone indices, as a
	// fifth buffer object (skbo), uploaded when skboDirty.
	uint32 skbo;
	uint32 skboDirty;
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

void setWorldMatrix(Matrix *mat);
// Re-applies the camera projection/view captured in beginUpdate() if a 2D draw
// has since overwritten the (global) MiniGL matrix stacks. No-op otherwise.
void applyCameraMatrices(void);

// CPU per-vertex lighting counters (not part of the ABI-pinned RwMiniStats).
// Counted once per world atomic while miniStatsEnabled.
extern uint32 miniCpuLitAtomics;
extern uint32 miniCpuPrelitAtomics;	// CPU-lit, PRELIT, !MODULATE
extern uint32 miniCpuPrelitModAtomics;	// CPU-lit, PRELIT, MODULATE
extern uint32 miniCpuNonPrelitModAtomics;	// CPU-lit, !PRELIT, MODULATE
// Submit one mesh's index range with chunked glDrawElements, bounded to the
// library's fixed scratch (see minipipe.cpp). Shared by the world-array
// renderCBs and the Im2D/Im3D array path so the bounds cannot drift.
void drawIndexedChunks(uint32 primType, const uint16 *idx, int32 numIndex);
void *destroyNativeData(void *object, int32, int32);

// Retire the instance-data buffers queued two retired frames ago. Called once
// per flip: with direct fetch the library may still be reading a buffer while
// a newer frame streams in, so an uninstance cannot free in place.
void miniRetireDeferredFrees(void);
// Toggle MGL_ARRAY_TRANSFORMATIONS, cached so unchanged draws cost no GL call.
// Every client-array path that is not feeding a direct-fetch buffer must call
// miniSetDirectArrays(0): the state is global and leaks between draws.
void miniSetDirectArrays(int on);
// Buffer objects belong to one context: miniVboGeneration counts the contexts
// made (mini.cpp), miniVboAlive is 1 while one exists.
extern uint32 miniVboGeneration;
extern int miniVboAlive;
// GPU lighting (mini.cpp): the camera's view matrix while a 3D camera is set
// (else nil), and the directional lights' world-space directions set under it.
const float32 *miniViewMatrix(void);
void miniSetGpuLightDirs(const float32 *dirs, int32 n);
// Forget the cached direct-fetch state (new context, unknown default).
void miniResetDirectArrays(void);
// Cached glEnableClientState/glDisableClientState for vertex/color/texcoord
// arrays, avoiding 6 redundant GL calls per atomic and Im2D/Im3D draw.
void miniSetClientArrays(int pos, int col, int tex);
void miniResetClientArrays(void);
// Cached glMatrixMode so consecutive 3D atomics skip redundant mode switches.
void miniSetMatrixMode(uint32 mode);
// The modelview setWorldMatrix last loaded (column-major), nil when it
// multiplied instead of loading.
const float32 *miniWorldModelView(void);

// Cached fixed-function state. The renderCBs toggle per-material alpha blending
// thousands of times a frame, and the engine sets blend/cull far more often than
// they change; these helpers track the last applied GL value in mini.cpp (which
// also owns setRenderState) so an unchanged state costs no GL call. Every direct
// mutation of these states must go through them or the mirror goes stale.
void setBlendEnabled(int on);
void setCullNone(void);

// Raster / texture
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

// Raster / texture
struct MiniRaster
{
	int32 format;	// MiniGL texture format (GL_RGBA/GL_RGB/...)
	int32 type;	// MiniGL texture type (GL_UNSIGNED_BYTE/...)
	int32 bpp;
	uint32 texid;
	bool32 hasAlpha;
	// Alpha channel has intermediate values; blend. Otherwise texture alpha is
	// a cutout and is handled by alpha test (matching GL3).
	bool32 hasSmoothAlpha;
	// glTexImage2D with real data has been issued (rasterUnlock), or the nil
	// allocation in rasterCreateTexture defined the storage for a non-TEXTURE
	// raster. A Raster::TEXTURE has a texid from creation but no storage until
	// rasterUnlock; setTexture must not sample it before then.
	bool32 hasStorage;
	bool32 autogenMipmap;
	int8   numLevels;
	uint8  filterMode;
	uint8  addressU;
	uint8  addressV;
};

extern int32 nativeRasterOffset;
void registerNativeRaster(void);

#define GETMINIRASTEREXT(raster) PLUGINOFFSET(MiniRaster, raster, rw::mini::nativeRasterOffset)

void setTexture(int32 stage, Texture *tex);
// Re-issue the mirrored stage-0 texture binding after a backend operation
// (rasterUnlock's upload, rasterRenderFast's copy) clobbered MiniGL's actual
// binding. currentTextureRaster cannot simply be cleared: im2DSubmit and
// getRenderState(TEXTURERASTER) use it as the RW render state.
void restoreTextureBinding(void);
// Drop the mirrored stage-0 texture if it is the raster being destroyed, so a
// stale pointer cannot be dereferenced by the next upload/bind refresh.
void evictTextureBinding(Raster *raster);

// device callbacks shared with mini.cpp
void setRenderState(int32 state, void *value);
void *getRenderState(int32 state);

}	// namespace mini

#endif	/* RW_MINI */

}	// namespace rw

#endif	/* RW_MINI_H */
