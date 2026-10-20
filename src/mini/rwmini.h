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
};
extern MiniCaps miniCaps;

// Instance data: interleaved client vertex arrays, no GL buffer objects.
struct AttribDesc
{
	uint32 index;	// 0=pos 1=color 2=tex0 3=normal (see AttribIndices)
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
	// Appended: per-vertex object-space normals for the QPU lighting path. The
	// CPU path reads geo->morphTargets[0].normals directly, so this attribute
	// exists only while RwMiniOptions::miniLightQpu / _PRELIT is set; with QPU
	// off the interleaved layout is unchanged.
	ATTRIB_NORMAL,
};

struct InstanceData
{
	uint32    numIndex;
	uint32    minVert;
	int32     numVertices;
	Material *material;
	bool32    vertexAlpha;
	uint32    offset;	// byte offset into indexBuffer
	// Set by the draw-sort merge when this entry coalesces >1 original
	// material range. storeLitColors then iterates the index range (numIndex)
	// instead of the [minVert,minVert+numVertices) span, because a merged span
	// can cover vertices owned by another material.
	bool32    merged;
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
	uint32      litStamp;
	void       *litAtomic;
	// Per-geometry lighting-input serial, bumped when normals or prelit colours
	// are re-uploaded. It is mixed into the per-atomic lit-colour key so every
	// atomic sharing this geometry recomputes, without invalidating unrelated
	// geometries (a global epoch made per-frame water normal edits thrash the
	// whole scene's CPU lighting).
	uint32      litSerial;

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

void setWorldMatrix(Matrix *mat);
// Re-applies the camera projection/view captured in beginUpdate() if a 2D draw
// has since overwritten the (global) MiniGL matrix stacks. No-op otherwise.
void applyCameraMatrices(void);
// Bumped whenever the view matrix is (re)loaded (beginUpdate and the 2D-restore
// path). The QPU light-state cache is keyed on it because glLightfv(GL_POSITION)
// stores the direction in eye space at call time, so a view change invalidates
// every cached light even when the object-space light state is unchanged.
extern uint32 miniViewSerial;
// Copy the column-major camera view captured in beginUpdate(). The QPU light
// path computes eye-space directions and uploads them under an identity
// modelview, so it needs the same view the normal transform will use.
void getViewMatrix(float32 *out);

// Diagnostic coverage counters for the QPU A/B (not part of the ABI-pinned
// RwMiniStats). Counted once per world atomic while miniStatsEnabled.
extern uint32 miniQpuAtomics;
extern uint32 miniCpuLitAtomics;
extern uint32 miniCpuPrelitAtomics;	// CPU-lit, PRELIT, !MODULATE
extern uint32 miniCpuPrelitModAtomics;	// CPU-lit, PRELIT, MODULATE
extern uint32 miniCpuNonPrelitModAtomics;	// CPU-lit, !PRELIT, MODULATE
extern uint32 miniCpuScaledAtomics;	// CPU-lit, non-rigid LTM (overlaps)
// Submit one mesh's index range with chunked glDrawElements, bounded to the
// library's fixed scratch (see minipipe.cpp). Shared by the world-array
// renderCBs and the Im2D/Im3D array path so the bounds cannot drift.
void drawIndexedChunks(uint32 primType, const uint16 *idx, int32 numIndex);
void *destroyNativeData(void *object, int32, int32);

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

// device callbacks shared with mini.cpp
void setRenderState(int32 state, void *value);
void *getRenderState(int32 state);

}	// namespace mini

#endif	/* RW_MINI */

}	// namespace rw

#endif	/* RW_MINI_H */
