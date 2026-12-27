#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwanim.h"
#include "../rwengine.h"
#include "../rwplugins.h"
#include "../rwrender.h"

#include "mglapi.h"

#include "rwmini.h"
#include "miniarray.h"
#include "miniskin.h"
#include "minilight.h"

#define PLUGIN_ID 2

namespace rw {
namespace mini {

// CPU lighting coverage counters (diagnostic only). Incremented once per world
// atomic while miniStatsEnabled; mini.cpp's showRaster logs the deltas every
// 300 frames with the per-frame drawUs/call/vert averages. Kept out of
// RwMiniStats, whose 60-byte layout is pinned by the host test.
uint32 miniCpuLitAtomics;
uint32 miniCpuPrelitAtomics;	// CPU-lit, PRELIT, !MODULATE
uint32 miniCpuPrelitModAtomics;	// CPU-lit, PRELIT, MODULATE
uint32 miniCpuNonPrelitModAtomics;	// CPU-lit, !PRELIT, MODULATE

// ---------------------------------------------------------------------------
// Per-frame distinct-texture probe (RwMiniOptions::texUniq, off by default).
//
// binds/draws ≈ 0.96 only measures *consecutive* texture changes, not how many
// distinct textures a frame actually references. This tracks unique texture
// pointers bound in a frame: if distinct << draws, a texture-batched draw path
// can cut calls without an atlas; if distinct ≈ draws, ~500 distinct textures is
// the floor. Records nothing unless the option is set.
// ---------------------------------------------------------------------------
#define TEXUNIQ_CAP 4096
static void *texUniqSet[TEXUNIQ_CAP];
static int texUniqN;
static int texUniqOn = -1;
static unsigned long texUniqFrames, texUniqSum, texUniqMax;

static int
texUniqEnabled(void)
{
	if(texUniqOn < 0)
		texUniqOn = rwminiGetOptions()->texUniq ? 1 : 0;
	return texUniqOn;
}

static void
texUniqRecordTex(void *t)
{
	uintptr h;
	if(texUniqOn < 0)
		texUniqEnabled();
	if(texUniqOn <= 0 || t == nil)
		return;
	h = ((uintptr)t >> 4) & (TEXUNIQ_CAP - 1);
	while(texUniqSet[h]){
		if(texUniqSet[h] == t)
			return;
		h = (h + 1) & (TEXUNIQ_CAP - 1);
	}
	if(texUniqN >= TEXUNIQ_CAP - 1)
		return;
	texUniqSet[h] = t;
	texUniqN++;
}

extern "C" void
miniTexUniqFrameEnd(void)
{
	if(texUniqEnabled() <= 0)
		return;
	texUniqFrames++;
	texUniqSum += (unsigned long)texUniqN;
	if((unsigned long)texUniqN > texUniqMax)
		texUniqMax = (unsigned long)texUniqN;
	texUniqN = 0;
	memset(texUniqSet, 0, sizeof(texUniqSet));
}

extern "C" void
miniTexUniqDump(void)
{
	if(texUniqFrames == 0)
		return;
	miniLog("mini: texuniq: frames=%lu avg=%lu.%lu max=%lu",
	        texUniqFrames, texUniqSum/texUniqFrames,
	        (texUniqSum*10/texUniqFrames)%10, texUniqMax);
}

// ---------------------------------------------------------------------------
// Instance data lifecycle
// ---------------------------------------------------------------------------

// Deferred instance-data frees. With direct fetch the library reads the
// instance buffers in place, and MiniGL pipelines the drawing: re-instancing
// during world streaming would free memory that a control list not yet
// executed still reads. Retiring two flips later is enough and costs nothing
// in the normal path. Two generations are the minimum that covers the frame
// being drawn and the one submitted before the flip.
static void **deferList[2];
static uint32 deferCount[2], deferCap[2];
static int deferGen;

static void
miniDeferFree(void *p)
{
	if(p == nil)
		return;
	if(deferCount[deferGen] == deferCap[deferGen]){
		uint32 cap = deferCap[deferGen] ? deferCap[deferGen]*2 : 64;
		void **list = (void**)rwMalloc(cap*sizeof(void*), MEMDUR_GLOBAL);
		// Growing the queue failed. Freeing now would be exactly the
		// use-after-free direct fetch exists to prevent, so drop the pointer
		// instead: bounded to one generation, and only under OOM.
		if(list == nil){
			static int logged;
			if(!logged){
				logged = 1;
				miniLog("mini: deferred free list OOM; leaking instance buffers");
			}
			return;
		}
		if(deferCount[deferGen] > 0)
			memcpy(list, deferList[deferGen], deferCount[deferGen]*sizeof(void*));
		if(deferList[deferGen])
			rwFree(deferList[deferGen]);
		deferList[deferGen] = list;
		deferCap[deferGen] = cap;
	}
	deferList[deferGen][deferCount[deferGen]++] = p;
}

// Called from showRaster() after the flip: everything retired on the previous
// frame boundary is no longer reachable by the library.
void
miniRetireDeferredFrees(void)
{
	deferGen ^= 1;
	for(uint32 i = 0; i < deferCount[deferGen]; i++)
		rwFree(deferList[deferGen][i]);
	deferCount[deferGen] = 0;
}

uint32 miniVboGeneration;
int miniVboAlive;

void
freeInstanceData(Geometry *geometry)
{
	if(geometry->instData == nil ||
	   geometry->instData->platform != PLATFORM_MINI)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geometry->instData;
	geometry->instData = nil;
	// The library keeps a buffer's GPU copies until the frames reading them
	// have rendered, so the names can go at once. Names from an earlier
	// context went with it.
	if(miniVboAlive && header->vboGen == miniVboGeneration){
		GLuint names[5] = { (GLuint)header->vbo, (GLuint)header->ibo, (GLuint)header->nbo,
		                    (GLuint)header->cbo, (GLuint)header->skbo };
		if(names[0] || names[1] || names[2] || names[3] || names[4])
			glDeleteBuffers(5, names);
	}
	miniDeferFree(header->indexBuffer);
	miniDeferFree(header->vertexBuffer);
	miniDeferFree(header->leBuffer);
	miniDeferFree(header->lockWindows);
	miniDeferFree(header->attribDesc);
	miniDeferFree(header->inst);
	miniDeferFree(header);
}

void*
destroyNativeData(void *object, int32, int32)
{
	freeInstanceData((Geometry*)object);
	return object;
}

// ---------------------------------------------------------------------------
// Direct-fetch linear buffer
//
// minigl.library 30.x can read vertices in place if they are laid out as
// 3 big-endian float words for the position followed by 2 for UV0. Only the
// unskinned path builds such a buffer: skinning writes positions per atomic
// and MatFX supplies its own UV scratch, so both stay native.
// ---------------------------------------------------------------------------
static int
miniDirectEnabled(void)
{
	return rwminiGetOptions()->directFetch;
}

static uint32
miniBswap32(uint32 v)
{
	return (v >> 24) | ((v >> 8) & 0x0000FF00u) |
	       ((v << 8) & 0x00FF0000u) | (v << 24);
}

static void
miniLeWord(uint8 *dst, float32 f)
{
	uint32 w;
	memcpy(&w, &f, 4);
	w = miniBswap32(w);
	memcpy(dst, &w, 4);
}

static int
miniFillLeBuffer(Geometry *geo, InstanceDataHeader *header)
{
	if(header->leBuffer == nil || geo->morphTargets[0].vertices == nil)
		return 0;

	V3d *pos = geo->morphTargets[0].vertices;
	TexCoords *uv = geo->numTexCoordSets > 0 ? geo->texCoords[0] : nil;
	uint8 *d = header->leBuffer;
	for(uint32 i = 0; i < header->totalNumVertex; i++){
		miniLeWord(d + 0, pos[i].x);
		miniLeWord(d + 4, pos[i].y);
		miniLeWord(d + 8, pos[i].z);
		if(uv){
			miniLeWord(d + MINI_LE_TEXOFF, uv[i].u);
			miniLeWord(d + MINI_LE_TEXOFF + 4, uv[i].v);
		}else{
			memset(d + MINI_LE_TEXOFF, 0, 8);
		}
		d += MINI_LE_STRIDE;
	}
	return 1;
}

// Number of index-buffer entries one mesh contributes. Single source of truth
// for the 3*(L-2) triangle-strip-to-list expansion, shared by rangeIndexCapacity
// (which sizes the allocation) and buildMeshRanges (which writes it), so the two
// can never drift and under-size the buffer.
static uint32
meshRangeIndexCount(Mesh *mesh, bool convert)
{
	if(convert)
		return mesh->numIndices >= 3 ? 3*((uint32)mesh->numIndices - 2) : 0;
	return (uint32)mesh->numIndices;
}

// Index capacity the index buffer needs. Normally the mesh header's total
// index count; when the locked-window path converts triangle strips to
// triangle lists, each strip of L vertices becomes 3*(L-2) list indices.
// Otherwise no headroom is needed.
//
// Only expand when the list form is actually consumed: the locked-window
// submission (GL_TRIANGLES only, and only with client arrays). Direct-fetch
// geometry skips the locked windows, so expanding it would only triple the
// index count for nothing.
// Very large geometries (> RwMiniOptions::lockWinMaxVerts vertices) skip the
// locked-window path and keep their strips. Pure function of the vertex count so
// instancing (meshRangesConvert) and draw time always agree.
static inline bool
geoUnwindowed(uint32 numVerts)
{
	int x = rwminiGetOptions()->lockWinMaxVerts;
	return x > 0 && numVerts > (uint32)x;
}

static bool
meshRangesConvert(Geometry *geo)
{
	MeshHeader *meshh = geo->meshHeader;
	if(meshh->flags != MeshHeader::TRISTRIP)
		return 0;
	if(!rwminiGetOptions()->lockWin || !rwminiGetOptions()->lockArrays ||
	   !rwminiGetOptions()->vertexArrays)
		return 0;
	if(rwminiGetOptions()->directFetch && Skin::get(geo) == nil &&
	   geo->morphTargets[0].vertices != nil)
		return 0;
	if(geoUnwindowed((uint32)geo->numVertices))
		return 0;
	return 1;
}

static uint32
rangeIndexCapacity(Geometry *geo, bool convert)
{
	MeshHeader *meshh = geo->meshHeader;
	if(!convert)
		return meshh->totalIndices;
	Mesh *mesh = meshh->getMeshes();
	uint32 list = 0;
	for(uint32 i = 0; i < meshh->numMeshes; i++){
		list += meshRangeIndexCount(mesh, true);
		mesh++;
	}
	return list > meshh->totalIndices ? list : meshh->totalIndices;
}

// Fill header->inst (one entry per DFF mesh/material range) and the shared index
// buffer from the geometry's mesh header, in the original mesh order.
// `header->numMeshes` is the original count; ranges are never merged.
//
// With the locked-window path active, triangle-strip meshes are expanded to
// triangle lists (winding preserved) so drawLockedWindows() can submit them; a
// strip of L vertices becomes 3*(L-2) list indices.
static void
buildMeshRanges(Geometry *geo, InstanceDataHeader *header, bool convert)
{
	MeshHeader *meshh = geo->meshHeader;
	InstanceData *inst = header->inst;
	Mesh *mesh = meshh->getMeshes();
	uint32 n = meshh->numMeshes;
	uint32 offset = 0;
	uint32 maxBound = 0;
	header->primType = convert ? GL_TRIANGLES :
		(meshh->flags == MeshHeader::TRISTRIP ? GL_TRIANGLE_STRIP : GL_TRIANGLES);
	header->numMeshes = n;
	for(uint32 i = 0; i < n; i++){
		findMinVertAndNumVertices(mesh->indices, mesh->numIndices,
		                          &inst->minVert, &inst->numVertices);
		assert(inst->minVert != 0xFFFFFFFF);
		inst->material = mesh->material;
		inst->vertexAlpha = 0;
		inst->offset = offset;
		inst->winStart = 0;
		inst->winCount = 0;
		uint32 bound = inst->minVert + (uint32)inst->numVertices;
		if(bound > maxBound) maxBound = bound;
		if(convert){
			uint16 *dst = (uint16*)((uint8*)header->indexBuffer + offset);
			int32 cnt = 0;
			for(int32 v = 0; v + 2 < mesh->numIndices; v++){
				if(v & 1){
					dst[cnt++] = mesh->indices[v+1];
					dst[cnt++] = mesh->indices[v];
				}else{
					dst[cnt++] = mesh->indices[v];
					dst[cnt++] = mesh->indices[v+1];
				}
				dst[cnt++] = mesh->indices[v+2];
			}
			inst->numIndex = (uint32)cnt;
		}else{
			inst->numIndex = mesh->numIndices;
			memcpy((uint8*)header->indexBuffer + offset,
			       mesh->indices, inst->numIndex*2);
		}
		assert(meshRangeIndexCount(mesh, convert) == inst->numIndex);
		offset += inst->numIndex*2;
		mesh++;
		inst++;
	}
	header->maxIndexBound = maxBound;
	header->totalNumIndex = offset/2;
	assert(header->totalNumIndex <= rangeIndexCapacity(geo, convert));
}

// Partition one GL_TRIANGLES mesh into contiguous <=1024-vertex lock windows.
// If out == nil, only counts the windows needed (pass 1); otherwise writes
// them into out[] (pass 2). Matches drawLockedWindows() semantics verbatim.
static uint32
partitionMeshLockWindows(const uint16 *idx, int32 numIndex, uint32 minVert,
                         int32 numVertices, LockWindow *out)
{
	const int32 WINDOW = 1024;	// MGL_MAXVERTS
	int32 usable = numIndex - (numIndex % 3);
	if(usable < 3)
		return 0;
	// Fast path: entire mesh vertex span already fits in a single lock window.
	if(numVertices > 0 && numVertices <= WINDOW){
		if(out){
			out[0].idxOffset = 0;
			out[0].numIndex = (uint32)usable;
			out[0].firstVert = (uint16)minVert;
			out[0].numVerts = (uint16)numVertices;
		}
		return 1;
	}

	uint32 count = 0;
	int32 i = 0;
	while(i + 2 < usable){
		int32 a = idx[i], b = idx[i+1], c = idx[i+2];
		int32 wmin = a < b ? (a < c ? a : c) : (b < c ? b : c);
		int32 wmax = a > b ? (a > c ? a : c) : (b > c ? b : c);
		if(wmax - wmin + 1 > WINDOW){
			// Lone triangle spanning > WINDOW vertices: unlocked fallback.
			if(out){
				out[count].idxOffset = (uint32)i;
				out[count].numIndex = 3;
				out[count].firstVert = 0;
				out[count].numVerts = 0;
			}
			count++;
			i += 3;
			continue;
		}
		int32 t = i + 3;
		while(t + 2 < usable){
			int32 ta = idx[t], tb = idx[t+1], tc = idx[t+2];
			int32 nmin = wmin, nmax = wmax;
			if(ta < nmin) nmin = ta;
			if(ta > nmax) nmax = ta;
			if(tb < nmin) nmin = tb;
			if(tb > nmax) nmax = tb;
			if(tc < nmin) nmin = tc;
			if(tc > nmax) nmax = tc;
			if(nmax - nmin + 1 > WINDOW)
				break;
			wmin = nmin;
			wmax = nmax;
			t += 3;
		}
		if(out){
			out[count].idxOffset = (uint32)i;
			out[count].numIndex = (uint32)(t - i);
			out[count].firstVert = (uint16)wmin;
			out[count].numVerts = (uint16)(wmax - wmin + 1);
		}
		count++;
		i = t;
	}
	return count;
}

static void
buildLockWindows(InstanceDataHeader *header)
{
	if(header->primType != GL_TRIANGLES)
		return;
	const RwMiniOptions *opts = rwminiGetOptions();
	if(!opts->lockWin || !opts->lockArrays || !opts->vertexArrays)
		return;
	if(geoUnwindowed(header->totalNumVertex))
		return;

	uint32 total = 0;
	for(uint32 i = 0; i < header->numMeshes; i++){
		InstanceData *inst = &header->inst[i];
		const uint16 *idx = (const uint16*)((const uint8*)header->indexBuffer + inst->offset);
		total += partitionMeshLockWindows(idx, (int32)inst->numIndex,
		                                  inst->minVert, inst->numVertices, nil);
	}
	if(total == 0)
		return;

	LockWindow *wins = rwNewT(LockWindow, total, MEMDUR_EVENT | ID_GEOMETRY);
	if(wins == nil)
		return;

	uint32 pos = 0;
	for(uint32 i = 0; i < header->numMeshes; i++){
		InstanceData *inst = &header->inst[i];
		const uint16 *idx = (const uint16*)((const uint8*)header->indexBuffer + inst->offset);
		uint32 n = partitionMeshLockWindows(idx, (int32)inst->numIndex,
		                                    inst->minVert, inst->numVertices, wins + pos);
		inst->winStart = pos;
		inst->winCount = n;
		pos += n;
	}
	header->lockWindows = wins;
}

static InstanceDataHeader*
instanceMesh(rw::ObjPipeline *rwpipe, Geometry *geo)
{
	InstanceDataHeader *header = rwNewT(InstanceDataHeader, 1, MEMDUR_EVENT | ID_GEOMETRY);
	MeshHeader *meshh = geo->meshHeader;
	geo->instData = header;
	header->platform = PLATFORM_MINI;
	// rwNewT does not zero, and the render path treats any non-nil value as a
	// valid direct-fetch buffer.
	header->leBuffer = nil;
	header->lockWindows = nil;
	header->vbo = header->ibo = header->nbo = header->cbo = header->skbo = 0;
	header->vboGen = 0;
	header->vboDirty = 0;
	header->nboDirty = 0;
	header->cboDirty = 0;
	header->skboDirty = 0;

	header->serialNumber = meshh->serialNum;
	header->numMeshes = meshh->numMeshes;
	header->primType = meshh->flags == MeshHeader::TRISTRIP ? GL_TRIANGLE_STRIP : GL_TRIANGLES;
	header->totalNumVertex = geo->numVertices;
	header->inst = rwNewT(InstanceData, header->numMeshes, MEMDUR_EVENT | ID_GEOMETRY);

	// Capacity may exceed the raw index count when strips are expanded to lists
	// for the locked-window path; buildMeshRanges sets the used count.
	bool convert = meshRangesConvert(geo);
	header->indexBuffer = rwNewT(uint16, rangeIndexCapacity(geo, convert),
	                             MEMDUR_EVENT | ID_GEOMETRY);
	buildMeshRanges(geo, header, convert);
	buildLockWindows(header);

	header->vertexBuffer = nil;
	header->numAttribs = 0;
	header->attribDesc = nil;
	header->litStamp = 0;	// no lit colours computed yet
	header->litAtomic = nil;
	header->litMaterial = 0;
	header->litSerial = 1;
	return header;
}

static void
instance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	if(geo->flags & Geometry::NATIVE)
		return;

	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(geo->instData){
		assert(header->platform == PLATFORM_MINI);
		if(header->serialNumber != geo->meshHeader->serialNum)
			freeInstanceData(geo);
	}

	if(geo->instData == nil){
		geo->instData = instanceMesh(rwpipe, geo);
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 0);
		atomic->litStamp = 0;	// geometry (re)instanced: lit cache invalid
	}else if(geo->lockedSinceInst){
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 1);
		atomic->litStamp = 0;	// vertex/prelit data changed: lit cache invalid
	}

	geo->lockedSinceInst = 0;
}

static void
uninstance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	assert(0 && "can't uninstance");
}

static void
render(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	pipe->instance(atomic);
	assert(geo->instData != nil);
	assert(geo->instData->platform == PLATFORM_MINI);
	if(pipe->renderCB)
		pipe->renderCB(atomic, (InstanceDataHeader*)geo->instData);
}

void
ObjPipeline::init(void)
{
	this->rw::ObjPipeline::init(PLATFORM_MINI);
	this->impl.instance = mini::instance;
	this->impl.uninstance = mini::uninstance;
	this->impl.render = mini::render;
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
}

ObjPipeline*
ObjPipeline::create(void)
{
	ObjPipeline *pipe = rwNewT(ObjPipeline, 1, MEMDUR_GLOBAL);
	pipe->init();
	return pipe;
}

// ---------------------------------------------------------------------------
// Default pipeline
// ---------------------------------------------------------------------------

// Packed RGBA of the material colour. Shared by setMaterial (what is actually
// submitted) and the array-path dedup key (T3), so the two cannot drift.
static uint32
materialPackedRGBA(uint32 flags, const RGBA &color)
{
	static RGBA white = { 255, 255, 255, 255 };
	const RGBA *c = (flags & Geometry::MODULATE) ? &color : &white;
	return ((uint32)c->red<<24) | ((uint32)c->green<<16) |
	       ((uint32)c->blue<<8) | (uint32)c->alpha;
}

// Stamp of the material state that storeLitColors folds into the shared colour
// attribute. The store decision is per geometry/atomic, so every mesh's
// material is folded into one stamp; a change to any of them (vehicle respray
// writes the shared material colour every frame, CVisibilityPlugins and
// CVehicle::SetComponentAtomicAlpha write alpha) must invalidate the store.
//
// materialPackedRGBA already substitutes white for non-MODULATE geometry, so
// flags that cannot affect the stored colour do not change the stamp. PRELIT
// geometry keeps the baked vertex alpha and ignores material alpha (see
// storeLitVertex), so alpha is masked out there: an alpha-only change would
// otherwise force a store that cannot alter the result.
static uint32
litMaterialStamp(InstanceDataHeader *header, uint32 flags, bool prelit)
{
	// materialPackedRGBA substitutes white for non-MODULATE geometry, so its
	// stored colour cannot depend on the materials at all: the stamp is a
	// constant. Skip the per-mesh pass on the dominant static-world path.
	if(!(flags & Geometry::MODULATE))
		return 1;
	uint32 h = 2166136261u;
	InstanceData *inst = header->inst;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		uint32 mc = materialPackedRGBA(flags, inst->material->color);
		if(prelit)
			mc = (mc & 0xFFFFFF00u) | 0xFFu;
		h = (h ^ mc) * 16777619u;
	}
	return h ? h : 1u;
}

static void
setMaterial(uint32 flags, const RGBA &color, const SurfaceProperties &sp)
{
	// For prelit geometry the color array supplies the vertex colours; this
	// glColor is ignored when GL_COLOR_ARRAY is enabled. Derive it from the
	// same key the dedup compares, so the two cannot diverge.
	uint32 c = materialPackedRGBA(flags, color);
	glColor4ub((c >> 24) & 0xFF, (c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF);
}

// Should this mesh be alpha blended? Blending must be on whenever the final
// fragment alpha can be < 1, i.e. per-vertex alpha, material alpha, OR a
// texture whose alpha channel is not fully opaque. The texture case matters:
// GTA's neon glow planes (and lots of window/glass overlays) use an opaque
// material and opaque vertex colours with the transparency baked into the
// texture alpha. The D3D8 pipeline lets the app's global VERTEXALPHA render
// state enable blending for those; the old check here overrode that state per
// material and disabled it, so such a mesh rendered as a solid coloured quad
// (the "blue neon bar").
static bool32
meshNeedsBlend(InstanceData *inst, Material *m)
{
	// Blend only for vertex/material alpha or genuinely smooth texture alpha
	// (rotor blur, glass). Binary texture alpha (plants, trees) is a cutout and
	// is handled by alpha test, matching GL3; blending it makes the edges mix
	// with the background and produces the visible fringe.
	if(inst->vertexAlpha || m->color.alpha != 0xFF)
		return 1;
	if(m->texture && m->texture->raster &&
	   GETMINIRASTEREXT(m->texture->raster)->hasSmoothAlpha)
		return 1;
	return 0;
}

// ---------------------------------------------------------------------------
// The array-path budget is defined after defaultInstanceCB, which only needs
// the forward declaration here.
// ---------------------------------------------------------------------------
static bool arrayGeometryFits(InstanceDataHeader *header);

// ---------------------------------------------------------------------------
// CPU per-vertex lighting (LIGHT geometry)
// ---------------------------------------------------------------------------
// GTA:VC buildings are TRISTRIP|POS|TEX|NORMALS|LIGHT, so they relied on
// real-time ambient+directional lighting that the MINI backend never
// implemented (it renders them as texture*white). Compute the lighting here and
// feed it through the normal colour path. See minilight.h for the math.

// LIGHT geometry is shaded at runtime, mirroring librw's GL3 default shader:
//     color = clamp(base + ambient + sum(dir) max(0,dot(N,-dir))) * matColor
// with base = 0 for non-prelit geometry. Every directional the engine reports
// is applied, including the night sun below the horizon (setting the world's
// m_VectorToSun, Timecycle.cpp:z = 0.2 - cos(angle)) — GL3 does this too and
// it is what keeps night walls bright.
//
// PRELIT geometry is served too, with base = the baked prelit colour, matching
// GL3 (which adds ambient/dynamic to prelit). The alpha handling differs for
// prelit (see storeLitColors): material alpha is NOT multiplied into prelit
// meshes, because MODULATE prelit materials can carry alpha 0 and doing so made
// them vanish on real HW.
static bool
geoNeedsLitColor(uint32 flags)
{
	return (flags & Geometry::LIGHT) != 0;
}

// Per-atomic lit colours. The result depends on the atomic's LTM, so a single
// shared (or per-geometry) buffer would thrash for a geometry instanced by
// several differently-oriented atomics. Freed in Atomic::destroy/setGeometry.
static RGBA*
ensureAtomicLitColors(Atomic *atomic, uint32 n)
{
	if(atomic->litColors == nil && n != 0)
		atomic->litColors = rwNewT(RGBA, n, MEMDUR_EVENT);
	return atomic->litColors;
}

// Mirror of World::enumerateLights + gl3::setLights: summed ambient plus the
// directionals that actually light atomics (LIGHTATOMICS + geometry NORMALS).
// GTA's dynamic point lights go through the ambient/directional colours
// (CPointLights -> SetAmbientAndDirectionalColours), not RpLight locals, so the
// point/spot terms of the GL3 shader are intentionally not implemented.
// modelSpace: the CPU path's directions, M^T*d; otherwise world space, for GL
// lights set under the view matrix (miniSetGpuLightDirs).
static bool
gatherMiniLights(Atomic *atomic, bool needDirs, bool modelSpace, MiniLightState *ls)
{
	ls->ambR = 0.0f;
	ls->ambG = 0.0f;
	ls->ambB = 0.0f;
	ls->numDir = 0;
	World *w = (World*)engine->currentWorld;
	if(w == nil)
		return false;

	WorldLights lightData;
	Light *directionals[MINI_MAX_DIR_LIGHTS];
	lightData.directionals = needDirs ? directionals : nil;
	lightData.numDirectionals = needDirs ? MINI_MAX_DIR_LIGHTS : 0;
	// Point/spot lights are intentionally unsupported (GTA routes its dynamic
	// point lights through the ambient/directional colours); capacity 0 makes
	// enumerateLights skip its local-light scan entirely.
	lightData.locals = nil;
	lightData.numLocals = 0;

	w->enumerateLights(atomic, &lightData);

	ls->ambR = lightData.ambient.red;
	ls->ambG = lightData.ambient.green;
	ls->ambB = lightData.ambient.blue;

	if(!needDirs || lightData.numDirectionals <= 0)
		return true;

	int32 n = lightData.numDirectionals;
	if(n > MINI_MAX_DIR_LIGHTS)
		n = MINI_MAX_DIR_LIGHTS;
	// GL3 rotates the model normal by mat3(u_world) and dots it with the
	// world-space light direction, i.e. the effective model-space light is
	// M^T*d. Using the raw column dots of M reproduces that exactly, scale
	// included, so scaled atomics match the reference too. (GL3 applies every
	// directional the engine reports, including the night sun below the horizon,
	// so the MINI result stays bright at night instead of going dark.)
	Matrix *ltm = atomic->getFrame()->getLTM();
	int32 nd = 0;
	for(int32 i = 0; i < n; i++){
		Light *l = lightData.directionals[i];
		V3d d = l->getFrame()->getLTM()->at;	// unit length, world space
		if(modelSpace){
			ls->dir[nd].dx = ltm->right.x*d.x + ltm->right.y*d.y + ltm->right.z*d.z;
			ls->dir[nd].dy = ltm->up.x*d.x    + ltm->up.y*d.y    + ltm->up.z*d.z;
			ls->dir[nd].dz = ltm->at.x*d.x    + ltm->at.y*d.y    + ltm->at.z*d.z;
		}else{
			ls->dir[nd].dx = d.x;
			ls->dir[nd].dy = d.y;
			ls->dir[nd].dz = d.z;
		}
		ls->dir[nd].r = l->color.red;
		ls->dir[nd].g = l->color.green;
		ls->dir[nd].b = l->color.blue;
		nd++;
	}
	ls->numDir = nd;
	return true;
}

// Quantised stamp of the lighting state (colours to 8 bits, matching the stored
// colour precision; model-space directions to ~1/127, i.e. <1 degree). Time of
// day moves the sun and the ambient continuously, so an exact-compare stamp
// would miss every frame; the quantised one lets an unchanged state reuse the
// colours already in the vertex buffer. Never returns 0 (0 = "no cache").
static uint32
lightStateHash(const MiniLightState *ls)
{
	uint32 h = 2166136261u;
	h = (h ^ (uint32)(int32)(ls->ambR*255.0f + 0.5f)) * 16777619u;
	h = (h ^ (uint32)(int32)(ls->ambG*255.0f + 0.5f)) * 16777619u;
	h = (h ^ (uint32)(int32)(ls->ambB*255.0f + 0.5f)) * 16777619u;
	h = (h ^ (uint32)ls->numDir) * 16777619u;
	for(int i = 0; i < ls->numDir; i++){
		const MiniDirLight *l = &ls->dir[i];
		h = (h ^ (uint32)(int32)(l->dx*127.0f + 0.5f)) * 16777619u;
		h = (h ^ (uint32)(int32)(l->dy*127.0f + 0.5f)) * 16777619u;
		h = (h ^ (uint32)(int32)(l->dz*127.0f + 0.5f)) * 16777619u;
		h = (h ^ (uint32)(int32)(l->r*255.0f + 0.5f)) * 16777619u;
		h = (h ^ (uint32)(int32)(l->g*255.0f + 0.5f)) * 16777619u;
		h = (h ^ (uint32)(int32)(l->b*255.0f + 0.5f)) * 16777619u;
	}
	return h ? h : 1u;
}

// Fill dst with the lit colour for the already-gathered state `ls`.
static void
computeMiniLitColors(Geometry *geo, const MiniLightState *ls, RGBA *dst)
{
	V3d *normals = geo->morphTargets != nil ? geo->morphTargets[0].normals : nil;
	bool prelit = (geo->flags & Geometry::PRELIT) != 0 && geo->colors != nil;
	bool hasNormals = normals != nil && ls->numDir > 0;
	uint32 n = geo->numVertices;

	// Fast path: no directional normal lighting (covers 99.7% of PRELIT world
	// geometries). Pure integer ambient addition with zero per-vertex floats.
	if(!hasNormals){
		int32 ar = (int32)(miniLightClamp01(ls->ambR) * 255.0f + 0.5f);
		int32 ag = (int32)(miniLightClamp01(ls->ambG) * 255.0f + 0.5f);
		int32 ab = (int32)(miniLightClamp01(ls->ambB) * 255.0f + 0.5f);
		if(prelit){
			const RGBA *src = geo->colors;
			for(uint32 i = 0; i < n; i++){
				int32 r = src[i].red   + ar; if(r > 255) r = 255;
				int32 g = src[i].green + ag; if(g > 255) g = 255;
				int32 b = src[i].blue  + ab; if(b > 255) b = 255;
				dst[i].red   = (uint8)r;
				dst[i].green = (uint8)g;
				dst[i].blue  = (uint8)b;
				dst[i].alpha = src[i].alpha;
			}
		}else{
			RGBA c;
			c.red = (uint8)ar; c.green = (uint8)ag; c.blue = (uint8)ab; c.alpha = 255;
			for(uint32 i = 0; i < n; i++)
				dst[i] = c;
		}
		return;
	}

	// GTA world materials are white with surfAmbient=surfDiffuse=1 (verified
	// across building/prop DFFs), so the surface factors are constants here.
	if(prelit){
		const RGBA *src = geo->colors;
		for(uint32 i = 0; i < n; i++){
			float base[3] = {
				src[i].red   * (1.0f/255.0f),
				src[i].green * (1.0f/255.0f),
				src[i].blue  * (1.0f/255.0f)
			};
			float nf[3] = { normals[i].x, normals[i].y, normals[i].z };
			float out[3];
			miniLightVertex(nf, ls, 1.0f, 1.0f, base, out);
			dst[i].red   = (uint8)(out[0]*255.0f + 0.5f);
			dst[i].green = (uint8)(out[1]*255.0f + 0.5f);
			dst[i].blue  = (uint8)(out[2]*255.0f + 0.5f);
			dst[i].alpha = src[i].alpha;
		}
	}else{
		static const float zeroBase[3] = { 0.0f, 0.0f, 0.0f };
		for(uint32 i = 0; i < n; i++){
			float nf[3] = { normals[i].x, normals[i].y, normals[i].z };
			float out[3];
			miniLightVertex(nf, ls, 1.0f, 1.0f, zeroBase, out);
			dst[i].red   = (uint8)(out[0]*255.0f + 0.5f);
			dst[i].green = (uint8)(out[1]*255.0f + 0.5f);
			dst[i].blue  = (uint8)(out[2]*255.0f + 0.5f);
			dst[i].alpha = 255;
		}
	}
}

// Exact rounded (a * b) / 255 for 8-bit channels with no hardware division.
static inline uint8
miniMulDiv255(uint32 a, uint32 b)
{
	uint32 t = a * b + 128u;
	return (uint8)((t + (t >> 8)) >> 8);
}

// Write lit*mat for one mesh's referenced vertices so the existing
// array/immediate colour paths pick it up unchanged. Non-prelit: GL3 multiplies
// by u_matColor.a, so carry the material alpha (MODULATE vehicle windows).
// Prelit: keep the baked prelit alpha and ignore material alpha — some MODULATE
// prelit materials carry alpha 0 and multiplying made them disappear on real HW.
// Each range tints its [minVert,minVert+numVertices) span.
static void
storeLitColors(uint8 *vb, uint32 colOff, uint32 stride, const RGBA *lit,
               InstanceData *inst, uint32 matPacked, bool prelit)
{
	int32 n = inst->numVertices;
	uint32 vi0 = inst->minVert;
	uint8 *d = vb + vi0*stride + colOff;
	const RGBA *c = lit + vi0;
	// Fast path: white material (no RGB tint, alpha unchanged).
	if(matPacked == 0xFFFFFFFFu || (prelit && (matPacked & 0xFFFFFF00u) == 0xFFFFFF00u)){
		for(int32 i = 0; i < n; i++, d += stride, c++)
			memcpy(d, c, 4);
		return;
	}
	uint32 mr = (matPacked >> 24) & 0xFF;
	uint32 mg = (matPacked >> 16) & 0xFF;
	uint32 mb = (matPacked >> 8) & 0xFF;
	uint32 ma = matPacked & 0xFF;
	if(prelit){
		for(int32 i = 0; i < n; i++, d += stride, c++){
			d[0] = miniMulDiv255(c->red,   mr);
			d[1] = miniMulDiv255(c->green, mg);
			d[2] = miniMulDiv255(c->blue,  mb);
			d[3] = c->alpha;
		}
	}else{
		for(int32 i = 0; i < n; i++, d += stride, c++){
			d[0] = miniMulDiv255(c->red,   mr);
			d[1] = miniMulDiv255(c->green, mg);
			d[2] = miniMulDiv255(c->blue,  mb);
			d[3] = (uint8)ma;
		}
	}
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;
	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool isLit = geoNeedsLitColor(geo->flags);
	bool needsColor = isPrelit || isLit;

	if(!reinstance){
		AttribDesc tmpAttribs[12];
		uint32 stride;
		a = tmpAttribs;
		stride = 0;

		// positions
		a->index = ATTRIB_POS;
		a->size = 3;
		a->type = 0;
		a->normalized = 0;
		a->offset = stride;
		stride += 12;
		a++;

		// vertex colours: prelit baked colours, and/or the slot the CPU
		// lighting pass fills for LIGHT geometry.
		if(needsColor){
			a->index = ATTRIB_COLOR;
			a->size = 4;
			a->type = 2;
			a->normalized = 1;
			a->offset = stride;
			stride += 4;
			a++;
		}

		// texcoords
		for(int32 n = 0; n < geo->numTexCoordSets; n++){
			a->index = ATTRIB_TEXCOORDS0;
			a->size = 2;
			a->type = 0;
			a->normalized = 0;
			a->offset = stride;
			stride += 8;
			a++;
		}

		header->numAttribs = a - tmpAttribs;
		for(a = tmpAttribs; a != &tmpAttribs[header->numAttribs]; a++)
			a->stride = stride;
		header->attribDesc = rwNewT(AttribDesc, header->numAttribs, MEMDUR_EVENT | ID_GEOMETRY);
		memcpy(header->attribDesc, tmpAttribs, header->numAttribs*sizeof(AttribDesc));

		header->vertexBuffer = rwNewT(uint8, header->totalNumVertex*stride, MEMDUR_EVENT | ID_GEOMETRY);
	}

	attribs = header->attribDesc;
	uint8 *verts = header->vertexBuffer;

	// positions
	if(!reinstance || geo->lockedSinceInst & Geometry::LOCKVERTICES){
		for(a = attribs; a->index != ATTRIB_POS; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].vertices,
			header->totalNumVertex, a->stride);
	}

	// prelit colours
	if(isPrelit && (!reinstance || geo->lockedSinceInst & Geometry::LOCKPRELIGHT)){
		for(a = attribs; a->index != ATTRIB_COLOR; a++)
			;
		// Convert colours per mesh and stash whether any vertex alpha is != 0xFF;
		// defaultRenderCB/skinRenderCB use it to enable GL_BLEND (mirrors
		// gl3pipe.cpp). Without it every prelit alpha-graded mesh (neon glows,
		// light beams, fades) renders opaque - the whole quad is drawn because
		// the alpha gradient is ignored. The per-mesh spans cover every
		// referenced vertex, so no whole-buffer pass is needed.
		InstanceData *inst = header->inst;
		for(uint32 i = 0; i < header->numMeshes; i++){
			inst->vertexAlpha = instColor(VERT_RGBA,
				verts + a->offset + a->stride*inst->minVert,
				geo->colors + inst->minVert,
				inst->numVertices, a->stride);
			inst++;
		}
		header->litStamp = 0;	// prelit slot refilled: invalidate the lit cache
		header->litAtomic = nil;
		header->litSerial++;	// baked colours changed: every atomic recomputes
	}else if(isLit && (!reinstance || geo->lockedSinceInst & Geometry::LOCKPRELIGHT)){
		for(a = attribs; a->index != ATTRIB_COLOR; a++)
			;
		// Opaque white baseline; defaultRenderCB overwrites the slot with the
		// lit colour per mesh before each draw.
		for(uint32 i = 0; i < header->totalNumVertex; i++){
			uint8 *d = verts + i*a->stride + a->offset;
			d[0] = d[1] = d[2] = d[3] = 255;
		}
		InstanceData *inst = header->inst;
		for(uint32 i = 0; i < header->numMeshes; i++){
			inst->vertexAlpha = 0;
			inst++;
		}
		header->litStamp = 0;	// slot reset to white: force a recompute
		header->litAtomic = nil;
	}

	// A normal edit changes the input of the CPU lighting pass, so invalidate
	// the per-atomic lit cache through the geometry serial.
	{
		bool normalEdit = reinstance &&
			(geo->lockedSinceInst & Geometry::LOCKNORMALS) != 0;
		if(normalEdit){
			header->litStamp = 0;
			header->litAtomic = nil;
			header->litSerial++;	// normals changed: every atomic recomputes
		}
	}

	// texcoords
	for(int32 n = 0; n < geo->numTexCoordSets; n++){
		if(!reinstance || geo->lockedSinceInst & (Geometry::LOCKTEXCOORDS<<n)){
			for(a = attribs; a->index != ATTRIB_TEXCOORDS0; a++)
				;
			instTexCoords(VERT_FLOAT2, verts + a->offset,
				geo->texCoords[n], header->totalNumVertex, a->stride);
		}
	}

	// The vertex buffer changed in place: its buffer object is re-uploaded at
	// the next draw.
	if(reinstance)
		header->vboDirty = header->nboDirty = header->cboDirty = header->skboDirty = 1;

	// Direct fetch: build/refill the linear buffer after the native arrays are
	// current. Only LOCKVERTICES/LOCKTEXCOORDS can invalidate it -- it holds
	// positions and UV0 and nothing else, so normal, prelit and material edits
	// leave it valid (CPU lighting writes colours into the native buffer).
	if(miniDirectEnabled() && rwminiGetOptions()->vertexArrays &&
	   Skin::get(geo) == nil){
		if(header->leBuffer == nil){
			header->leBuffer = rwNewT(uint8, header->totalNumVertex*MINI_LE_STRIDE,
			                          MEMDUR_EVENT | ID_GEOMETRY);
			if(!miniFillLeBuffer(geo, header)){
				rwFree(header->leBuffer);
				header->leBuffer = nil;
			}
		}else if(reinstance &&
		         (geo->lockedSinceInst & (Geometry::LOCKVERTICES | Geometry::LOCKTEXCOORDS))){
			if(!miniFillLeBuffer(geo, header)){
				miniDeferFree(header->leBuffer);
				header->leBuffer = nil;
			}
		}
	}
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	assert(0 && "can't uninstance");
}

// Submit one mesh's index range, chunked to stay under the library's fixed
// scratch. Triangle lists use a trichain[MGL_MAXVERTS*4] (== 4096) on-screen
// list, so cap at 4092 (a multiple of 3); strips use complete[]/visible[]
// sized MGL_MAXVERTS (== 1024) and write complete[count-3], visible[count-2],
// so cap at 1024. Strips keep a 2-vertex seam overlap between chunks. Shared
// by the world client-array paths and the Im2D/Im3D array path so the bounds
// cannot drift; the chunk lengths come from miniarray.h (host-tested).
void
drawIndexedChunks(uint32 primType, const uint16 *idx, int32 numIndex)
{
	int prof = miniStatsEnabled;
	if(primType == GL_TRIANGLE_STRIP){
		int32 start = 0;
		while(start < numIndex){
			int32 cnt = miniStripChunkLen(numIndex, start);
			glDrawElements(primType, (GLsizei)cnt, GL_UNSIGNED_SHORT, idx + start);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			if(start + cnt >= numIndex) break;
			start += cnt - 2;
		}
	}else if(primType == GL_TRIANGLE_FAN){
		// A fan keeps vertex 0 as its centre, so the tri-list multiple-of-3
		// chunking is invalid (it would both drop valid triangles and, past a
		// chunk boundary, re-centre on the wrong vertex). Engine fans are
		// small wedges (radar, <= 8 vertices); submit in one call. Callers
		// keep oversize fans off the array path (see im2DSubmit/im3DSubmit).
		if(numIndex >= 3){
			glDrawElements(primType, (GLsizei)numIndex, GL_UNSIGNED_SHORT, idx);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)numIndex;
			}
		}
	}else{
		for(int32 first = 0; first < numIndex; ){
			int32 cnt = miniTriChunkLen(numIndex, first);
			if(cnt < 3) break;
			glDrawElements(primType, (GLsizei)cnt, GL_UNSIGNED_SHORT, idx + first);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			first += cnt;
		}
	}
}

// The array pipeline transforms vertices by ABSOLUTE index; with
// mglChooseVertexBufferSize(32768) and clipping starting at size/2 the largest
// index must stay below 16384. Chunking bounds the per-call index COUNT, not
// the index MAGNITUDE, so geometries over the budget fall back to immediate
// mode (logged once). maxIndexBound is computed once at instancing.
// The MatFX ENVMAP pass (matfxEnvPass) also selects the array path.
static bool
arrayGeometryFits(InstanceDataHeader *header)
{
	if(header->maxIndexBound > 16384){
		static bool warned = false;
		if(!warned){
			warned = true;
			miniLog("mini: array path: geometry index bound %u > 16384, using immediate",
			        (unsigned)header->maxIndexBound);
		}
		return false;
	}
	return true;
}

// ---------------------------------------------------------------------------
// Client-array path helpers
// ---------------------------------------------------------------------------
// minigl.library 29.x implements the client-array/indexed path
// (glVertexPointer/glColorPointer/glTexCoordPointer + glDrawElements backed by
// its vertexarray pipeline).

// RwMiniOptions::lockWin: submit one GL_TRIANGLES index range as locked <=MGL_MAXVERTS
// (1024)-vertex windows, so PiStorm3D's DrawLockedTriangles "gather each vertex
// once" fast path engages. The unlocked indexed gather copies one vertex PER
// INDEX (no dedup); the locked path copies each locked vertex once and reuses it
// across the window. nulldraw_test measured ~14 ns/index locked vs ~75 ns/index
// unlocked. Each window compacts its triangles into scratch and locks exactly the
// vertex span they use; the library's fixed trichain means the window is then
// submitted as one or more <=4092-index draws under that single lock. A triangle
// spanning more than the cap (including the window's first triangle) falls back
// to an unlocked single draw. Scratch is grow-only (no per-draw alloc/free).
static uint16 *lockWinBuf;
static uint32 lockWinCap;

static void
drawLockedWindows(const uint16 *idx, int32 numIndex)
{
	const int32 WINDOW = 1024;	// MGL_MAXVERTS (library chunk/lock cap)
	uint16 *buf;
	int32 i;
	int prof = miniStatsEnabled;

	if(numIndex < 3)
		return;
	// Scratch holds one window's compacted triangles. A window is bounded by
	// vertex span, not by index count, so this can be larger than the 4092-index
	// per-glDrawElements limit; the draw below splits it into capped calls while
	// keeping the vertex span locked once.
	if(lockWinCap < (uint32)numIndex){
		uint16 *p = (uint16*)rwMalloc((uint32)numIndex*2, MEMDUR_GLOBAL);
		if(p == nil){
			drawIndexedChunks(GL_TRIANGLES, idx, numIndex);
			return;
		}
		if(lockWinBuf)
			rwFree(lockWinBuf);
		lockWinBuf = p;
		lockWinCap = (uint32)numIndex;
	}
	buf = lockWinBuf;

	i = 0;
	while(i + 2 < numIndex){
		int32 wmin = idx[i], wmax = idx[i];
		int32 outn = 0;
		int32 t = i;
		// Check the first triangle before accumulating the window. The old
		// outn>0 guard only applied to later triangles, so a first triangle
		// spanning more than WINDOW vertices silently produced an over-cap
		// lock (which the library declines) instead of the documented unlocked
		// fallback. Submit such a lone triangle unlocked and advance, so every
		// window starts with a triangle that fits.
		{
			int32 a = idx[i], b = idx[i+1], c = idx[i+2];
			int32 amin = a < b ? (a < c ? a : c) : (b < c ? b : c);
			int32 amax = a > b ? (a > c ? a : c) : (b > c ? b : c);
			if(amax - amin + 1 > WINDOW){
				glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, idx + i);
				if(prof){
					miniRenderStats.cur.chunks++;
					miniRenderStats.cur.verts += 3;
				}
				i += 3;
				continue;
			}
		}
		while(t + 2 < numIndex){
			int32 a = idx[t], b = idx[t+1], c = idx[t+2];
			int32 nmin = wmin, nmax = wmax;
			if(a < nmin) nmin = a;
			if(a > nmax) nmax = a;
			if(b < nmin) nmin = b;
			if(b > nmax) nmax = b;
			if(c < nmin) nmin = c;
			if(c > nmax) nmax = c;
			if(nmax - nmin + 1 > WINDOW)
				break;	// window would exceed the lock cap
			wmin = nmin;
			wmax = nmax;
			buf[outn++] = (uint16)a;
			buf[outn++] = (uint16)b;
			buf[outn++] = (uint16)c;
			t += 3;
		}
		if(outn == 0){
			// Unreachable after the check above (the first triangle fits), but
			// keep the unlocked fallback in case the window rule changes.
			glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, idx + i);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += 3;
			}
			i += 3;
			continue;
		}
		glLockArrays((GLint)wmin, (GLsizei)(wmax - wmin + 1));
		// MiniGL's locked gather copies the call's indices into a fixed
		// trichain[MGL_MAXVERTS*4] (4096), so split the window into <=4092-index
		// draws. The vertex span is transformed/projected once under this lock;
		// unlocking and re-locking per chunk would repeat that work.
		for(int32 k = 0; k < outn; k += MINI_ARRAY_TRI_CHUNK){
			int32 cnt = outn - k;
			if(cnt > MINI_ARRAY_TRI_CHUNK) cnt = MINI_ARRAY_TRI_CHUNK;
			glDrawElements(GL_TRIANGLES, (GLsizei)cnt, GL_UNSIGNED_SHORT, buf + k);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
		}
		glUnlockArrays();
		i = t;
	}
	if(i < numIndex){
		// Triangle-list ranges are multiples of 3 in practice; clamp anyway so
		// a malformed tail can never hand the library a partial triangle (its
		// draw loop reads idx[i+1]/idx[i+2]).
		int32 cnt = numIndex - i;
		cnt -= cnt % 3;
		if(cnt > 0){
			glDrawElements(GL_TRIANGLES, (GLsizei)cnt, GL_UNSIGNED_SHORT, idx + i);
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
		}
	}
}

static void
drawMeshLocked(InstanceDataHeader *header, InstanceData *inst, const uint16 *idx)
{
	if(header->lockWindows != nil){
		const LockWindow *w = header->lockWindows + inst->winStart;
		uint32 n = inst->winCount;
		for(uint32 i = 0; i < n; i++, w++){
			const uint16 *widx = idx + w->idxOffset;
			if(w->numVerts > 0){
				glLockArrays((GLint)w->firstVert, (GLsizei)w->numVerts);
				drawIndexedChunks(GL_TRIANGLES, widx, (int32)w->numIndex);
				glUnlockArrays();
			}else{
				drawIndexedChunks(GL_TRIANGLES, widx, (int32)w->numIndex);
			}
		}
		return;
	}
	drawLockedWindows(idx, (int32)inst->numIndex);
}

// Grow-on-demand scratch for CPU-skinned positions (3 floats/vertex). The skin
// math stays on the 68k; only the submission changes to client arrays.
static float *arraySkinPos = nil;
static uint32 arraySkinPosCap = 0;

static float*
arraySkinPosEnsure(uint32 numVerts)
{
	if(numVerts == 0)
		return nil;
	if(numVerts > arraySkinPosCap){
		if(arraySkinPos){
			rwFree(arraySkinPos);
			arraySkinPos = nil;
			arraySkinPosCap = 0;
		}
		arraySkinPos = (float*)rwMalloc(numVerts*3*sizeof(float), MEMDUR_GLOBAL);
		if(arraySkinPos)
			arraySkinPosCap = numVerts;
	}
	return arraySkinPos;
}

// The geometry's vertex and index buffers as buffer objects: made at its first
// unlit draw in this context, re-uploaded after a re-instance. 0 when they
// cannot be had; the draw then takes the client arrays.
static int
miniEnsureVbo(InstanceDataHeader *header, uint32 stride)
{
	if(!miniVboAlive || header->totalNumVertex == 0 || header->totalNumIndex == 0)
		return 0;
	if(header->vboGen != miniVboGeneration){
		GLuint names[5] = { 0, 0, 0, 0, 0 };
		glGenBuffers(5, names);
		if(names[0] == 0 || names[1] == 0 || names[2] == 0 || names[3] == 0 || names[4] == 0)
			return 0;
		header->vbo = names[0];
		header->ibo = names[1];
		header->nbo = names[2];
		header->cbo = names[3];
		header->skbo = names[4];
		header->vboGen = miniVboGeneration;
		header->vboDirty = 1;
		header->nboDirty = 1;
		header->cboDirty = 1;
		header->skboDirty = 1;
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, header->ibo);
		glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(header->totalNumIndex*2),
		             header->indexBuffer, GL_STATIC_DRAW);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	}
	if(header->vboDirty){
		glBindBuffer(GL_ARRAY_BUFFER, header->vbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(header->totalNumVertex*stride),
		             header->vertexBuffer, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		header->vboDirty = 0;
	}
	return 1;
}

// A GPU-lit geometry's normals (3 floats a vertex) into its third buffer
// object, after miniEnsureVbo. 0 when it has none.
static int
miniEnsureNbo(Geometry *geo, InstanceDataHeader *header)
{
	if(geo->morphTargets == nil || geo->morphTargets[0].normals == nil ||
	   header->vboGen != miniVboGeneration)
		return 0;
	if(header->nboDirty){
		glBindBuffer(GL_ARRAY_BUFFER, header->nbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(header->totalNumVertex*12),
		             geo->morphTargets[0].normals, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		header->nboDirty = 0;
	}
	return 1;
}

// A GPU-lit prelit geometry's baked colours (RGBA bytes) into its fourth
// buffer object, after miniEnsureVbo.
static int
miniEnsureCbo(Geometry *geo, InstanceDataHeader *header)
{
	if(geo->colors == nil || header->vboGen != miniVboGeneration)
		return 0;
	if(header->cboDirty){
		glBindBuffer(GL_ARRAY_BUFFER, header->cbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(header->totalNumVertex*4),
		             geo->colors, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		header->cboDirty = 0;
	}
	return 1;
}

// GL lighting reads a normal array, which prelit geometry without normals
// lacks: one shared buffer of (0,0,1), grown to the largest such geometry.
// No light is enabled for those draws, so the value never reaches a colour.
static struct { uint32 gen, name, verts; } flatNbo;

static uint32
miniFlatNormals(uint32 numVerts)
{
	if(flatNbo.gen != miniVboGeneration){
		flatNbo.gen = miniVboGeneration;
		flatNbo.name = flatNbo.verts = 0;
	}
	if(flatNbo.name == 0){
		GLuint name = 0;
		glGenBuffers(1, &name);
		flatNbo.name = name;
	}
	if(flatNbo.name != 0 && numVerts > flatNbo.verts){
		uint32 n = 4096;
		while(n < numVerts)
			n <<= 1;
		float32 *f = rwNewT(float32, n*3, MEMDUR_FUNCTION);
		if(f == nil)
			return 0;
		for(uint32 i = 0; i < n; i++){
			f[i*3] = 0.0f; f[i*3+1] = 0.0f; f[i*3+2] = 1.0f;
		}
		glBindBuffer(GL_ARRAY_BUFFER, flatNbo.name);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(n*12), f, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		rwFree(f);
		flatNbo.verts = n;
	}
	return flatNbo.name;
}

// Prelit geometry GL can light: it has baked colours, and since a lit vertex
// takes the material's alpha, no mesh may carry vertex alpha.
static bool
prelitGpuLightable(Geometry *geo, InstanceDataHeader *header)
{
	if(geo->colors == nil)
		return false;
	InstanceData *inst = header->inst;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		if(inst->vertexAlpha)
			return false;
	}
	return true;
}

// drawIndexedChunks for the bound element buffer: `offset` is the mesh's byte
// offset in it. The same chunk lengths, so a draw the library gathers instead
// stays inside its scratch.
static void
drawIndexedChunksVbo(uint32 primType, uint32 offset, int32 numIndex)
{
	int prof = miniStatsEnabled;
	if(primType == GL_TRIANGLE_STRIP){
		int32 start = 0;
		while(start < numIndex){
			int32 cnt = miniStripChunkLen(numIndex, start);
			glDrawElements(primType, (GLsizei)cnt, GL_UNSIGNED_SHORT,
			               (const GLvoid*)(size_t)(offset + (uint32)start*2));
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			if(start + cnt >= numIndex) break;
			start += cnt - 2;
		}
	}else{
		for(int32 first = 0; first < numIndex; ){
			int32 cnt = miniTriChunkLen(numIndex, first);
			if(cnt < 3) break;
			glDrawElements(primType, (GLsizei)cnt, GL_UNSIGNED_SHORT,
			               (const GLvoid*)(size_t)(offset + (uint32)first*2));
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			first += cnt;
		}
	}
}

// GPU lighting for LIGHT geometry: the engine's directionals become GL
// directional lights and MiniGL lights every vertex in its shaders -- GL3's
// clamp(base + ambient + sum(dir)) * matColor, except that GL clamps after the
// material multiply. Not prelit: the ambient is the light-model ambient, the
// material colour GL's ambient and diffuse. Prelit: colour material tracks the
// AMBIENT with the light-model ambient set to matColor, so the baked colour
// comes out base * matColor, and the emission is ambient * matColor. State is
// set only when it changes, the positions whenever the view matrix or a
// direction does.
static struct {
	uint32  gen;
	int32   numDir, enabled;
	uint32  inited;                 // lights whose ambient and specular are 0
	int32   matInit;                // material specular is 0
	int32   cmInit;                 // colour material tracks the ambient
	float32 lmAmb[3], emi[3];
	float32 col[MINI_MAX_DIR_LIGHTS*3];
	float32 dir[MINI_MAX_DIR_LIGHTS*3];
	float32 view[16];
} gpuLight;

static bool
miniApplyGpuLights(const MiniLightState *ls, Matrix *ltm)
{
	static const GLfloat zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	const float32 *view = miniViewMatrix();
	float32 dirs[MINI_MAX_DIR_LIGHTS*3];
	int32 n = ls->numDir, i;
	bool move;

	if(view == nil)
		return false;
	if(gpuLight.gen != miniVboGeneration){
		memset(&gpuLight, 0, sizeof(gpuLight));
		gpuLight.gen = miniVboGeneration;
		gpuLight.numDir = -1;
		gpuLight.lmAmb[0] = -1.0f;
		gpuLight.emi[0] = -1.0f;
	}
	for(i = 0; i < n; i++){
		const MiniDirLight *l = &ls->dir[i];
		float32 *c = &gpuLight.col[i*3];
		if(!(gpuLight.inited & (1u << i))){
			glLightfv(GL_LIGHT0 + i, GL_AMBIENT, zero);
			glLightfv(GL_LIGHT0 + i, GL_SPECULAR, zero);
			gpuLight.inited |= 1u << i;
			c[0] = -1.0f;
		}
		if(l->r != c[0] || l->g != c[1] || l->b != c[2]){
			GLfloat d[4] = { l->r, l->g, l->b, 1.0f };
			glLightfv(GL_LIGHT0 + i, GL_DIFFUSE, d);
			c[0] = l->r; c[1] = l->g; c[2] = l->b;
		}
		dirs[i*3] = l->dx; dirs[i*3+1] = l->dy; dirs[i*3+2] = l->dz;
	}
	move = n != gpuLight.numDir ||
	       memcmp(view, gpuLight.view, sizeof(gpuLight.view)) != 0 ||
	       memcmp(dirs, gpuLight.dir, n*3*sizeof(float32)) != 0;
	if(move){
		miniSetGpuLightDirs(dirs, n);
		memcpy(gpuLight.dir, dirs, n*3*sizeof(float32));
		memcpy(gpuLight.view, view, sizeof(gpuLight.view));
		gpuLight.numDir = n;
		setWorldMatrix(ltm);
	}
	for(i = n; i < gpuLight.enabled; i++)
		glDisable(GL_LIGHT0 + i);
	for(i = gpuLight.enabled; i < n; i++)
		glEnable(GL_LIGHT0 + i);
	gpuLight.enabled = n;
	if(!gpuLight.matInit){
		glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, zero);
		gpuLight.matInit = 1;
	}
	return true;
}

static void
gpuLightModelAmbient(float32 r, float32 g, float32 b)
{
	if(r != gpuLight.lmAmb[0] || g != gpuLight.lmAmb[1] || b != gpuLight.lmAmb[2]){
		GLfloat a[4] = { r, g, b, 1.0f };
		glLightModelfv(GL_LIGHT_MODEL_AMBIENT, a);
		gpuLight.lmAmb[0] = r; gpuLight.lmAmb[1] = g; gpuLight.lmAmb[2] = b;
	}
}

static void
gpuEmission(float32 r, float32 g, float32 b)
{
	if(r != gpuLight.emi[0] || g != gpuLight.emi[1] || b != gpuLight.emi[2]){
		GLfloat e[4] = { r, g, b, 1.0f };
		glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, e);
		gpuLight.emi[0] = r; gpuLight.emi[1] = g; gpuLight.emi[2] = b;
	}
}

// One GPU-lit atomic: positions and s,t from its vertex buffer object, normals
// from its third, indices from its element buffer, GL lighting on. Prelit: the
// baked colours from its fourth as the tracked ambient, the shared flat
// normals when it has none. false when any of that cannot be had; the caller
// then lights it on the CPU.
static bool
miniDrawGpuLit(Atomic *atomic, InstanceDataHeader *header, uint32 flags, uint32 stride,
               uint32 posOff, uint32 texOff, bool hasTex, bool prelit, int prof)
{
	Geometry *geo = atomic->geometry;
	bool hasNormals = geo->morphTargets != nil && geo->morphTargets[0].normals != nil;
	uint32 nbo;
	MiniLightState ls;

	if(!prelit && !hasNormals)
		return false;
	if(!gatherMiniLights(atomic, hasNormals, false, &ls))
		return false;
	// Colour material takes MiniGL's one-light shaders, which light the first
	// enabled light only.
	if(prelit && ls.numDir > 1)
		return false;
	if(!miniEnsureVbo(header, stride) || (prelit && !miniEnsureCbo(geo, header)))
		return false;
	nbo = hasNormals ? (miniEnsureNbo(geo, header) ? header->nbo : 0)
	                 : miniFlatNormals(header->totalNumVertex);
	if(nbo == 0)
		return false;
	if(!miniApplyGpuLights(&ls, atomic->getFrame()->getLTM()))
		return false;

	glEnable(GL_LIGHTING);
	if(prelit){
		if(!gpuLight.cmInit){
			glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT);
			gpuLight.cmInit = 1;
		}
		glEnable(GL_COLOR_MATERIAL);
	}else{
		gpuLightModelAmbient(ls.ambR, ls.ambG, ls.ambB);
		gpuEmission(0.0f, 0.0f, 0.0f);
	}
	miniSetDirectArrays(0);
	miniSetClientArrays(1, prelit, hasTex);
	glEnableClientState(GL_NORMAL_ARRAY);
	glBindBuffer(GL_ARRAY_BUFFER, header->vbo);
	glVertexPointer(3, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)posOff);
	if(hasTex)
		glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)texOff);
	if(prelit){
		glBindBuffer(GL_ARRAY_BUFFER, header->cbo);
		glColorPointer(4, GL_UNSIGNED_BYTE, 4, (const GLvoid*)0);
	}
	glBindBuffer(GL_ARRAY_BUFFER, nbo);
	glNormalPointer(GL_FLOAT, 12, (const GLvoid*)0);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, header->ibo);

	InstanceData *inst = header->inst;
	Texture *lastTex = (Texture*)1;	// sentinel != any texture, incl. nil
	uint32 lastMat = 0;
	bool haveMat = false;
	int32 lastBlend = -1;
	for(int32 n = header->numMeshes; n > 0; n--, inst++){
		Material *m = inst->material;
		// Prelit keeps the baked alpha (opaque here), never the material's.
		uint32 mc = materialPackedRGBA(flags, m->color) | (prelit ? 0xFFu : 0u);
		if(!haveMat || mc != lastMat){
			GLfloat c[4] = { (GLfloat)(mc >> 24) / 255.0f, (GLfloat)((mc >> 16) & 0xFF) / 255.0f,
			                 (GLfloat)((mc >> 8) & 0xFF) / 255.0f, (GLfloat)(mc & 0xFF) / 255.0f };
			if(prelit){
				gpuLightModelAmbient(c[0], c[1], c[2]);
				gpuEmission(ls.ambR*c[0], ls.ambG*c[1], ls.ambB*c[2]);
			}
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, c);
			lastMat = mc;
			haveMat = true;
		}
		if(m->texture != lastTex){
			setTexture(0, m->texture);
			lastTex = m->texture;
			texUniqRecordTex(m->texture);
		}
		int32 blend = meshNeedsBlend(inst, m) ? 1 : 0;
		if(blend != lastBlend){
			setBlendEnabled(blend);
			lastBlend = blend;
		}
		drawIndexedChunksVbo(header->primType, inst->offset, (int32)inst->numIndex);
		if(prof)
			miniRenderStats.cur.drawCalls++;
	}

	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	glDisableClientState(GL_NORMAL_ARRAY);
	if(prelit)
		glDisable(GL_COLOR_MATERIAL);
	glDisable(GL_LIGHTING);
	return true;
}

static void
defaultRenderCBImpl(Atomic *atomic, InstanceDataHeader *header, bool allowGpuLit)
{
	Geometry *geo = atomic->geometry;
	uint32 flags = geo->flags;
	bool isPrelit = !!(flags & Geometry::PRELIT);
	uint32 stride = header->numAttribs ? header->attribDesc[0].stride : 0;
	uint8 *vb = header->vertexBuffer;
	int prof = miniStatsEnabled;
	unsigned int t0 = prof ? rwminiHostMicros() : 0;
	if(prof)
		miniRenderStats.cur.meshes++;

	// The 2D sky/horizon pass clobbers the global MiniGL matrices; restore the
	// camera projection/view before composing this mesh's world transform.
	applyCameraMatrices();
	Matrix *ltm = atomic->getFrame()->getLTM();
	setWorldMatrix(ltm);

	// Attribute offsets in the interleaved vertex buffer (built by
	// defaultInstanceCB); position is always first.
	uint32 posOff = 0, colOff = 0, texOff = 0;
	bool hasCol = false, hasTex = false;
	for(AttribDesc *a = header->attribDesc; a != header->attribDesc + header->numAttribs; a++){
		switch(a->index){
		case ATTRIB_POS:        posOff = a->offset; break;
		case ATTRIB_COLOR:      colOff = a->offset; hasCol = true; break;
		case ATTRIB_TEXCOORDS0: texOff = a->offset; hasTex = true; break;
		}
	}

	// Runtime lighting for LIGHT geometry (prelit or not): compute the base lit
	// colour and storeLitColors folds each mesh's material colour into the
	// interleaved colour slot just before that mesh is drawn. The cache is
	// per-atomic (atomic->litStamp/litColors) because the lit colours depend on
	// the atomic's LTM; a per-geometry stamp would thrash for geometry instanced
	// by several differently-oriented atomics. The shared colour slot is
	// re-stored only when it does not already hold this atomic's colours for
	// this light state and material state.
	bool isLit = geoNeedsLitColor(flags);
	bool needsColor = isPrelit || isLit;
	bool useArrays = rwminiGetOptions()->vertexArrays && arrayGeometryFits(header);

	// LIGHT geometry is lit by MiniGL on the GPU, drawn from buffer objects:
	// prelit geometry adds its baked colour as the colour-material ambient
	// when prelitGpuLightable. MatFX reads the CPU-lit colour back (allowGpuLit
	// false), so it keeps the CPU path below, as does everything declined.
	if(allowGpuLit && isLit && useArrays &&
	   (!isPrelit || prelitGpuLightable(geo, header)) &&
	   miniDrawGpuLit(atomic, header, flags, stride, posOff, texOff, hasTex, isPrelit, prof)){
		if(prof)
			miniRenderStats.cur.drawUs += rwminiHostMicros() - t0;
		return;
	}
	MiniLightState ls;
	bool storeColors = false;
	uint32 litH = 0;

	if(isLit){
		bool needDirs = geo->morphTargets != nil && geo->morphTargets[0].normals != nil;
		if(!gatherMiniLights(atomic, needDirs, true, &ls)){
			// No world: keep the opaque white baseline rather than black.
			isLit = false;
		}else{
			// One-shot: confirms the CPU path engaged and with which state
			// (integer milli-units; %f is unreliable in this libnix).
			static bool announced = false;
			if(!announced){
				announced = true;
				miniLog("mini: CPU lighting on: ambient=%d,%d,%d dirs=%d",
				        (int)(ls.ambR*1000.0f), (int)(ls.ambG*1000.0f),
				        (int)(ls.ambB*1000.0f), (int)ls.numDir);
			}
			// The per-geometry serial makes a geometry edit (normals or prelit
			// colours) invalidate every atomic sharing it, without touching
			// unrelated geometries (water relocks its normals every frame).
			litH = lightStateHash(&ls) ^ (header->litSerial * 2654435761u);
			if(litH == 0)
				litH = 1;
			if(atomic->litStamp != litH || atomic->litColors == nil){
				if(ensureAtomicLitColors(atomic, geo->numVertices) == nil)
					isLit = false;
				else{
					computeMiniLitColors(geo, &ls, atomic->litColors);
					atomic->litStamp = litH;
				}
			}
		}
	}
	if(isLit && !hasCol){
		// Instance data has no colour slot (feature toggled since instancing):
		// never write lit colours over the position attribute.
		isLit = false;
	}
	// Non-MODULATE lit geometry on the non-direct array path can point
	// glColorPointer directly at the per-atomic litColors buffer (tight RGBA,
	// stride 4). Keep direct-fetch (leBuffer) on the deferred-free vertexBuffer
	// because Atomic::destroy frees litColors immediately while a pipelined
	// direct-fetch control list may still reference it.
	// Unlit geometry goes the buffer-object way below; the direct-fetch buffer
	// serves only CPU-lit geometry, whose colours change per mesh.
	bool useLe = useArrays && header->leBuffer != nil && isLit;
	bool directLitColors = useArrays && !useLe && isLit &&
	                       !(flags & Geometry::MODULATE) &&
	                       atomic->litColors != nil;
	if(isLit && !directLitColors){
		// Material colour/alpha is baked into the same shared colour slot (see
		// storeLitColors), and the engine mutates shared materials at runtime
		// (SetVehicleColour every frame, alpha fading), so the material stamp
		// is part of the store decision. Reusing the cached lit colours is only
		// valid while light state, atomic and material state are all unchanged.
		uint32 matH = litMaterialStamp(header, flags, isPrelit);
		if(header->litStamp != litH || header->litAtomic != (void*)atomic ||
		   header->litMaterial != matH){
			storeColors = true;
			header->litStamp = litH;
			header->litAtomic = (void*)atomic;
			header->litMaterial = matH;
		}
	}

	if(prof && isLit){
		miniCpuLitAtomics++;
		if(isPrelit){
			if(flags & Geometry::MODULATE)
				miniCpuPrelitModAtomics++;
			else
				miniCpuPrelitAtomics++;
		}else if(flags & Geometry::MODULATE)
			miniCpuNonPrelitModAtomics++;
	}

	// minigl.library 29.x implements the client-array/indexed path
	// (glVertexPointer/glColorPointer/glTexCoordPointer + glDrawElements), so
	// submit each mesh with one (chunked) glDrawElements over the shared
	// interleaved vertex buffer instead of per-vertex immediate mode. Pointers
	// are set once per geometry; only the index range changes per mesh.
	// RwMiniOptions::vertexArrays=0 forces the immediate fallback. (Verified on
	// real PiStorm3D HW: GL_VERSION 1.1, glGetError clean, geometry renders.)
	if(useArrays){
		// Direct fetch: the library reads the 20-byte LE buffer in place. The
		// colour slot stays interleaved in the native buffer because CPU
		// lighting still writes there. Any array path that is not feeding an
		// LE buffer must switch the global state back off.
		// Unlit geometry from buffer objects: the library draws it from its GPU
		// copies, no gather. Lit colours are rewritten per mesh
		// (storeLitColors), so lit geometry keeps the client arrays. The
		// pointers become offsets into the bound buffer; the bindings are
		// cleared again, since Im2D/Im3D pass client pointers and indices.
		bool useVbo = !useLe && !isLit && miniEnsureVbo(header, stride);
		uint8 *posSrc = useLe ? header->leBuffer : vb + posOff;
		uint8 *texSrc = useLe ? header->leBuffer + MINI_LE_TEXOFF : vb + texOff;
		GLsizei posStride = useLe ? (GLsizei)MINI_LE_STRIDE : (GLsizei)stride;
		miniSetDirectArrays(useLe);
		miniSetClientArrays(1, needsColor && hasCol, hasTex);
		if(useVbo){
			glBindBuffer(GL_ARRAY_BUFFER, header->vbo);
			glVertexPointer(3, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)posOff);
			if(needsColor && hasCol)
				glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, (const GLvoid*)(size_t)colOff);
			if(hasTex)
				glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)texOff);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, header->ibo);
		}else{
			glVertexPointer(3, GL_FLOAT, posStride, posSrc);
			if(needsColor && hasCol){
				if(directLitColors)
					glColorPointer(4, GL_UNSIGNED_BYTE, 4, atomic->litColors);
				else
					glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, vb + colOff);
			}
			if(hasTex)
				glTexCoordPointer(2, GL_FLOAT, posStride, texSrc);
		}

		// RwMiniOptions::lockWin submits each GL_TRIANGLES draw as locked
		// <=1024-vertex windows (drawLockedWindows), so it manages its own locks;
		// otherwise the whole geometry is locked. The whole-geometry lock is inert
		// on PiStorm3D because DrawLockedTriangles declines when the lock spans
		// >MGL_MAXVERTS (1024) vertices, i.e. for most model geometry.
		// drawLockedWindows locks internally, so it must be gated on the same
		// lockArrays master switch as the whole-geometry lock; otherwise
		// lockArrays=0 would still lock via the windowed path. Locked windows
		// have no direct-fetch variant, so LE geometry skips them instead of
		// feeding the library the 20-byte layout. The whole-geometry lock is
		// skipped for LE too: MiniGL refuses glLockArrays while the transform
		// pipeline is disabled (GL_INVALID_OPERATION), which would also make the
		// paired glUnlockArrays error on a range that was never locked.
		int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays && !useLe &&
		              !useVbo && !geoUnwindowed(header->totalNumVertex);
		int doLock = !lockWin && rwminiGetOptions()->lockArrays && !useLe && !useVbo;
		if(doLock)
			glLockArrays(0, (GLsizei)header->totalNumVertex);

		// Skip redundant texture/material/blend state. Scoped to this renderCB
		// call (state may change between atomics). When GL_COLOR_ARRAY is
		// active, glColor4ub is ignored by GL, so skip setMaterial entirely.
		bool useColorArray = needsColor && hasCol;
		InstanceData *ainst = header->inst;
		int32 an = header->numMeshes;
		Texture *lastTex = (Texture*)1;	// sentinel != any texture, incl. nil
		uint32 lastMat = 0;
		bool haveMat = false;
		int32 lastBlend = -1;
		while(an--){
			Material *m = ainst->material;
			uint32 mc = materialPackedRGBA(flags, m->color);
			if(!useColorArray && (!haveMat || mc != lastMat)){
				setMaterial(flags, m->color, m->surfaceProps);
				lastMat = mc;
				haveMat = true;
			}
			if(m->texture != lastTex){
				setTexture(0, m->texture);
				lastTex = m->texture;
				texUniqRecordTex(m->texture);
			}
			int32 blend = meshNeedsBlend(ainst, m) ? 1 : 0;
			if(blend != lastBlend){
				setBlendEnabled(blend);
				lastBlend = blend;
			}
			const uint16 *idx = (uint16*)header->indexBuffer + ainst->offset/2;
			if(isLit && storeColors)
				storeLitColors(vb, colOff, stride, atomic->litColors, ainst, mc, isPrelit);
			if(useVbo)
				drawIndexedChunksVbo(header->primType, ainst->offset, (int32)ainst->numIndex);
			else if(lockWin && header->primType == GL_TRIANGLES)
				drawMeshLocked(header, ainst, idx);
			else
				drawIndexedChunks(header->primType, idx, (int32)ainst->numIndex);
			if(prof)
				miniRenderStats.cur.drawCalls++;
			ainst++;
		}

		if(doLock)
			glUnlockArrays();
		if(useVbo)
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

		if(prof)
			miniRenderStats.cur.drawUs += rwminiHostMicros() - t0;
		return;
	}

	// Immediate-mode fallback (RwMiniOptions::vertexArrays=0 or oversized
	// geometry). MiniGL's immediate vertex buffer is fixed at 256 entries, so
	// chunk to 192 to stay clear of it and leave room for clipping.
	miniSetDirectArrays(0);
	miniSetClientArrays(0, 0, 0);
	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;
	while(n--){
		Material *m = inst->material;
		setMaterial(flags, m->color, m->surfaceProps);
		setTexture(0, m->texture);
		setBlendEnabled(meshNeedsBlend(inst, m) ? 1 : 0);

		const uint16 *idx = (uint16*)header->indexBuffer + inst->offset/2;
		if(isLit && storeColors)
			storeLitColors(vb, colOff, stride, atomic->litColors, inst, materialPackedRGBA(flags, m->color), isPrelit);
		int32 numIndex = (int32)inst->numIndex;
		bool isStrip = header->primType == GL_TRIANGLE_STRIP;
		for(int32 first = 0; first < numIndex; ){
			int32 cnt = miniImmediateChunkLen(numIndex, first, isStrip);
			if(cnt == 0)
				break;
			glBegin(header->primType);
			for(int32 k = 0; k < cnt; k++){
				uint16 vi = idx[first + k];
				const float *p = (const float*)(vb + vi*stride + posOff);
				if(needsColor && hasCol){
					const uint8 *c = vb + vi*stride + colOff;
					glColor4ub(c[0], c[1], c[2], c[3]);
				}
				if(hasTex){
					const float *t = (const float*)(vb + vi*stride + texOff);
					glTexCoord2f(t[0], t[1]);
				}
				glVertex3f(p[0], p[1], p[2]);
			}
			glEnd();
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			if(first + cnt >= numIndex)
				break;
			first = miniImmediateChunkNext(first, cnt, isStrip);
		}
		if(prof)
			miniRenderStats.cur.drawCalls++;
		inst++;
	}

	if(prof)
		miniRenderStats.cur.drawUs += rwminiHostMicros() - t0;
}

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	defaultRenderCBImpl(atomic, header, true);
}

ObjPipeline*
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	return pipe;
}

// ---------------------------------------------------------------------------
// Skin (CPU skinning)
// ---------------------------------------------------------------------------
// MiniGL has no vertex-shader path, so skinned meshes were previously drawn
// unskinned (bind pose, no bone deformation): peds/NPCs appeared flat and
// unanimated. Skin on the CPU instead. For every vertex compute
//     p' = sum_i w_i * (skinToBone[bone_i] * p)
// using the HAnim hierarchy matrices and the skin's inverse bind matrices,
// following the same formula as the GL3 backend's uploadSkinMatrices().

// Copy the affine basis out of a librw Matrix into the dependency-free MiniMat
// consumed by miniskin.h. Flags/pads are intentionally dropped (never read on
// a composed skin matrix).
static inline void
miniMatFromMatrix(MiniMat *dst, const Matrix *src)
{
	dst->r[0] = src->right.x; dst->r[1] = src->right.y; dst->r[2] = src->right.z;
	dst->u[0] = src->up.x;    dst->u[1] = src->up.y;    dst->u[2] = src->up.z;
	dst->a[0] = src->at.x;    dst->a[1] = src->at.y;    dst->a[2] = src->at.z;
	dst->p[0] = src->pos.x;   dst->p[1] = src->pos.y;   dst->p[2] = src->pos.z;
}

static void
skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	// Positions/colours/texcoords are built exactly as the default pipeline;
	// bone indices/weights are read straight from the Skin at draw time.
	defaultInstanceCB(geo, header, reinstance);
}

// Skinned geometry on the GPU (GL_ARB_matrix_palette): its weights, then its
// bone indices, into its fifth buffer object.
static int
miniEnsureSkinBo(InstanceDataHeader *header, Skin *skin)
{
	uint32 n = header->totalNumVertex;

	if(header->vboGen != miniVboGeneration || skin->weights == nil || skin->indices == nil)
		return 0;
	if(header->skboDirty){
		uint8 *tmp = (uint8*)malloc((size_t)n*20);
		if(tmp == nil)
			return 0;
		memcpy(tmp, skin->weights, (size_t)n*16);
		memcpy(tmp + (size_t)n*16, skin->indices, (size_t)n*4);
		glBindBuffer(GL_ARRAY_BUFFER, header->skbo);
		glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(n*20), tmp, GL_STATIC_DRAW);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		free(tmp);
		header->skboDirty = 0;
	}
	return 1;
}

// One skinned atomic blended by MiniGL: the bind pose, colours and s,t from its
// vertex buffer object, weights and bone indices from its fifth, and bone i's
// modelview x skin matrix as palette matrix i. false when any of that cannot
// be had; the caller then skins on the CPU.
static bool
miniDrawSkinGpu(Atomic *atomic, InstanceDataHeader *header, Skin *skin, const MiniMat *skinMats,
                int32 nBones, uint32 flags, uint32 stride, uint32 posOff, uint32 colOff,
                uint32 texOff, bool useCol, bool hasTex, int prof)
{
	const float32 *mv = miniWorldModelView();
	uint32 n = header->totalNumVertex;

	if(mv == nil || !miniEnsureVbo(header, stride) || !miniEnsureSkinBo(header, skin))
		return false;

	miniSetMatrixMode(GL_MATRIX_PALETTE_ARB);
	for(int32 i = 0; i < nBones; i++){
		const MiniMat *s = &skinMats[i];
		float32 p[16];
		for(int r = 0; r < 3; r++){
			p[r]      = mv[r]*s->r[0] + mv[4+r]*s->r[1] + mv[8+r]*s->r[2];
			p[4 + r]  = mv[r]*s->u[0] + mv[4+r]*s->u[1] + mv[8+r]*s->u[2];
			p[8 + r]  = mv[r]*s->a[0] + mv[4+r]*s->a[1] + mv[8+r]*s->a[2];
			p[12 + r] = mv[r]*s->p[0] + mv[4+r]*s->p[1] + mv[8+r]*s->p[2] + mv[12+r];
		}
		p[3] = p[7] = p[11] = 0.0f;
		p[15] = 1.0f;
		glCurrentPaletteMatrixARB(i);
		glLoadMatrixf(p);
	}
	miniSetMatrixMode(GL_MODELVIEW);

	glEnable(GL_VERTEX_BLEND_ARB);
	glEnable(GL_MATRIX_PALETTE_ARB);
	glVertexBlendARB(4);
	miniSetDirectArrays(0);
	miniSetClientArrays(1, useCol, hasTex);
	glEnableClientState(GL_WEIGHT_ARRAY_ARB);
	glEnableClientState(GL_MATRIX_INDEX_ARRAY_ARB);
	glBindBuffer(GL_ARRAY_BUFFER, header->vbo);
	glVertexPointer(3, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)posOff);
	if(useCol)
		glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, (const GLvoid*)(size_t)colOff);
	if(hasTex)
		glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (const GLvoid*)(size_t)texOff);
	glBindBuffer(GL_ARRAY_BUFFER, header->skbo);
	glWeightPointerARB(4, GL_FLOAT, 16, (const GLvoid*)0);
	glMatrixIndexPointerARB(4, GL_UNSIGNED_BYTE, 4, (const GLvoid*)(size_t)(n*16));
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, header->ibo);

	InstanceData *inst = header->inst;
	Texture *lastTex = (Texture*)1;	// sentinel != any texture, incl. nil
	uint32 lastMat = 0;
	bool haveMat = false;
	int32 lastBlend = -1;
	for(int32 k = header->numMeshes; k > 0; k--, inst++){
		Material *m = inst->material;
		uint32 mc = materialPackedRGBA(flags, m->color);
		if(!useCol && (!haveMat || mc != lastMat)){
			setMaterial(flags, m->color, m->surfaceProps);
			lastMat = mc;
			haveMat = true;
		}
		if(m->texture != lastTex){
			setTexture(0, m->texture);
			lastTex = m->texture;
			texUniqRecordTex(m->texture);
		}
		int32 blend = meshNeedsBlend(inst, m) ? 1 : 0;
		if(blend != lastBlend){
			setBlendEnabled(blend);
			lastBlend = blend;
		}
		drawIndexedChunksVbo(header->primType, inst->offset, (int32)inst->numIndex);
		if(prof)
			miniRenderStats.cur.drawCalls++;
	}

	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	glDisableClientState(GL_WEIGHT_ARRAY_ARB);
	glDisableClientState(GL_MATRIX_INDEX_ARRAY_ARB);
	glDisable(GL_MATRIX_PALETTE_ARB);
	glDisable(GL_VERTEX_BLEND_ARB);
	return true;
}

static void skinRenderCBImpl(Atomic *atomic, InstanceDataHeader *header);

static void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	skinRenderCBImpl(atomic, header);
}

static void
skinRenderCBImpl(Atomic *atomic, InstanceDataHeader *header)
{
	Geometry *geo = atomic->geometry;
	uint32 flags = geo->flags;
	bool isPrelit = !!(flags & Geometry::PRELIT);
	// Skinned lighting would need skinned normals, which the MINI skin path
	// does not compute; keep prelit colours and the previous unlit behaviour.
	bool needsColor = isPrelit;
	uint32 stride = header->numAttribs ? header->attribDesc[0].stride : 0;
	uint8 *vb = header->vertexBuffer;
	Skin *skin = Skin::get(geo);
	HAnimHierarchy *hier = skin ? Skin::getHierarchy(atomic) : nil;
	int prof = miniStatsEnabled;
	unsigned int t0 = prof ? rwminiHostMicros() : 0;
	if(prof)
		miniRenderStats.cur.skinMeshes++;

	uint32 posOff = 0, colOff = 0, texOff = 0;
	bool hasCol = false, hasTex = false;
	for(AttribDesc *a = header->attribDesc; a != header->attribDesc + header->numAttribs; a++){
		switch(a->index){
		case ATTRIB_POS:        posOff = a->offset; break;
		case ATTRIB_COLOR:      colOff = a->offset; hasCol = true; break;
		case ATTRIB_TEXCOORDS0: texOff = a->offset; hasTex = true; break;
		}
	}

	// Per-bone skin-to-local matrices. The pure compose/blend math lives in
	// miniskin.h so the host test runs the identical code; only librw's
	// Matrix::invert stays here (type-flag dispatch is librw-owned).
	MiniMat skinMats[64];
	int32 nBones = 0;
	if(skin && skin->inverseMatrices && skin->indices && skin->weights &&
	   hier && hier->matrices){
		nBones = hier->numNodes;
		if(nBones > 64) nBones = 64;
		MiniMat invMini[64], hierMini[64];
		Matrix *invMats = (Matrix*)skin->inverseMatrices;
		// The old path cleared invMats[i].flags here; MiniMat ignores flags
		// entirely, so the shared skin data is no longer mutated.
		for(int32 i = 0; i < nBones; i++){
			miniMatFromMatrix(&invMini[i], &invMats[i]);
			miniMatFromMatrix(&hierMini[i], &hier->matrices[i]);
		}
		if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
			miniSkinComposeLocal(skinMats, invMini, hierMini, nBones);
		}else{
			Matrix invAtmMat;
			Matrix::invert(&invAtmMat, atomic->getFrame()->getLTM());
			MiniMat invLTM;
			miniMatFromMatrix(&invLTM, &invAtmMat);
			miniSkinComposeWorld(skinMats, invMini, hierMini, &invLTM, nBones);
		}
	}else if(skin){
		nBones = skin->numBones < 64 ? skin->numBones : 64;
		for(int32 i = 0; i < nBones; i++)
			miniMatIdentity(&skinMats[i]);
	}

	V3d *baseVerts = geo->morphTargets[0].vertices;
	bool doSkin = skin && skin->indices && skin->weights && nBones > 0;

	applyCameraMatrices();
	setWorldMatrix(atomic->getFrame()->getLTM());

	// MiniGL blends the vertices itself (GL_ARB_matrix_palette) when it can.
	if(doSkin && rwminiGetOptions()->vertexArrays && arrayGeometryFits(header) &&
	   miniDrawSkinGpu(atomic, header, skin, skinMats, nBones, flags, stride, posOff, colOff,
	                   texOff, needsColor && hasCol, hasTex, prof)){
		if(prof)
			miniRenderStats.cur.skinUs += rwminiHostMicros() - t0;
		return;
	}

	// Skinned array path: when skin data is present the CPU 4-weight blend
	// is unchanged, but the result goes into a scratch position array submitted
	// once with glVertexPointer, and colours/texcoords stay as strided pointers
	// over the original interleaved buffer (same vi numbering). Without skin
	// data (doSkin false) the interleaved buffer already holds the bind-pose
	// positions, so point straight at it and skip the scratch.
	// RwMiniOptions::vertexArrays=0 forces the immediate path below.
	if(rwminiGetOptions()->vertexArrays && arrayGeometryFits(header)){
		// Only indices below maxIndexBound are referenced, so the scratch need
		// not cover the whole vertex array.
		uint32 bound = header->maxIndexBound;
		if(bound > header->totalNumVertex)
			bound = header->totalNumVertex;
		float *skinPos = doSkin ? arraySkinPosEnsure(bound) : nil;
		if(!doSkin || skinPos){
			if(doSkin){
				for(uint32 vi = 0; vi < bound; vi++){
					V3d v = baseVerts[vi];
					miniSkinBlend(skinPos + vi*3, &v.x,
					              &skin->weights[vi*4], &skin->indices[vi*4],
					              nBones, skinMats);
				}
			}

			// Both sources here are native-endian: the skinned scratch is
			// filled by miniSkinBlend and the bind-pose source is the native
			// interleaved buffer. Never treat either as direct fetch.
			miniSetDirectArrays(0);
			miniSetClientArrays(1, needsColor && hasCol, hasTex);
			if(doSkin)
				glVertexPointer(3, GL_FLOAT, 12, skinPos);
			else
				glVertexPointer(3, GL_FLOAT, (GLsizei)stride, vb + posOff);
			if(needsColor && hasCol)
				glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, vb + colOff);
			if(hasTex)
				glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, vb + texOff);

			// Preprocess the skinned positions (and strided colour/tex arrays)
			// once for the whole mesh loop (see defaultRenderCB).
			// RwMiniOptions::lockWin reuses the world path's locked-window
			// submission (drawLockedWindows) so the library's gather-once path
			// engages for skinned geometry too; it locks internally, so the
			// whole-geometry lock is skipped then and both are gated on the same
			// lockArrays master switch.
			int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays &&
			              !geoUnwindowed(header->totalNumVertex);
			if(!lockWin && rwminiGetOptions()->lockArrays)
				glLockArrays(0, (GLsizei)(doSkin ? bound : header->totalNumVertex));

			// Skip redundant texture/material/blend state (per renderCB).
			bool useColorArray = needsColor && hasCol;
			InstanceData *ainst = header->inst;
			int32 an = header->numMeshes;
			Texture *lastTex = (Texture*)1;
			uint32 lastMat = 0;
			bool haveMat = false;
			int32 lastBlend = -1;
			while(an--){
				Material *m = ainst->material;
				uint32 mc = materialPackedRGBA(flags, m->color);
				if(!useColorArray && (!haveMat || mc != lastMat)){
					setMaterial(flags, m->color, m->surfaceProps);
					lastMat = mc;
					haveMat = true;
				}
				if(m->texture != lastTex){
					setTexture(0, m->texture);
					lastTex = m->texture;
					texUniqRecordTex(m->texture);
				}
				int32 blend = meshNeedsBlend(ainst, m) ? 1 : 0;
				if(blend != lastBlend){
					setBlendEnabled(blend);
					lastBlend = blend;
				}
				const uint16 *idx = (uint16*)header->indexBuffer + ainst->offset/2;
				if(lockWin && header->primType == GL_TRIANGLES)
					drawLockedWindows(idx, (int32)ainst->numIndex);
				else
					drawIndexedChunks(header->primType, idx, (int32)ainst->numIndex);
				if(prof)
					miniRenderStats.cur.drawCalls++;
				ainst++;
			}

			if(!lockWin && rwminiGetOptions()->lockArrays)
				glUnlockArrays();

			if(prof)
				miniRenderStats.cur.skinUs += rwminiHostMicros() - t0;
			return;
		}
	}

	// Immediate fallback (where the array path did not fit): the CPU 4-weight
	// blend is interleaved with the immediate submission.
	miniSetDirectArrays(0);
	miniSetClientArrays(0, 0, 0);
	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;
	while(n--){
		Material *m = inst->material;
		setMaterial(flags, m->color, m->surfaceProps);
		setTexture(0, m->texture);
		setBlendEnabled(meshNeedsBlend(inst, m) ? 1 : 0);

		const uint16 *idx = (uint16*)header->indexBuffer + inst->offset/2;
		int32 numIndex = (int32)inst->numIndex;
		bool isStrip = header->primType == GL_TRIANGLE_STRIP;
		for(int32 first = 0; first < numIndex; ){
			int32 cnt = miniImmediateChunkLen(numIndex, first, isStrip);
			if(cnt == 0)
				break;
			glBegin(header->primType);
			for(int32 k = 0; k < cnt; k++){
				uint16 vi = idx[first + k];
				V3d v = baseVerts[vi];
				float px = v.x, py = v.y, pz = v.z;
				if(doSkin){
					float p3[3];
					miniSkinBlend(p3, &v.x,
					              &skin->weights[vi*4], &skin->indices[vi*4],
					              nBones, skinMats);
					px = p3[0]; py = p3[1]; pz = p3[2];
				}
				if(needsColor && hasCol){
					const uint8 *c = vb + vi*stride + colOff;
					glColor4ub(c[0], c[1], c[2], c[3]);
				}
				if(hasTex){
					const float *t = (const float*)(vb + vi*stride + texOff);
					glTexCoord2f(t[0], t[1]);
				}
				glVertex3f(px, py, pz);
			}
			glEnd();
			if(prof){
				miniRenderStats.cur.chunks++;
				miniRenderStats.cur.verts += (unsigned int)cnt;
			}
			if(first + cnt >= numIndex)
				break;
			first = miniImmediateChunkNext(first, cnt, isStrip);
		}
		if(prof)
			miniRenderStats.cur.drawCalls++;
		inst++;
	}

	if(prof)
		miniRenderStats.cur.skinUs += rwminiHostMicros() - t0;
}

static void*
skinOpen(void *o, int32, int32)
{
	skinGlobals.pipelines[PLATFORM_MINI] = makeSkinPipeline();
	return o;
}

static void*
skinClose(void *o, int32, int32)
{
	((ObjPipeline*)skinGlobals.pipelines[PLATFORM_MINI])->destroy();
	skinGlobals.pipelines[PLATFORM_MINI] = nil;
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_MINI, 0, ID_SKIN,
	                       skinOpen, skinClose);
}

ObjPipeline*
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = skinInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = skinRenderCB;
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 1;
	return pipe;
}

// ---------------------------------------------------------------------------
// MatFX: ENVMAP (vehicle reflection) implemented as a CPU second pass below;
// BUMP/DUAL/UVTRANSFORM effects still fall through to the default pipe.
// ---------------------------------------------------------------------------

static void*
matfxOpen(void *o, int32, int32)
{
	matFXGlobals.pipelines[PLATFORM_MINI] = makeMatFXPipeline();
	return o;
}

static void*
matfxClose(void *o, int32, int32)
{
	((ObjPipeline*)matFXGlobals.pipelines[PLATFORM_MINI])->destroy();
	matFXGlobals.pipelines[PLATFORM_MINI] = nil;
	return o;
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_MINI, 0, ID_MATFX,
	                       matfxOpen, matfxClose);
}

// ---------------------------------------------------------------------------
// MatFX: vehicle env-map (ENVMAP) reflection
//
// The VC vehicle DFFs carry a MatFX ENVMAP effect on their body materials
// (RpMatFXMaterialGetEffects == 2) with a resolvable env-map texture. The GL3
// backend renders it as a second additive pass (gl3matfx.cpp):
//     uv    = normal2texcoord * inv(camLTM) * (world * objectNormal)
//     pass2 = litVertexColor * matColor * coefficient * envTex   (added to base)
// MINI has no shaders and no normal array, so the pass is computed on the CPU
// here: after the base defaultRenderCB, every ENVMAP mesh is redrawn in
// immediate mode with env-map texcoords derived from its vertex normals and an
// additive (ONE,ONE) blend, so the reflection sits on top of the matte body.
// Gate: RwMiniOptions::matfx (on by default).
// ---------------------------------------------------------------------------

// Persistent scratch for the array-path env pass (per-vertex env UV + modulated
// colour), grown on demand and kept for the engine lifetime.
static float *matfxUV = nil;
static uint8 *matfxCol = nil;
static uint32 matfxScratchCap = 0;

static bool
matfxEnsureScratch(uint32 n)
{
	if(matfxUV && n <= matfxScratchCap)
		return true;
	if(matfxUV) rwFree(matfxUV);
	if(matfxCol) rwFree(matfxCol);
	matfxUV = rwNewT(float, n*2, MEMDUR_GLOBAL);
	matfxCol = rwNewT(uint8, n*4, MEMDUR_GLOBAL);
	matfxScratchCap = (matfxUV && matfxCol) ? n : 0;
	return matfxUV != nil && matfxCol != nil;
}

// Whether the env pass can be lit by MiniGL (RwMiniOptions::gpuMatfx): LIGHT
// geometry, not prelit, with normals and a world. The lights are gathered in
// world space, as miniDrawGpuLit gathers them.
static bool
matfxGpuLights(Atomic *atomic, MiniLightState *ls)
{
	Geometry *geo = atomic->geometry;

	if(!rwminiGetOptions()->gpuMatfx || !geoNeedsLitColor(geo->flags) ||
	   (geo->flags & Geometry::PRELIT) ||
	   geo->morphTargets == nil || geo->morphTargets[0].normals == nil)
		return false;
	return gatherMiniLights(atomic, true, false, ls);
}

// NOTE: on the CPU (gpuLs nil) the modulated colour is read from the
// interleaved slot (vb + colOff), which defaultRenderCBImpl fills on its CPU
// lighting path. With gpuLs MiniGL lights the pass itself: the material is
// what the slot held (lit x packed material) times matColor x coefficient.
static void
matfxEnvPass(Atomic *atomic, InstanceDataHeader *header, const MiniLightState *gpuLs)
{
	if(!rwminiGetOptions()->matfx)
		return;
	if(engine == nil || engine->currentCamera == nil)
		return;
	Geometry *geo = atomic->geometry;
	if(geo == nil || geo->morphTargets[0].normals == nil)
		return;

	// Object normal -> env space is derived per mesh below from the material's
	// env frame (gl3matfx uploadEnvMatrix); nil frame falls back to the camera.
	uint32 stride = header->numAttribs ? header->attribDesc[0].stride : 0;
	uint8 *vb = header->vertexBuffer;
	uint32 posOff = 0, colOff = 0;
	bool hasCol = false;
	for(AttribDesc *a = header->attribDesc; a != header->attribDesc + header->numAttribs; a++){
		if(a->index == ATTRIB_POS) posOff = a->offset;
		else if(a->index == ATTRIB_COLOR){ colOff = a->offset; hasCol = true; }
	}
	V3d *normals = geo->morphTargets[0].normals;
	bool flipU = MatFX::envMapFlipU;
	int prof = miniStatsEnabled;

	// Early-out: the MatFX pipeline is also selected for non-ENVMAP effects
	// (DUAL/UVTRANSFORM), which have nothing for this pass to draw.
	{
		bool any = false;
		for(uint32 n = 0; n < header->numMeshes && !any; n++){
			MatFX *mfx = MatFX::get(header->inst[n].material);
			if(mfx == nil)
				continue;
			int32 ei = mfx->getEffectIndex(MatFX::ENVMAP);
			if(ei < 0)
				continue;
			MatFX::Env *env = &mfx->fx[ei].env;
			if(env->tex && env->tex->raster && env->coefficient != 0.0f && !env->fbAlpha)
				any = true;
		}
		if(!any)
			return;
	}

	applyCameraMatrices();
	setWorldMatrix(atomic->getFrame()->getLTM());
	if(gpuLs){
		if(!miniApplyGpuLights(gpuLs, atomic->getFrame()->getLTM()))
			return;
		setWorldMatrix(atomic->getFrame()->getLTM());
		glEnable(GL_LIGHTING);
		gpuLightModelAmbient(gpuLs->ambR, gpuLs->ambG, gpuLs->ambB);
		gpuEmission(0.0f, 0.0f, 0.0f);
	}

	// Additive env contribution over the already-drawn base pass. Depth state is
	// left as the base pass set it (env depth == base depth); only blending
	// changes and is restored below.
	setRenderState(SRCBLEND, (void*)BLENDONE);
	setRenderState(DESTBLEND, (void*)BLENDONE);
	setBlendEnabled(1);
	glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);

	// Prefer the client-array/indexed submission (the path the base pass uses)
	// over per-vertex immediate mode. The env UVs and the modulated colour need
	// their own arrays, filled per mesh into a persistent per-vertex scratch.
	// RwMiniOptions::lockWin reuses the world path's locked-window submission so
	// the env pass gets the library's gather-once path too; it is GL_TRIANGLES
	// only (strips keep drawIndexedChunks) and, like the base pass, is gated on
	// the lockArrays master switch.
	bool useArrays = rwminiGetOptions()->vertexArrays && arrayGeometryFits(header) &&
	                 matfxEnsureScratch(header->totalNumVertex);
	int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays &&
	              !geoUnwindowed(header->totalNumVertex);
	// The env pass supplies its own UV scratch and reads positions from the
	// native interleaved buffer, so it is never a direct-fetch draw.
	miniSetDirectArrays(0);
	if(useArrays){
		miniSetClientArrays(1, gpuLs == nil, 1);
		glVertexPointer(3, GL_FLOAT, (GLsizei)stride, vb + posOff);
		if(gpuLs){
			glEnableClientState(GL_NORMAL_ARRAY);
			glNormalPointer(GL_FLOAT, 0, normals);
		}else
			glColorPointer(4, GL_UNSIGNED_BYTE, 0, matfxCol);
		glTexCoordPointer(2, GL_FLOAT, 0, matfxUV);
	}else{
		miniSetClientArrays(0, 0, 0);
	}

	// Match defaultRenderCBImpl's directLitColors source: non-MODULATE,
	// non-direct lit atomics keep their lit colours in atomic->litColors.
	bool directLitCol = header->leBuffer == nil &&
	                    geoNeedsLitColor(geo->flags) &&
	                    !(geo->flags & Geometry::MODULATE) &&
	                    atomic->litColors != nil;
	Matrix *atomicLTM = atomic->getFrame()->getLTM();
	Frame *lastEnvFrame = nil;
	Matrix m;
	Texture *lastEnvTex = (Texture*)1;
	float sx = flipU ? -0.5f : 0.5f;

	InstanceData *inst = header->inst;
	for(uint32 n = 0; n < header->numMeshes; n++, inst++){
		Material *mat = inst->material;
		MatFX *mfx = MatFX::get(mat);
		if(mfx == nil)
			continue;
		int32 ei = mfx->getEffectIndex(MatFX::ENVMAP);
		if(ei < 0)
			continue;
		MatFX::Env *env = &mfx->fx[ei].env;
		if(env->tex == nil || env->tex->raster == nil || env->coefficient == 0.0f)
			continue;
		if(env->fbAlpha)
			continue;	// framebuffer-alpha env (water): not implemented yet

		// Env UV matrix from the material's env frame (matches gl3matfx's
		// uploadEnvMatrix): envN = inv(env->frame) * (world * objectNormal).
		// Cache across meshes sharing the same env frame (all vehicle meshes
		// share pMatFxIdentityFrame).
		Frame *ef = env->frame;
		if(ef == nil)
			ef = engine->currentCamera->getFrame();
		if(ef != lastEnvFrame){
			Matrix invE;
			Matrix::invert(&invE, ef->getLTM());
			Matrix::mult(&m, &invE, atomicLTM);
			lastEnvFrame = ef;
		}

		if(env->tex != lastEnvTex){
			setTexture(0, env->tex);
			lastEnvTex = env->tex;
		}

		// pass2 colour: litColor(normalised) * matColor(normalised) * coefficient
		float k = env->coefficient;
		float fr = (mat->color.red  * (1.0f/255.0f)) * k;
		float fg = (mat->color.green* (1.0f/255.0f)) * k;
		float fb = (mat->color.blue * (1.0f/255.0f)) * k;
		if(gpuLs){
			uint32 mp = materialPackedRGBA(geo->flags, mat->color);
			GLfloat c[4] = { (GLfloat)(mp >> 24) / 255.0f * fr,
			                 (GLfloat)((mp >> 16) & 0xFF) / 255.0f * fg,
			                 (GLfloat)((mp >> 8) & 0xFF) / 255.0f * fb,
			                 (GLfloat)(mp & 0xFF) / 255.0f };
			glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, c);
		}

		const uint16 *idx = (uint16*)header->indexBuffer + inst->offset/2;
		int32 numIndex = (int32)inst->numIndex;

		if(useArrays){
			// Pre-quantise colour scale factors once per mesh and iterate
			// unique vertices [minVert, minVert+numVertices) instead of every
			// triangle index (~3-6x fewer normal transforms per mesh).
			int32 kr = (int32)(fr * 255.0f + 0.5f); if(kr < 0) kr = 0; else if(kr > 255) kr = 255;
			int32 kg = (int32)(fg * 255.0f + 0.5f); if(kg < 0) kg = 0; else if(kg > 255) kg = 255;
			int32 kb = (int32)(fb * 255.0f + 0.5f); if(kb < 0) kb = 0; else if(kb > 255) kb = 255;
			uint32 vStart = inst->minVert;
			uint32 vEnd = vStart + (uint32)inst->numVertices;
			if(vEnd > header->totalNumVertex)
				vEnd = header->totalNumVertex;
			const float mrx = m.right.x, mux = m.up.x, maxx = m.at.x;
			const float mry = m.right.y, muy = m.up.y, may = m.at.y;
			if(gpuLs){
				float *uv = matfxUV + vStart*2;
				for(uint32 vi = vStart; vi < vEnd; vi++, uv += 2){
					V3d on = normals[vi];
					float vx = on.x*mrx + on.y*mux + on.z*maxx;
					float vy = on.x*mry + on.y*muy + on.z*may;
					uv[0] = 0.5f + sx*vx;
					uv[1] = 0.5f + 0.5f*vy;
				}
			}else if(hasCol){
				const uint8 *cSrc = directLitCol
					? (const uint8*)(atomic->litColors + vStart)
					: (vb + vStart*stride + colOff);
				uint32 cStep = directLitCol ? 4u : stride;
				float *uv = matfxUV + vStart*2;
				uint8 *d = matfxCol + vStart*4;
				for(uint32 vi = vStart; vi < vEnd; vi++, uv += 2, d += 4, cSrc += cStep){
					V3d on = normals[vi];
					float vx = on.x*mrx + on.y*mux + on.z*maxx;
					float vy = on.x*mry + on.y*muy + on.z*may;
					uv[0] = 0.5f + sx*vx;
					uv[1] = 0.5f + 0.5f*vy;
					d[0] = miniMulDiv255(cSrc[0], (uint32)kr);
					d[1] = miniMulDiv255(cSrc[1], (uint32)kg);
					d[2] = miniMulDiv255(cSrc[2], (uint32)kb);
					d[3] = cSrc[3];
				}
			}else{
				uint8 cr = (uint8)kr, cg = (uint8)kg, cb = (uint8)kb;
				float *uv = matfxUV + vStart*2;
				uint8 *d = matfxCol + vStart*4;
				for(uint32 vi = vStart; vi < vEnd; vi++, uv += 2, d += 4){
					V3d on = normals[vi];
					float vx = on.x*mrx + on.y*mux + on.z*maxx;
					float vy = on.x*mry + on.y*muy + on.z*may;
					uv[0] = 0.5f + sx*vx;
					uv[1] = 0.5f + 0.5f*vy;
					d[0] = cr; d[1] = cg; d[2] = cb; d[3] = 255;
				}
			}
			if(lockWin && header->primType == GL_TRIANGLES)
				drawMeshLocked(header, inst, idx);
			else
				drawIndexedChunks(header->primType, idx, numIndex);
		}else{
			if(!hasCol && !gpuLs)
				glColor4f(fr, fg, fb, 1.0f);
			bool isStrip = header->primType == GL_TRIANGLE_STRIP;
			for(int32 first = 0; first < numIndex; ){
				int32 cnt = miniImmediateChunkLen(numIndex, first, isStrip);
				if(cnt == 0)
					break;
				glBegin(header->primType);
				for(int32 j = 0; j < cnt; j++){
					uint16 vi = idx[first + j];
					const float *p = (const float*)(vb + vi*stride + posOff);
					V3d on = normals[vi];
					float vx = on.x*m.right.x + on.y*m.up.x + on.z*m.at.x;
					float vy = on.x*m.right.y + on.y*m.up.y + on.z*m.at.y;
					float u = flipU ? (0.5f - 0.5f*vx) : (0.5f + 0.5f*vx);
					float v = 0.5f + 0.5f*vy;
					if(gpuLs)
						glNormal3f(on.x, on.y, on.z);
					else if(hasCol){
						const uint8 *c = vb + vi*stride + colOff;
						glColor4ub((uint8)(c[0]*fr), (uint8)(c[1]*fg), (uint8)(c[2]*fb), c[3]);
					}
					glTexCoord2f(u, v);
					glVertex3f(p[0], p[1], p[2]);
				}
				glEnd();
				if(prof){
					miniRenderStats.cur.chunks++;
					miniRenderStats.cur.verts += (unsigned int)cnt;
				}
				if(first + cnt >= numIndex)
					break;
				first = miniImmediateChunkNext(first, cnt, isStrip);
			}
		}
		if(prof)
			miniRenderStats.cur.drawCalls++;
	}

	if(gpuLs){
		if(useArrays)
			glDisableClientState(GL_NORMAL_ARRAY);
		glDisable(GL_LIGHTING);
	}

	// Restore the blend state the engine expects (opaque default). Depth state
	// was never touched.
	setRenderState(SRCBLEND, (void*)BLENDSRCALPHA);
	setRenderState(DESTBLEND, (void*)BLENDINVSRCALPHA);
	setBlendEnabled(0);
}

void
matfxRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	// The CPU env pass reads the CPU-lit colour from the interleaved slot
	// (vb + colOff), which only the CPU base pass fills. A GPU-lit env pass
	// reads nothing back, so then the base pass may be GPU-lit too.
	MiniLightState ls;
	bool gpu = matfxGpuLights(atomic, &ls);
	defaultRenderCBImpl(atomic, header, gpu);
	matfxEnvPass(atomic, header, gpu ? &ls : nil);
}

ObjPipeline*
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = matfxRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

}
}
