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

void
freeInstanceData(Geometry *geometry)
{
	if(geometry->instData == nil ||
	   geometry->instData->platform != PLATFORM_MINI)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geometry->instData;
	geometry->instData = nil;
	miniDeferFree(header->indexBuffer);
	miniDeferFree(header->vertexBuffer);
	miniDeferFree(header->leBuffer);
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
// index count; when the draw-sort pass converts triangle strips to triangle
// lists so ranges can be concatenated, each strip of L vertices becomes
// 3*(L-2) list indices. With drawsort off, no headroom is needed.
//
// Only expand when the list form is actually consumed: the draw-sort merge
// (GL_TRIANGLES only, and only when there is more than one range to consider)
// or the locked-window submission (GL_TRIANGLES only, and only with client
// arrays). Otherwise the expansion triples the index count for nothing.
static bool
meshRangesConvert(MeshHeader *meshh)
{
	if(meshh->flags != MeshHeader::TRISTRIP)
		return 0;
	if(rwminiGetOptions()->drawSort && meshh->numMeshes >= 2)
		return 1;
	if(rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays &&
	   rwminiGetOptions()->vertexArrays)
		return 1;
	return 0;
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
// buffer from the geometry's mesh header, in the original mesh order. Also used
// to restore the unmerged ranges before a reinstance pass, since the draw-sort
// merge below collapses entries in place. `header->numMeshes` is reset to the
// original count.
//
// On PiStorm3D with RwMiniOptions::drawSort (and more than one range) or with
// RwMiniOptions::lockWin + client arrays, triangle-strip meshes are expanded
// to triangle lists (winding preserved) so the merge pass can concatenate
// ranges into one glDrawElements, or the locked-window path can submit them; a
// strip of L vertices becomes 3*(L-2) list indices.
static void
buildMeshRanges(Geometry *geo, InstanceDataHeader *header, bool resetAlpha)
{
	MeshHeader *meshh = geo->meshHeader;
	InstanceData *inst = header->inst;
	Mesh *mesh = meshh->getMeshes();
	uint32 n = meshh->numMeshes;
	uint32 offset = 0;
	uint32 maxBound = 0;
	bool convert = meshRangesConvert(meshh);
	header->primType = convert ? GL_TRIANGLES :
		(meshh->flags == MeshHeader::TRISTRIP ? GL_TRIANGLE_STRIP : GL_TRIANGLES);
	header->numMeshes = n;
	for(uint32 i = 0; i < n; i++){
		findMinVertAndNumVertices(mesh->indices, mesh->numIndices,
		                          &inst->minVert, &inst->numVertices);
		assert(inst->minVert != 0xFFFFFFFF);
		inst->material = mesh->material;
		// On reinstance the vertex data is unchanged, so keep the previous
		// per-mesh alpha flag: defaultInstanceCB only repopulates it when
		// LOCKPRELIGHT is set, and clearing it would drop GL_BLEND for
		// alpha-graded prelit meshes on an unrelated lock.
		if(resetAlpha)
			inst->vertexAlpha = 0;
		inst->merged = 0;
		inst->offset = offset;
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

	header->serialNumber = meshh->serialNum;
	header->numMeshes = meshh->numMeshes;
	header->primType = meshh->flags == MeshHeader::TRISTRIP ? GL_TRIANGLE_STRIP : GL_TRIANGLES;
	header->totalNumVertex = geo->numVertices;
	header->inst = rwNewT(InstanceData, header->numMeshes, MEMDUR_EVENT | ID_GEOMETRY);

	// Capacity may exceed the raw index count when strips are expanded to lists
	// for the draw-sort merge; buildMeshRanges sets the used count.
	header->indexBuffer = rwNewT(uint16, rangeIndexCapacity(geo, meshRangesConvert(meshh)),
	                             MEMDUR_EVENT | ID_GEOMETRY);
	buildMeshRanges(geo, header, true);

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
static bool
gatherMiniLights(Atomic *atomic, MiniLightState *ls)
{
	memset(ls, 0, sizeof(*ls));
	World *w = (World*)engine->currentWorld;
	if(w == nil)
		return false;

	WorldLights lightData;
	Light *directionals[MINI_MAX_DIR_LIGHTS];
	lightData.directionals = directionals;
	lightData.numDirectionals = MINI_MAX_DIR_LIGHTS;
	// Point/spot lights are intentionally unsupported (GTA routes its dynamic
	// point lights through the ambient/directional colours); capacity 0 makes
	// enumerateLights skip its local-light scan entirely.
	lightData.locals = nil;
	lightData.numLocals = 0;

	w->enumerateLights(atomic, &lightData);

	ls->ambR = lightData.ambient.red;
	ls->ambG = lightData.ambient.green;
	ls->ambB = lightData.ambient.blue;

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
		ls->dir[nd].dx = ltm->right.x*d.x + ltm->right.y*d.y + ltm->right.z*d.z;
		ls->dir[nd].dy = ltm->up.x*d.x    + ltm->up.y*d.y    + ltm->up.z*d.z;
		ls->dir[nd].dz = ltm->at.x*d.x    + ltm->at.y*d.y    + ltm->at.z*d.z;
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
	// GTA world materials are white with surfAmbient=surfDiffuse=1 (verified
	// across building/prop DFFs), so the surface factors are constants here.
	for(uint32 i = 0; i < n; i++){
		float base[3] = { 0.0f, 0.0f, 0.0f };
		if(prelit){
			base[0] = geo->colors[i].red   * (1.0f/255.0f);
			base[1] = geo->colors[i].green * (1.0f/255.0f);
			base[2] = geo->colors[i].blue  * (1.0f/255.0f);
		}
		float nf[3] = { 0.0f, 0.0f, 0.0f };
		if(hasNormals){
			nf[0] = normals[i].x;
			nf[1] = normals[i].y;
			nf[2] = normals[i].z;
		}
		float out[3];
		miniLightVertex(nf, ls, 1.0f, 1.0f, base, out);
		dst[i].red   = (uint8)(out[0]*255.0f + 0.5f);
		dst[i].green = (uint8)(out[1]*255.0f + 0.5f);
		dst[i].blue  = (uint8)(out[2]*255.0f + 0.5f);
		// GL3 keeps in_color.a through the ambient/dynamic adds and multiplies
		// by u_matColor.a; carry the prelit alpha here, material alpha is
		// folded in by storeLitColors.
		dst[i].alpha = prelit ? geo->colors[i].alpha : 255;
	}
}

// Write lit*mat for one vertex into the interleaved colour slot. Non-prelit:
// GL3 multiplies by u_matColor.a, so carry the material alpha (MODULATE vehicle
// windows). Prelit: keep the baked prelit alpha and ignore material alpha —
// some MODULATE prelit materials carry alpha 0 and multiplying made them
// disappear on real HW.
static inline void
storeLitVertex(uint8 *vb, uint32 colOff, uint32 stride, const RGBA *c, uint32 vi,
               uint32 mr, uint32 mg, uint32 mb, uint32 ma, bool prelit)
{
	uint8 *d = vb + vi*stride + colOff;
	d[0] = (uint8)(c->red  *mr / 255);
	d[1] = (uint8)(c->green*mg / 255);
	d[2] = (uint8)(c->blue *mb / 255);
	d[3] = prelit ? c->alpha : (uint8)ma;
}

// Write lit*mat for one mesh's referenced vertices so the existing
// array/immediate colour paths pick it up unchanged. An unmerged range tints
// its [minVert,minVert+numVertices) span (the original path); a merged group
// iterates its index range instead, because the merged span can cover vertices
// owned by other materials and tinting those would corrupt their colour.
static void
storeLitColors(uint8 *vb, uint32 colOff, uint32 stride, const RGBA *lit,
               InstanceData *inst, const uint16 *idx, uint32 matPacked, bool prelit)
{
	uint32 mr = (matPacked >> 24) & 0xFF;
	uint32 mg = (matPacked >> 16) & 0xFF;
	uint32 mb = (matPacked >> 8) & 0xFF;
	uint32 ma = matPacked & 0xFF;
	if(inst->merged){
		int32 n = (int32)inst->numIndex;
		for(int32 i = 0; i < n; i++){
			uint32 vi = idx[i];
			storeLitVertex(vb, colOff, stride, &lit[vi], vi, mr, mg, mb, ma, prelit);
		}
	}else{
		int32 n = inst->numVertices;
		for(int32 i = 0; i < n; i++){
			uint32 vi = (uint32)inst->minVert + (uint32)i;
			storeLitVertex(vb, colOff, stride, &lit[vi], vi, mr, mg, mb, ma, prelit);
		}
	}
}

// ---------------------------------------------------------------------------
// Draw-sort: coalesce a geometry's material ranges so one glDrawElements covers
// all ranges that share the same render key (texture + material + blend).
// The per-call cost of glDrawElements is flat (~60 us on PiStorm3D), so this is
// the lever that reduces `draw`. Assets are untouched: this only reorders the
// in-memory instance index buffer once per geometry at load.
//
// buildMeshRanges has already expanded triangle strips to triangle lists when
// drawsort is on (concatenating two strips directly would join them into one
// strip and corrupt geometry), so only GL_TRIANGLES reaches here. Opaque ranges
// are stable-sorted by key; translucent ranges keep their original order (alpha
// layering) and only coalesce when already adjacent. Indices are absolute into
// the shared vertex buffer, so concatenating index ranges is valid; maxIndexBound
// is unchanged.
//
// The key includes the Material pointer, not just its current packed colour:
// drawSortAppendGroup keeps the first range's InstanceData (and hence material)
// for the whole group, and the engine mutates shared materials at runtime
// (respray, fades). Two material objects that happen to look identical now can
// diverge later, so they must never share a merged group; that was the
// wrong-material bug. Same-material ranges still merge.
// ---------------------------------------------------------------------------

static unsigned long drawSortGeos, drawSortBefore, drawSortAfter;

struct DrawSortKey {
	Texture *tex;
	Material *mtl;	// material identity (never merge across objects)
	uint32 mat;	// material packed colour (white unless MODULATE)
	int blend;
};

static int
drawSortKeyEqual(const DrawSortKey &a, const DrawSortKey &b)
{
	return a.tex == b.tex && a.mtl == b.mtl && a.mat == b.mat && a.blend == b.blend;
}

static int
drawSortKeyGreater(const DrawSortKey &a, const DrawSortKey &b)
{
	if(a.tex != b.tex) return (uintptr)a.tex > (uintptr)b.tex;
	if(a.mtl != b.mtl) return (uintptr)a.mtl > (uintptr)b.mtl;
	if(a.mat != b.mat) return a.mat > b.mat;
	return a.blend > b.blend;
}

// Append the group oop[g..h) as one InstanceData at output offset *outBytes.
static void
drawSortAppendGroup(InstanceData *nin, uint32 *m, uint16 *nib, uint32 *outBytes,
                    InstanceData *inst, uint16 *ib, const uint32 *order, uint32 g, uint32 h)
{
	InstanceData e = inst[order[g]];
	e.offset = *outBytes;
	e.numIndex = 0;
	// A merged entry inherits the first range's vertexAlpha unless ORed here.
	// Opaque groups cannot mix (blend is part of the draw-sort key), but adjacent
	// translucent ranges can, and a hidden alpha range in a merged entry would
	// silently lose GL_BLEND.
	e.vertexAlpha = 0;
	if(inst[order[g]].vertexAlpha)
		e.vertexAlpha = 1;
	uint32 minV = e.minVert, maxV = e.minVert + e.numVertices;
	for(uint32 t = g; t < h; t++){
		InstanceData *s = &inst[order[t]];
		if(s->vertexAlpha)
			e.vertexAlpha = 1;
		memcpy((uint8*)nib + *outBytes, (uint8*)ib + s->offset, s->numIndex*2);
		*outBytes += s->numIndex*2;
		e.numIndex += s->numIndex;
		uint32 lo = s->minVert, hi = s->minVert + s->numVertices;
		if(lo < minV) minV = lo;
		if(hi > maxV) maxV = hi;
	}
	e.minVert = minV;
	e.numVertices = maxV - minV;
	e.merged = (h - g) > 1 ? 1 : 0;
	nin[(*m)++] = e;
}

// Grow-only scratch reused for the merged output index buffer and the merge's
// per-call key/order/merged-inst arrays, so a geometry's merge (and every
// reinstance re-merge) does not allocate+free its work buffers each time.
static uint16 *drawSortScratch;
static uint32 drawSortScratchCap;
static uint8 *drawSortWork;
static uint32 drawSortWorkCap;

static void
mergeRanges(Geometry *geo, InstanceDataHeader *header)
{
	uint32 n = header->numMeshes;
	if(n < 2 || header->primType != GL_TRIANGLES)
		return;

	InstanceData *inst = header->inst;
	uint16 *ib = header->indexBuffer;
	uint32 totalIndex = header->totalNumIndex ? header->totalNumIndex : 1;

	// One combined grow-only buffer for the key/order/merged-inst arrays.
	uint32 workSize = n*(sizeof(DrawSortKey) + 2*sizeof(uint32) + sizeof(InstanceData));
	if(drawSortWorkCap < workSize){
		uint8 *p = (uint8*)rwMalloc(workSize, MEMDUR_GLOBAL);
		if(p == nil)
			return;	// out of memory: keep the unsorted header
		if(drawSortWork)
			rwFree(drawSortWork);
		drawSortWork = p;
		drawSortWorkCap = workSize;
	}
	uint8 *work = drawSortWork;
	DrawSortKey *key = (DrawSortKey*)work;
	uint32 *oop = (uint32*)(key + n);
	uint32 *trn = oop + n;
	InstanceData *nin = (InstanceData*)(trn + n);

	if(drawSortScratchCap < totalIndex){
		uint16 *p = (uint16*)rwMalloc(totalIndex*2, MEMDUR_GLOBAL);
		if(p == nil)
			return;	// out of memory: keep the unsorted header
		if(drawSortScratch)
			rwFree(drawSortScratch);
		drawSortScratch = p;
		drawSortScratchCap = totalIndex;
	}
	uint16 *nib = drawSortScratch;

	uint32 noop = 0, ntrn = 0;
	for(uint32 i = 0; i < n; i++){
		Material *m = inst[i].material;
		key[i].tex = m->texture;
		key[i].mtl = m;
		// Include material colour unconditionally: storeLitColors applies it to
		// both prelit and non-prelit geometry, so a group must not span ranges
		// with different colours. It is white unless the geometry is MODULATE.
		key[i].mat = materialPackedRGBA(geo->flags, m->color);
		key[i].blend = meshNeedsBlend(&inst[i], m) ? 1 : 0;
		if(key[i].blend == 0)
			oop[noop++] = i;
		else
			trn[ntrn++] = i;
	}

	// Stable insertion sort of the opaque ranges by key (n is small, load-time).
	for(uint32 i = 1; i < noop; i++){
		uint32 v = oop[i];
		uint32 j = i;
		while(j > 0 && drawSortKeyGreater(key[oop[j - 1]], key[v])){
			oop[j] = oop[j - 1];
			j--;
		}
		oop[j] = v;
	}

	uint32 m = 0;
	uint32 outBytes = 0;
	uint32 g = 0;
	while(g < noop){
		uint32 h = g + 1;
		while(h < noop && drawSortKeyEqual(key[oop[g]], key[oop[h]]))
			h++;
		drawSortAppendGroup(nin, &m, nib, &outBytes, inst, ib, oop, g, h);
		g = h;
	}
	// Translucent: original order preserved, merge only adjacent equal keys.
	// The opaque/translucent partition itself is fixed at instancing time, so a
	// material that turns translucent later (runtime fades) still blends
	// correctly (the renderCB re-evaluates meshNeedsBlend per draw) but keeps
	// its opaque-batch position. With Material* in the key such a group can only
	// hold that one material, so the exposure is a whole atomic, not mixed
	// material ranges.
	for(g = 0; g < ntrn; ){
		uint32 h = g + 1;
		while(h < ntrn && drawSortKeyEqual(key[trn[g]], key[trn[h]]))
			h++;
		drawSortAppendGroup(nin, &m, nib, &outBytes, inst, ib, trn, g, h);
		g = h;
	}

	memcpy(ib, nib, outBytes);
	memcpy(inst, nin, m*sizeof(InstanceData));
	header->numMeshes = m;

	drawSortGeos++;
	drawSortBefore += n;
	drawSortAfter += m;
}

// Aggregate dump for the draw-sort pass, called from CStreaming::Shutdown.
// Always defined (the caller is engine code); a no-op unless at least one
// geometry was merged.
extern "C" void
miniDrawSortDump(void)
{
	if(drawSortGeos == 0)
		return;
	miniLog("mini: drawsort: geometries=%lu ranges %lu -> %lu",
	        drawSortGeos, drawSortBefore, drawSortAfter);
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;
	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool isLit = geoNeedsLitColor(geo->flags);
	bool needsColor = isPrelit || isLit;

	// The draw-sort merge collapses inst[] in place, so a reinstance pass must
	// first restore the original per-mesh ranges from the mesh header.
	if(reinstance)
		buildMeshRanges(geo, header, false);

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

	// Coalesce equal-key material ranges into one draw each (see mergeRanges).
	if(rwminiGetOptions()->drawSort)
		mergeRanges(geo, header);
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

static void
defaultRenderCBImpl(Atomic *atomic, InstanceDataHeader *header)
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
	glMatrixMode(GL_MODELVIEW);
	glPushMatrix();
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
	MiniLightState ls;
	bool storeColors = false;
	uint32 litH = 0;

	if(isLit){
		if(!gatherMiniLights(atomic, &ls)){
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
	if(isLit){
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
		int useLe = header->leBuffer != nil;
		uint8 *posSrc = useLe ? header->leBuffer : vb + posOff;
		uint8 *texSrc = useLe ? header->leBuffer + MINI_LE_TEXOFF : vb + texOff;
		GLsizei posStride = useLe ? (GLsizei)MINI_LE_STRIDE : (GLsizei)stride;
		miniSetDirectArrays(useLe);
		glEnableClientState(GL_VERTEX_ARRAY);
		glVertexPointer(3, GL_FLOAT, posStride, posSrc);
		if(needsColor && hasCol){
			glEnableClientState(GL_COLOR_ARRAY);
			glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, vb + colOff);
		}else{
			glDisableClientState(GL_COLOR_ARRAY);
		}
		if(hasTex){
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			glTexCoordPointer(2, GL_FLOAT, posStride, texSrc);
		}else{
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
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
		int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays && !useLe;
		int doLock = !lockWin && rwminiGetOptions()->lockArrays && !useLe;
		if(doLock)
			glLockArrays(0, (GLsizei)header->totalNumVertex);

		// Skip redundant texture/material/blend state. Scoped to this renderCB
		// call (state may change between atomics).
		InstanceData *ainst = header->inst;
		int32 an = header->numMeshes;
		Texture *lastTex = (Texture*)1;	// sentinel != any texture, incl. nil
		uint32 lastMat = 0;
		bool haveMat = false;
		int32 lastBlend = -1;
		while(an--){
			Material *m = ainst->material;
			uint32 mc = materialPackedRGBA(flags, m->color);
			if(!haveMat || mc != lastMat){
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
				storeLitColors(vb, colOff, stride, atomic->litColors, ainst, idx, mc, isPrelit);
			if(lockWin && header->primType == GL_TRIANGLES)
				drawLockedWindows(idx, (int32)ainst->numIndex);
			else
				drawIndexedChunks(header->primType, idx, (int32)ainst->numIndex);
			if(prof)
				miniRenderStats.cur.drawCalls++;
			ainst++;
		}

		if(doLock)
			glUnlockArrays();

		// Leave no client-array state set for the later 2D pass.
		glDisableClientState(GL_VERTEX_ARRAY);
		glDisableClientState(GL_COLOR_ARRAY);
		glDisableClientState(GL_TEXTURE_COORD_ARRAY);

		if(prof)
			miniRenderStats.cur.drawUs += rwminiHostMicros() - t0;
		glPopMatrix();
		return;
	}

	// Immediate-mode fallback (RwMiniOptions::vertexArrays=0 or oversized
	// geometry). MiniGL's immediate vertex buffer is fixed at 256 entries, so
	// chunk to 192 to stay clear of it and leave room for clipping.
	miniSetDirectArrays(0);
	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;
	while(n--){
		Material *m = inst->material;
		setMaterial(flags, m->color, m->surfaceProps);
		setTexture(0, m->texture);
		setBlendEnabled(meshNeedsBlend(inst, m) ? 1 : 0);

		const uint16 *idx = (uint16*)header->indexBuffer + inst->offset/2;
		if(isLit && storeColors)
			storeLitColors(vb, colOff, stride, atomic->litColors, inst, idx, materialPackedRGBA(flags, m->color), isPrelit);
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
	glPopMatrix();
}

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	defaultRenderCBImpl(atomic, header);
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

static void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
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
	glMatrixMode(GL_MODELVIEW);
	glPushMatrix();
	setWorldMatrix(atomic->getFrame()->getLTM());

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
			glEnableClientState(GL_VERTEX_ARRAY);
			if(doSkin)
				glVertexPointer(3, GL_FLOAT, 12, skinPos);
			else
				glVertexPointer(3, GL_FLOAT, (GLsizei)stride, vb + posOff);
			if(needsColor && hasCol){
				glEnableClientState(GL_COLOR_ARRAY);
				glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, vb + colOff);
			}else{
				glDisableClientState(GL_COLOR_ARRAY);
			}
			if(hasTex){
				glEnableClientState(GL_TEXTURE_COORD_ARRAY);
				glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, vb + texOff);
			}else{
				glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			}

			// Preprocess the skinned positions (and strided colour/tex arrays)
			// once for the whole mesh loop (see defaultRenderCB).
			// RwMiniOptions::lockWin reuses the world path's locked-window
			// submission (drawLockedWindows) so the library's gather-once path
			// engages for skinned geometry too; it locks internally, so the
			// whole-geometry lock is skipped then and both are gated on the same
			// lockArrays master switch.
			int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays;
			if(!lockWin && rwminiGetOptions()->lockArrays)
				glLockArrays(0, (GLsizei)(doSkin ? bound : header->totalNumVertex));

			// Skip redundant texture/material/blend state (per renderCB).
			InstanceData *ainst = header->inst;
			int32 an = header->numMeshes;
			Texture *lastTex = (Texture*)1;
			uint32 lastMat = 0;
			bool haveMat = false;
			int32 lastBlend = -1;
			while(an--){
				Material *m = ainst->material;
				uint32 mc = materialPackedRGBA(flags, m->color);
				if(!haveMat || mc != lastMat){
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

			// Leave no client-array state set for the later 2D pass.
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);

			if(prof)
				miniRenderStats.cur.skinUs += rwminiHostMicros() - t0;
			glPopMatrix();
			return;
		}
	}

	// Immediate fallback (where the array path did not fit): the CPU 4-weight
	// blend is interleaved with the immediate submission.
	miniSetDirectArrays(0);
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
	glPopMatrix();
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

// NOTE: the modulated colour is read from the interleaved slot (vb + colOff),
// which defaultRenderCBImpl fills on its CPU lighting path.
static void
matfxEnvPass(Atomic *atomic, InstanceDataHeader *header)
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
	glMatrixMode(GL_MODELVIEW);
	glPushMatrix();
	setWorldMatrix(atomic->getFrame()->getLTM());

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
	int lockWin = rwminiGetOptions()->lockWin && rwminiGetOptions()->lockArrays;
	// The env pass supplies its own UV scratch and reads positions from the
	// native interleaved buffer, so it is never a direct-fetch draw.
	miniSetDirectArrays(0);
	if(useArrays){
		glEnableClientState(GL_VERTEX_ARRAY);
		glVertexPointer(3, GL_FLOAT, (GLsizei)stride, vb + posOff);
		glEnableClientState(GL_COLOR_ARRAY);
		glColorPointer(4, GL_UNSIGNED_BYTE, 0, matfxCol);
		glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		glTexCoordPointer(2, GL_FLOAT, 0, matfxUV);
	}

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
		// A nil frame uses the camera. Vehicles use a fixed identity frame;
		// water uses the camera frame (and is skipped above via fbAlpha).
		Frame *ef = env->frame;
		if(ef == nil)
			ef = engine->currentCamera->getFrame();
		Matrix invE;
		Matrix::invert(&invE, ef->getLTM());
		Matrix m;
		Matrix::mult(&m, &invE, atomic->getFrame()->getLTM());

		setTexture(0, env->tex);

		// pass2 colour: litColor(normalised) * matColor(normalised) * coefficient
		float k = env->coefficient;
		float fr = (mat->color.red  * (1.0f/255.0f)) * k;
		float fg = (mat->color.green* (1.0f/255.0f)) * k;
		float fb = (mat->color.blue * (1.0f/255.0f)) * k;

		const uint16 *idx = (uint16*)header->indexBuffer + inst->offset/2;
		int32 numIndex = (int32)inst->numIndex;

		if(useArrays){
			// Fill the per-vertex env UV + modulated colour, then one indexed draw.
			for(int32 j = 0; j < numIndex; j++){
				uint16 vi = idx[j];
				V3d on = normals[vi];
				float vx = on.x*m.right.x + on.y*m.up.x + on.z*m.at.x;
				float vy = on.x*m.right.y + on.y*m.up.y + on.z*m.at.y;
				matfxUV[vi*2+0] = flipU ? (0.5f - 0.5f*vx) : (0.5f + 0.5f*vx);
				matfxUV[vi*2+1] = 0.5f + 0.5f*vy;
				uint8 *d = matfxCol + vi*4;
				if(hasCol){
					const uint8 *c = vb + vi*stride + colOff;
					d[0] = (uint8)(c[0]*fr);
					d[1] = (uint8)(c[1]*fg);
					d[2] = (uint8)(c[2]*fb);
					d[3] = c[3];
				}else{
					d[0] = (uint8)(mat->color.red  * k);
					d[1] = (uint8)(mat->color.green* k);
					d[2] = (uint8)(mat->color.blue * k);
					d[3] = 255;
				}
			}
			if(lockWin && header->primType == GL_TRIANGLES)
				drawLockedWindows(idx, numIndex);
			else
				drawIndexedChunks(header->primType, idx, numIndex);
		}else{
			if(!hasCol)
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
					if(hasCol){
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

	if(useArrays){
		glDisableClientState(GL_VERTEX_ARRAY);
		glDisableClientState(GL_COLOR_ARRAY);
		glDisableClientState(GL_TEXTURE_COORD_ARRAY);
	}

	glPopMatrix();

	// Restore the blend state the engine expects (opaque default). Depth state
	// was never touched.
	setRenderState(SRCBLEND, (void*)BLENDSRCALPHA);
	setRenderState(DESTBLEND, (void*)BLENDINVSRCALPHA);
	setBlendEnabled(0);
}

void
matfxRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	// The env pass below reads the CPU-lit colour from the interleaved slot
	// (vb + colOff), so draw the base pass normally to fill it.
	defaultRenderCBImpl(atomic, header);
	matfxEnvPass(atomic, header);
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
