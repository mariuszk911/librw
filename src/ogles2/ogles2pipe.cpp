#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <proto/ogles2.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwanim.h"
#include "../rwplugins.h"
#include "rwogles2.h"
#include "ogles2shader.h"

namespace rw {
namespace ogles2 {

// ---------------------------------------------------------------------------
// Fast 68k matrix helpers
// ---------------------------------------------------------------------------

// Fast affine view * world (world has [0,0,0,1] in 4th row).
static void
computeMV_Affine(float32 mv[16], const float32 view[16], const Matrix *w)
{
	const float32 v0 = view[0],  v1 = view[1],  v2 = view[2],  v3 = view[3];
	const float32 v4 = view[4],  v5 = view[5],  v6 = view[6],  v7 = view[7];
	const float32 v8 = view[8],  v9 = view[9],  v10 = view[10], v11 = view[11];

	mv[0]  = v0*w->right.x + v4*w->right.y + v8*w->right.z;
	mv[1]  = v1*w->right.x + v5*w->right.y + v9*w->right.z;
	mv[2]  = v2*w->right.x + v6*w->right.y + v10*w->right.z;
	mv[3]  = v3*w->right.x + v7*w->right.y + v11*w->right.z;

	mv[4]  = v0*w->up.x + v4*w->up.y + v8*w->up.z;
	mv[5]  = v1*w->up.x + v5*w->up.y + v9*w->up.z;
	mv[6]  = v2*w->up.x + v6*w->up.y + v10*w->up.z;
	mv[7]  = v3*w->up.x + v7*w->up.y + v11*w->up.z;

	mv[8]  = v0*w->at.x + v4*w->at.y + v8*w->at.z;
	mv[9]  = v1*w->at.x + v5*w->at.y + v9*w->at.z;
	mv[10] = v2*w->at.x + v6*w->at.y + v10*w->at.z;
	mv[11] = v3*w->at.x + v7*w->at.y + v11*w->at.z;

	mv[12] = v0*w->pos.x + v4*w->pos.y + v8*w->pos.z  + view[12];
	mv[13] = v1*w->pos.x + v5*w->pos.y + v9*w->pos.z  + view[13];
	mv[14] = v2*w->pos.x + v6*w->pos.y + v10*w->pos.z + view[14];
	mv[15] = v3*w->pos.x + v7*w->pos.y + v11*w->pos.z + view[15];
}

static void
computeMVP(float32 mvp[16], const Matrix *world)
{
	if(world->flags & Matrix::IDENTITY){
		memcpy(mvp, camVP, sizeof(float32) * 16);
		return;
	}
	float32 mv[16];
	computeMV_Affine(mv, camView, world);
	for(int col = 0; col < 4; col++){
		const float32 b0 = mv[col*4 + 0];
		const float32 b1 = mv[col*4 + 1];
		const float32 b2 = mv[col*4 + 2];
		const float32 b3 = mv[col*4 + 3];
		mvp[col*4 + 0] = camProj[0]*b0 + camProj[4]*b1 + camProj[8]*b2  + camProj[12]*b3;
		mvp[col*4 + 1] = camProj[1]*b0 + camProj[5]*b1 + camProj[9]*b2  + camProj[13]*b3;
		mvp[col*4 + 2] = camProj[2]*b0 + camProj[6]*b1 + camProj[10]*b2 + camProj[14]*b3;
		mvp[col*4 + 3] = camProj[3]*b0 + camProj[7]*b1 + camProj[11]*b2 + camProj[15]*b3;
	}
}

// ---------------------------------------------------------------------------
// Lighting gather (ambient + up to 2 directional lights in model space)
// ---------------------------------------------------------------------------

struct LightInfo
{
	float amb[3];
	float dirDir[2][3];
	float dirCol[2][3];
	int   numDir;
};

static uint32 g_ambFrameSerial = 0;
static World *g_ambWorld = nil;
static float g_ambCached[3] = { 0.0f, 0.0f, 0.0f };

static void
gatherLights(Atomic *atomic, bool needDirs, LightInfo *out)
{
	out->amb[0] = out->amb[1] = out->amb[2] = 0.0f;
	out->numDir = 0;
	for(int i = 0; i < 2; i++){
		out->dirDir[i][0] = out->dirDir[i][1] = out->dirDir[i][2] = 0.0f;
		out->dirCol[i][0] = out->dirCol[i][1] = out->dirCol[i][2] = 0.0f;
	}

	World *w = (World*)engine->currentWorld;
	if(w == nil)
		return;

	if(!needDirs && g_ambFrameSerial == frameSerial && g_ambWorld == w){
		out->amb[0] = g_ambCached[0];
		out->amb[1] = g_ambCached[1];
		out->amb[2] = g_ambCached[2];
		return;
	}

	WorldLights lightData;
	Light *directionals[8];
	lightData.directionals = needDirs ? directionals : nil;
	lightData.numDirectionals = needDirs ? 8 : 0;
	lightData.locals = nil;
	lightData.numLocals = 0;
	w->enumerateLights(atomic, &lightData);

	out->amb[0] = lightData.ambient.red;
	out->amb[1] = lightData.ambient.green;
	out->amb[2] = lightData.ambient.blue;

	if(!needDirs){
		g_ambFrameSerial = frameSerial;
		g_ambWorld = w;
		g_ambCached[0] = out->amb[0];
		g_ambCached[1] = out->amb[1];
		g_ambCached[2] = out->amb[2];
		return;
	}

	if(lightData.numDirectionals <= 0)
		return;

	int n = lightData.numDirectionals;
	if(n > 2) n = 2;
	Matrix *ltm = atomic->getFrame()->getLTM();
	for(int i = 0; i < n; i++){
		Light *l = lightData.directionals[i];
		V3d d = l->getFrame()->getLTM()->at;
		// Negate so shader computes max(dot(N, u_dirDir), 0.0) directly.
		out->dirDir[i][0] = -(ltm->right.x*d.x + ltm->right.y*d.y + ltm->right.z*d.z);
		out->dirDir[i][1] = -(ltm->up.x*d.x    + ltm->up.y*d.y    + ltm->up.z*d.z);
		out->dirDir[i][2] = -(ltm->at.x*d.x    + ltm->at.y*d.y    + ltm->at.z*d.z);
		out->dirCol[i][0] = l->color.red;
		out->dirCol[i][1] = l->color.green;
		out->dirCol[i][2] = l->color.blue;
	}
	out->numDir = n;
}

// ---------------------------------------------------------------------------
// Geometry instancing (GL_STATIC_DRAW VBO + native-strip IBO)
// ---------------------------------------------------------------------------

// Instancing diagnostics (see rwogles2GetGeoStats).
static RwOgles2GeoStats gGeoStats;

extern "C" void
rwogles2GetGeoStats(RwOgles2GeoStats *out)
{
	if(out)
		*out = gGeoStats;
}

static void
buildGeometryBuffers(Geometry *geo, InstanceDataHeader *header, bool includeSkin)
{
	uint32 nVerts = (uint32)geo->numVertices;
	bool hasNormals = (geo->morphTargets && geo->morphTargets[0].normals != nil);
	bool hasPrelit = ((geo->flags & Geometry::PRELIT) != 0 && geo->colors != nil);
	bool hasTex0 = (geo->numTexCoordSets > 0 && geo->texCoords[0] != nil);

	Skin *skin = includeSkin ? Skin::get(geo) : nil;
	if(skin && (skin->weights == nil || skin->indices == nil))
		skin = nil;

	// Layout:
	//   pos:    3 * float (12) @ 0
	//   color:  4 * ubyte (4)  @ 12
	//   tex0:   2 * float (8)  @ 16
	//   normal: 3 * float (12) @ 24 (if hasNormals || skin)
	//   weights:4 * float (16) @ 36 (if skin)
	//   indices:4 * ubyte (4)  @ 52 (if skin)
	uint32 stride = 24;
	if(hasNormals || skin) stride += 12;
	if(skin) stride += 20;

	int numAttribs = 3 + ((hasNormals || skin) ? 1 : 0) + (skin ? 2 : 0);
	AttribDesc *att = rwNewT(AttribDesc, numAttribs, MEMDUR_EVENT | ID_GEOMETRY);
	int ai = 0;
	uint32 mask = (1u << ATTRIB_POS) | (1u << ATTRIB_COLOR) | (1u << ATTRIB_TEXCOORDS0);

	att[ai++] = { ATTRIB_POS, GL_FLOAT, GL_FALSE, 3, stride, 0 };
	att[ai++] = { ATTRIB_COLOR, GL_UNSIGNED_BYTE, GL_TRUE, 4, stride, 12 };
	att[ai++] = { ATTRIB_TEXCOORDS0, GL_FLOAT, GL_FALSE, 2, stride, 16 };
	if(hasNormals || skin){
		att[ai++] = { ATTRIB_NORMAL, GL_FLOAT, GL_FALSE, 3, stride, 24 };
		mask |= (1u << ATTRIB_NORMAL);
	}
	if(skin){
		att[ai++] = { ATTRIB_WEIGHTS, GL_FLOAT, GL_FALSE, 4, stride, 36 };
		att[ai++] = { ATTRIB_INDICES, GL_UNSIGNED_BYTE, GL_FALSE, 4, stride, 52 };
		mask |= (1u << ATTRIB_WEIGHTS) | (1u << ATTRIB_INDICES);
	}

	// The attribute-pointer cache is keyed by VBO id only. A re-instance reuses
	// the VBO id, so a changed layout (stride/attributes) would keep the old
	// glVertexAttribPointer state and misread every vertex: drop the cache.
	gGeoStats.instanced++;
	if(header->vbo != 0){
		gGeoStats.reinstanced++;
		if(header->stride != stride || header->attribMask != mask)
			gGeoStats.layoutChanged++;
		invalidateAttribCache(header->vbo);
	}

	uint8 *vbuf = rwNewT(uint8, nVerts * stride, MEMDUR_EVENT | ID_GEOMETRY);
	const V3d *pos = geo->morphTargets[0].vertices;
	const V3d *nrm = hasNormals ? geo->morphTargets[0].normals : nil;
	const RGBA *col = hasPrelit ? geo->colors : nil;
	const TexCoords *uv0 = hasTex0 ? geo->texCoords[0] : nil;

	uint8 *p = vbuf;
	for(uint32 i = 0; i < nVerts; i++, p += stride){
		float *fp = (float*)p;
		fp[0] = pos[i].x;
		fp[1] = pos[i].y;
		fp[2] = pos[i].z;
		if(col){
			p[12] = col[i].red;
			p[13] = col[i].green;
			p[14] = col[i].blue;
			p[15] = col[i].alpha;
		}else{
			p[12] = 0; p[13] = 0; p[14] = 0; p[15] = 255;
		}

		if(uv0){
			fp[4] = uv0[i].u;
			fp[5] = uv0[i].v;
		}else{
			fp[4] = 0.0f;
			fp[5] = 0.0f;
		}

		if(hasNormals || skin){
			if(nrm){
				fp[6] = nrm[i].x;
				fp[7] = nrm[i].y;
				fp[8] = nrm[i].z;
			}else{
				fp[6] = 0.0f; fp[7] = 0.0f; fp[8] = 1.0f;
			}
		}
		if(skin){
			const float *w = &skin->weights[i*4];
			const uint8 *idx = &skin->indices[i*4];
			int32 maxBone = skin->numBones;
			if(maxBone > OGLES2_MAX_BONES) maxBone = OGLES2_MAX_BONES;
			for(int k = 0; k < 4; k++){
				if(w[k] == 0.0f || idx[k] >= maxBone){
					fp[9 + k] = 0.0f;
					p[52 + k] = 0;
				}else{
					fp[9 + k] = w[k];
					p[52 + k] = idx[k];
				}
			}
		}
	}

	if(header->vbo == 0)
		glGenBuffers(1, &header->vbo);
	bindVBO(header->vbo);
	glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(nVerts * stride), vbuf, GL_STATIC_DRAW);
	rwFree(vbuf);

	// Build native-strip or triangle-list IBO.
	MeshHeader *meshh = geo->meshHeader;
	header->numMeshes = meshh->numMeshes;
	header->primType = (meshh->flags == MeshHeader::TRISTRIP)
	                 ? GL_TRIANGLE_STRIP : GL_TRIANGLES;
	header->totalNumIndex = meshh->totalIndices;
	header->totalNumVertex = nVerts;
	header->numAttribs = numAttribs;
	if(header->attribDesc)
		rwFree(header->attribDesc);
	header->attribDesc = att;
	header->attribMask = mask;
	header->stride = stride;

	uint16 *ibuf = rwNewT(uint16, meshh->totalIndices, MEMDUR_EVENT | ID_GEOMETRY);
	if(header->inst){
		rwFree(header->inst);
		header->inst = nil;
	}
	header->inst = rwNewT(InstanceData, meshh->numMeshes, MEMDUR_EVENT | ID_GEOMETRY);

	Mesh *mesh = meshh->getMeshes();
	uint32 idxCursor = 0;
	for(uint32 m = 0; m < meshh->numMeshes; m++, mesh++){
		InstanceData *id = &header->inst[m];
		id->numIndex = mesh->numIndices;
		id->material = mesh->material;
		id->offset = idxCursor * sizeof(uint16);

		uint16 minV = 0xFFFFu;
		uint16 maxV = 0;
		for(uint32 j = 0; j < mesh->numIndices; j++){
			uint16 v = mesh->indices[j];
			ibuf[idxCursor + j] = v;
			if(v < minV) minV = v;
			if(v > maxV) maxV = v;
		}
		if(mesh->numIndices > 0 && maxV >= nVerts)
			gGeoStats.badIdx++;
		if(mesh->numIndices > 0){
			id->minVert = minV;
			id->numVertices = (int32)(maxV - minV + 1);
		}else{
			id->minVert = 0;
			id->numVertices = 0;
		}

		// Vertex alpha check (matches gl3/mini).
		bool va = false;
		if(col && (geo->flags & Geometry::PRELIT)){
			for(uint32 j = 0; j < mesh->numIndices; j++){
				if(col[mesh->indices[j]].alpha != 255){
					va = true;
					break;
				}
			}
		}
		id->vertexAlpha = va;
		idxCursor += mesh->numIndices;
	}

	if(header->ibo == 0)
		glGenBuffers(1, &header->ibo);
	bindIBO(header->ibo);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(meshh->totalIndices * sizeof(uint16)),
	             ibuf, GL_STATIC_DRAW);
	rwFree(ibuf);
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	(void)reinstance;
	buildGeometryBuffers(geo, header, false);
}

static void
skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	(void)reinstance;
	buildGeometryBuffers(geo, header, true);
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	(void)geo;
	if(header == nil)
		return;
	if(header->vbo){
		invalidateAttribCache(header->vbo);
		bindVBO(0);
		glDeleteBuffers(1, &header->vbo);
		header->vbo = 0;
	}
	if(header->ibo){
		bindIBO(0);
		glDeleteBuffers(1, &header->ibo);
		header->ibo = 0;
	}
	if(header->attribDesc){
		rwFree(header->attribDesc);
		header->attribDesc = nil;
	}
	if(header->inst){
		rwFree(header->inst);
		header->inst = nil;
	}
}

void *
destroyNativeData(void *object, int32, int32)
{
	Geometry *geo = (Geometry*)object;
	if(geo->instData){
		defaultUninstanceCB(geo, (InstanceDataHeader*)geo->instData);
		rwFree(geo->instData);
		geo->instData = nil;
	}
	return object;
}

// ---------------------------------------------------------------------------
// Vertex attribute pointer binding (only when VBO changes)
// ---------------------------------------------------------------------------

static uint32 g_lastAttribVbo = 0;

void
invalidateAttribCache(uint32 vbo)
{
	if(vbo == 0 || g_lastAttribVbo == vbo)
		g_lastAttribVbo = 0;
}

static void
bindGeometryAttribs(const InstanceDataHeader *header)
{
	setCullMode(rsCache.cullMode);
	bindVBO(header->vbo);
	setAttribMask(header->attribMask);
	if(g_lastAttribVbo != header->vbo){
		g_lastAttribVbo = header->vbo;
		for(int32 i = 0; i < header->numAttribs; i++){
			const AttribDesc &a = header->attribDesc[i];
			glVertexAttribPointer(a.index, a.size, (GLenum)a.type,
			                      (GLboolean)a.normalized, (GLsizei)a.stride,
			                      (const void*)(uintptr)a.offset);
		}
	}
	bindIBO(header->ibo);
}

static bool
materialNeedsBlend(const InstanceData *inst, const Material *mat)
{
	if(inst->vertexAlpha || mat->color.alpha != 255)
		return true;
	if(mat->texture && mat->texture->raster){
		Ogles2Raster *ras = GETOGLES2RASTEREXT(mat->texture->raster);
		if(ras->hasSmoothAlpha)
			return true;
	}
	return false;
}

// ---------------------------------------------------------------------------
// defaultRenderCB
// ---------------------------------------------------------------------------

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	im2dFlush();
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;

	Geometry *geo = atomic->geometry;
	bool isPrelit = (geo->flags & Geometry::PRELIT) != 0;
	bool isLit = (geo->flags & Geometry::LIGHT) != 0 &&
	             (geo->flags & Geometry::NORMALS) != 0;

	LightInfo li;
	if(isLit || (geo->flags & Geometry::LIGHT)){
		gatherLights(atomic, isLit, &li);
	}else{
		li.amb[0] = li.amb[1] = li.amb[2] = isPrelit ? 0.0f : 1.0f;
		li.numDir = 0;
	}

	float32 mvp[16];
	computeMVP(mvp, atomic->getFrame()->getLTM());

	bindGeometryAttribs(header);

	bool alphaTest = rsCache.alphaTestEnable != 0;
	ShaderProgId progId = isLit
		? (alphaTest ? PROG_WORLD_LIT_AT : PROG_WORLD_LIT)
		: (alphaTest ? PROG_WORLD_UNLIT_AT : PROG_WORLD_UNLIT);

	bindProgram(g_progs[progId].prog);
	setUniformMVP(progId, mvp);
	setUniformFog(progId, camFogStart, camFogEnd,
	              rsCache.fogEnable ? 0.0f : 1.0f, rsCache.fogColor);
	if(alphaTest)
		setUniformAlphaRef(progId, rsCache.alphaRefNorm);

	if(isLit){
		setUniformDirLight0(progId, li.dirDir[0], li.dirCol[0]);
		setUniformDirLight1(progId, li.dirDir[1], li.dirCol[1]);
	}

	bool modulate = (geo->flags & Geometry::MODULATE) != 0;
	float fogAmb[3] = { li.amb[0], li.amb[1], li.amb[2] };

	for(uint32 m = 0; m < header->numMeshes; m++){
		const InstanceData *inst = &header->inst[m];
		Material *mat = inst->material;
		if(inst->numIndex == 0 || mat == nil)
			continue;

		float mc[4];
		if(modulate){
			mc[0] = mat->color.red   * (1.0f / 255.0f);
			mc[1] = mat->color.green * (1.0f / 255.0f);
			mc[2] = mat->color.blue  * (1.0f / 255.0f);
			mc[3] = mat->color.alpha * (1.0f / 255.0f);
		}else{
			mc[0] = mc[1] = mc[2] = mc[3] = 1.0f;
		}
		setUniformMatColor(progId, mc);

		if(isLit){
			float sa = mat->surfaceProps.ambient;
			float sd = mat->surfaceProps.diffuse;
			setUniformAmbColor(progId, fogAmb[0]*sa, fogAmb[1]*sa, fogAmb[2]*sa);
			float d0[3] = { li.dirCol[0][0]*sd, li.dirCol[0][1]*sd, li.dirCol[0][2]*sd };
			float d1[3] = { li.dirCol[1][0]*sd, li.dirCol[1][1]*sd, li.dirCol[1][2]*sd };
			setUniformDirLight0(progId, li.dirDir[0], d0);
			setUniformDirLight1(progId, li.dirDir[1], d1);
		}else if(geo->flags & Geometry::LIGHT){
			float sa = mat->surfaceProps.ambient;
			setUniformAmbColor(progId, fogAmb[0]*sa, fogAmb[1]*sa, fogAmb[2]*sa);
		}else{
			setUniformAmbColor(progId, fogAmb[0], fogAmb[1], fogAmb[2]);
		}

		setTexture(0, mat->texture);
		setBlendEnabled(rsCache.vertexAlpha || materialNeedsBlend(inst, mat));

		glDrawRangeElements((GLenum)header->primType,
		                    inst->minVert,
		                    inst->minVert + (uint32)inst->numVertices - 1,
		                    (GLsizei)inst->numIndex,
		                    GL_UNSIGNED_SHORT,
		                    (const void*)(uintptr)inst->offset);

		if(ogles2StatsEnabled){
			ogles2RenderStats.cur.meshes++;
			ogles2RenderStats.cur.drawCalls++;
			ogles2RenderStats.cur.verts += inst->numIndex;
		}
	}

	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.drawUs += rwogles2HostMicros() - t0;
}

// ---------------------------------------------------------------------------
// Skinning pipeline (GPU 4-bone affine 3x4)
// ---------------------------------------------------------------------------

static float boneVec4s[OGLES2_MAX_BONES * 12];

static void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	im2dFlush();
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;

	Geometry *geo = atomic->geometry;
	Skin *skin = Skin::get(geo);
	HAnimHierarchy *hier = Skin::getHierarchy(atomic);
	if(skin == nil || hier == nil){
		defaultRenderCB(atomic, header);
		return;
	}

	int numBones = skin->numBones;
	if(hier->numNodes < numBones)
		numBones = hier->numNodes;
	if(numBones > OGLES2_MAX_BONES)
		numBones = OGLES2_MAX_BONES;

	Matrix *boneMats = hier->matrices;
	Matrix *invMats = (Matrix*)skin->inverseMatrices;
	if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
		for(int i = 0; i < numBones; i++){
			Matrix inv = invMats[i], m;
			inv.flags = 0;
			Matrix::mult(&m, &inv, &boneMats[i]);
			float *dst = &boneVec4s[i * 12];
			dst[0]  = m.right.x; dst[1]  = m.up.x; dst[2]  = m.at.x; dst[3]  = m.pos.x;
			dst[4]  = m.right.y; dst[5]  = m.up.y; dst[6]  = m.at.y; dst[7]  = m.pos.y;
			dst[8]  = m.right.z; dst[9]  = m.up.z; dst[10] = m.at.z; dst[11] = m.pos.z;
		}
	}else{
		Matrix invAtmMat;
		Matrix::invert(&invAtmMat, atomic->getFrame()->getLTM());
		for(int i = 0; i < numBones; i++){
			Matrix inv = invMats[i], tmp, m;
			inv.flags = 0;
			Matrix::mult(&tmp, &boneMats[i], &invAtmMat);
			Matrix::mult(&m, &inv, &tmp);
			float *dst = &boneVec4s[i * 12];
			dst[0]  = m.right.x; dst[1]  = m.up.x; dst[2]  = m.at.x; dst[3]  = m.pos.x;
			dst[4]  = m.right.y; dst[5]  = m.up.y; dst[6]  = m.at.y; dst[7]  = m.pos.y;
			dst[8]  = m.right.z; dst[9]  = m.up.z; dst[10] = m.at.z; dst[11] = m.pos.z;
		}
	}

	LightInfo li;
	gatherLights(atomic, true, &li);

	float32 mvp[16];
	computeMVP(mvp, atomic->getFrame()->getLTM());

	bindGeometryAttribs(header);
	bindProgram(g_progs[PROG_SKIN].prog);
	setUniformMVP(PROG_SKIN, mvp);
	setUniformBones(PROG_SKIN, boneVec4s, numBones);
	setUniformFog(PROG_SKIN, camFogStart, camFogEnd,
	              rsCache.fogEnable ? 0.0f : 1.0f, rsCache.fogColor);

	for(uint32 m = 0; m < header->numMeshes; m++){
		const InstanceData *inst = &header->inst[m];
		Material *mat = inst->material;
		if(inst->numIndex == 0 || mat == nil)
			continue;

		float mc[4] = {
			mat->color.red   * (1.0f / 255.0f),
			mat->color.green * (1.0f / 255.0f),
			mat->color.blue  * (1.0f / 255.0f),
			mat->color.alpha * (1.0f / 255.0f),
		};
		setUniformMatColor(PROG_SKIN, mc);
		float sa = mat->surfaceProps.ambient;
		float sd = mat->surfaceProps.diffuse;
		setUniformAmbColor(PROG_SKIN, li.amb[0]*sa, li.amb[1]*sa, li.amb[2]*sa);
		float d0[3] = { li.dirCol[0][0]*sd, li.dirCol[0][1]*sd, li.dirCol[0][2]*sd };
		float d1[3] = { li.dirCol[1][0]*sd, li.dirCol[1][1]*sd, li.dirCol[1][2]*sd };
		setUniformDirLight0(PROG_SKIN, li.dirDir[0], d0);
		setUniformDirLight1(PROG_SKIN, li.dirDir[1], d1);

		setTexture(0, mat->texture);
		setBlendEnabled(rsCache.vertexAlpha || materialNeedsBlend(inst, mat));

		glDrawRangeElements((GLenum)header->primType,
		                    inst->minVert,
		                    inst->minVert + (uint32)inst->numVertices - 1,
		                    (GLsizei)inst->numIndex,
		                    GL_UNSIGNED_SHORT,
		                    (const void*)(uintptr)inst->offset);

		if(ogles2StatsEnabled){
			ogles2RenderStats.cur.skinMeshes++;
			ogles2RenderStats.cur.drawCalls++;
			ogles2RenderStats.cur.verts += inst->numIndex;
		}
	}

	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.skinUs += rwogles2HostMicros() - t0;
}

// ---------------------------------------------------------------------------
// MatFX single-pass envmap pipeline
// ---------------------------------------------------------------------------

static void
matfxRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	if(!rwogles2GetOptions()->matfx){
		defaultRenderCB(atomic, header);
		return;
	}

	bool hasEnv = false;
	for(uint32 m = 0; m < header->numMeshes; m++){
		Material *mat = header->inst[m].material;
		if(mat == nil) continue;
		MatFX *mfx = MatFX::get(mat);
		if(mfx == nil) continue;
		int32 ei = mfx->getEffectIndex(MatFX::ENVMAP);
		if(ei >= 0){
			MatFX::Env *env = &mfx->fx[ei].env;
			if(env->tex && env->tex->raster && env->coefficient != 0.0f && !env->fbAlpha){
				hasEnv = true;
				break;
			}
		}
	}
	if(!hasEnv){
		defaultRenderCB(atomic, header);
		return;
	}

	im2dFlush();
	unsigned int t0 = ogles2StatsEnabled ? rwogles2HostMicros() : 0;

	Geometry *geo = atomic->geometry;
	bool isLit = (geo->flags & Geometry::LIGHT) != 0 &&
	             (geo->flags & Geometry::NORMALS) != 0;
	LightInfo li;
	gatherLights(atomic, isLit, &li);

	Matrix *atomicLTM = atomic->getFrame()->getLTM();
	float32 mvp[16];
	computeMVP(mvp, atomicLTM);

	bindGeometryAttribs(header);

	float sx = MatFX::envMapFlipU ? -0.5f : 0.5f;
	Frame *lastEnvFrame = (Frame*)(uintptr)-1;
	Matrix envM;

	for(uint32 m = 0; m < header->numMeshes; m++){
		const InstanceData *inst = &header->inst[m];
		Material *mat = inst->material;
		if(inst->numIndex == 0 || mat == nil)
			continue;

		MatFX *mfx = MatFX::get(mat);
		MatFX::Env *env = nil;
		if(mfx){
			int32 ei = mfx->getEffectIndex(MatFX::ENVMAP);
			if(ei >= 0){
				MatFX::Env *e = &mfx->fx[ei].env;
				if(e->tex && e->tex->raster && e->coefficient != 0.0f && !e->fbAlpha)
					env = e;
			}
		}

		bool alphaTest = rsCache.alphaTestEnable != 0;
		ShaderProgId progId = env
			? PROG_MATFX_ENV
			: (isLit ? (alphaTest ? PROG_WORLD_LIT_AT : PROG_WORLD_LIT)
			         : (alphaTest ? PROG_WORLD_UNLIT_AT : PROG_WORLD_UNLIT));
		bindProgram(g_progs[progId].prog);
		setUniformMVP(progId, mvp);
		setUniformFog(progId, camFogStart, camFogEnd,
		              rsCache.fogEnable ? 0.0f : 1.0f, rsCache.fogColor);
		if(alphaTest && !env)
			setUniformAlphaRef(progId, rsCache.alphaRefNorm);

		float mc[4] = {
			mat->color.red   * (1.0f / 255.0f),
			mat->color.green * (1.0f / 255.0f),
			mat->color.blue  * (1.0f / 255.0f),
			mat->color.alpha * (1.0f / 255.0f),
		};
		setUniformMatColor(progId, mc);
		float sa = mat->surfaceProps.ambient;
		float sd = mat->surfaceProps.diffuse;
		setUniformAmbColor(progId, li.amb[0]*sa, li.amb[1]*sa, li.amb[2]*sa);
		if(isLit || env){
			float d0[3] = { li.dirCol[0][0]*sd, li.dirCol[0][1]*sd, li.dirCol[0][2]*sd };
			float d1[3] = { li.dirCol[1][0]*sd, li.dirCol[1][1]*sd, li.dirCol[1][2]*sd };
			setUniformDirLight0(progId, li.dirDir[0], d0);
			setUniformDirLight1(progId, li.dirDir[1], d1);
		}

		setTexture(0, mat->texture);
		if(env){
			Frame *ef = env->frame ? env->frame : engine->currentCamera->getFrame();
			if(ef != lastEnvFrame){
				Matrix invE;
				Matrix::invert(&invE, ef->getLTM());
				Matrix::mult(&envM, &invE, atomicLTM);
				lastEnvFrame = ef;
			}
			float row0[3] = { envM.right.x * sx, envM.up.x * sx, envM.at.x * sx };
			float row1[3] = { envM.right.y * 0.5f, envM.up.y * 0.5f, envM.at.y * 0.5f };
			setUniformEnv(progId, row0, row1, env->coefficient);
			setTexture(1, env->tex);
		}

		setBlendEnabled(rsCache.vertexAlpha || materialNeedsBlend(inst, mat));

		glDrawRangeElements((GLenum)header->primType,
		                    inst->minVert,
		                    inst->minVert + (uint32)inst->numVertices - 1,
		                    (GLsizei)inst->numIndex,
		                    GL_UNSIGNED_SHORT,
		                    (const void*)(uintptr)inst->offset);

		if(ogles2StatsEnabled){
			ogles2RenderStats.cur.meshes++;
			ogles2RenderStats.cur.drawCalls++;
			ogles2RenderStats.cur.verts += inst->numIndex;
		}
	}

	if(ogles2StatsEnabled)
		ogles2RenderStats.cur.drawUs += rwogles2HostMicros() - t0;
}

// ---------------------------------------------------------------------------
// Pipeline plumbing
// ---------------------------------------------------------------------------

static void
instancePipe(rw::ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if(geo == nil) return;
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	// A geometry the game relocked (e.g. the animated water mesh) must be
	// reinstanced even when the mesh itself did not change.
	if(header && header->serialNumber == geo->meshHeader->serialNum &&
	   !geo->lockedSinceInst)
		return;
	ObjPipeline *op = (ObjPipeline*)pipe;
	if(header == nil){
		header = rwNewT(InstanceDataHeader, 1, MEMDUR_EVENT | ID_GEOMETRY);
		memset(header, 0, sizeof(*header));
		header->platform = PLATFORM_OGLES2;
		geo->instData = header;
		op->instanceCB(geo, header, 0);
	}else{
		op->instanceCB(geo, header, 1);
	}
	header->serialNumber = geo->meshHeader->serialNum;
	geo->lockedSinceInst = 0;
}

static void
uninstancePipe(rw::ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if(geo == nil || geo->instData == nil)
		return;
	ObjPipeline *op = (ObjPipeline*)pipe;
	op->uninstanceCB(geo, (InstanceDataHeader*)geo->instData);
	rwFree(geo->instData);
	geo->instData = nil;
}

static void
renderPipe(rw::ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if(geo == nil) return;
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header == nil || header->serialNumber != geo->meshHeader->serialNum ||
	   geo->lockedSinceInst){
		instancePipe(pipe, atomic);
		header = (InstanceDataHeader*)geo->instData;
	}
	ObjPipeline *op = (ObjPipeline*)pipe;
	op->renderCB(atomic, header);
}

void
ObjPipeline::init(void)
{
	this->rw::ObjPipeline::init(PLATFORM_OGLES2);
	this->impl.instance = instancePipe;
	this->impl.uninstance = uninstancePipe;
	this->impl.render = renderPipe;
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
}

ObjPipeline *
ObjPipeline::create(void)
{
	ObjPipeline *pipe = rwNewT(ObjPipeline, 1, MEMDUR_GLOBAL);
	pipe->init();
	return pipe;
}

ObjPipeline *
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	return pipe;
}

ObjPipeline *
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = skinInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = skinRenderCB;
	return pipe;
}

ObjPipeline *
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = matfxRenderCB;
	return pipe;
}

static void *
skinOpen(void *o, int32, int32)
{
	skinGlobals.pipelines[PLATFORM_OGLES2] = makeSkinPipeline();
	return o;
}

static void *
skinClose(void *o, int32, int32)
{
	if(skinGlobals.pipelines[PLATFORM_OGLES2]){
		((ObjPipeline*)skinGlobals.pipelines[PLATFORM_OGLES2])->destroy();
		skinGlobals.pipelines[PLATFORM_OGLES2] = nil;
	}
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_OGLES2, 0, ID_SKIN, skinOpen, skinClose);
}

static void *
matfxOpen(void *o, int32, int32)
{
	matFXGlobals.pipelines[PLATFORM_OGLES2] = makeMatFXPipeline();
	return o;
}

static void *
matfxClose(void *o, int32, int32)
{
	if(matFXGlobals.pipelines[PLATFORM_OGLES2]){
		((ObjPipeline*)matFXGlobals.pipelines[PLATFORM_OGLES2])->destroy();
		matFXGlobals.pipelines[PLATFORM_OGLES2] = nil;
	}
	return o;
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_OGLES2, 0, ID_MATFX, matfxOpen, matfxClose);
}

}	// namespace ogles2
}	// namespace rw
