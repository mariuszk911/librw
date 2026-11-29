#ifndef RW_OGLES2_SHADER_H
#define RW_OGLES2_SHADER_H

#include <GLES2/gl2.h>

namespace rw {
namespace ogles2 {

enum ShaderProgId
{
	PROG_WORLD_UNLIT = 0,
	PROG_WORLD_UNLIT_AT,
	PROG_WORLD_LIT,
	PROG_WORLD_LIT_AT,
	PROG_SKIN,
	PROG_MATFX_ENV,
	PROG_IM2D,
	PROG_IM3D,
	NUM_PROGS
};

#define OGLES2_MAX_BONES 64

struct ShaderProg
{
	GLuint prog;
	GLint  u_mvp;
	GLint  u_xform;
	GLint  u_matColor;
	GLint  u_ambColor;
	GLint  u_dirDir0;
	GLint  u_dirCol0;
	GLint  u_dirDir1;
	GLint  u_dirCol1;
	GLint  u_fogParams;
	GLint  u_fogColor;
	GLint  u_alphaRef;
	GLint  u_tex0;
	GLint  u_tex1;
	GLint  u_bones;
	GLint  u_envRow0;
	GLint  u_envRow1;
	GLint  u_envCoef;

	// Per-program cached uniform values to skip redundant glUniform* calls.
	float  c_matColor[4];
	float  c_ambColor[3];
	float  c_dirDir0[3];
	float  c_dirCol0[3];
	float  c_dirDir1[3];
	float  c_dirCol1[3];
	float  c_fogParams[4];
	float  c_fogColor[4];
	float  c_xform[4];
	float  c_alphaRef;
	float  c_envRow0[3];
	float  c_envRow1[3];
	float  c_envCoef;
	bool   initialized;
};

extern ShaderProg g_progs[NUM_PROGS];

bool initShaders(void);
void destroyShaders(void);

// Uniform upload helpers (assume `prog` is already bound via bindProgram).
void setUniformMVP(ShaderProgId id, const float mvp[16]);
void setUniformMatColor(ShaderProgId id, const float c[4]);
void setUniformAmbColor(ShaderProgId id, float r, float g, float b);
void setUniformDirLight0(ShaderProgId id, const float dir[3], const float col[3]);
void setUniformDirLight1(ShaderProgId id, const float dir[3], const float col[3]);
void setUniformFog(ShaderProgId id, float start, float end, float disable, const float col[4]);
void setUniformAlphaRef(ShaderProgId id, float ref);
void setUniformIm2DXform(ShaderProgId id, float sx, float sy, float ox, float oy);
void setUniformBones(ShaderProgId id, const float *vec4s, int numBones);
void setUniformEnv(ShaderProgId id, const float row0[3], const float row1[3], float coef);

}	// namespace ogles2
}	// namespace rw

#endif /* RW_OGLES2_SHADER_H */
