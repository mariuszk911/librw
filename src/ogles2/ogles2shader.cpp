#include <stdio.h>
#include <string.h>
#include <proto/ogles2.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "rwogles2.h"
#include "ogles2shader.h"

namespace rw {
namespace ogles2 {

ShaderProg g_progs[NUM_PROGS];

// ---------------------------------------------------------------------------
// Minimal GLSL ES 1.00 shader sources
// ---------------------------------------------------------------------------

static const char *vs_world_unlit =
"uniform mat4 u_mvp;\n"
"uniform vec3 u_ambColor;\n"
"uniform vec4 u_matColor;\n"
"uniform vec4 u_fogParams;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 p = u_mvp * vec4(a_pos, 1.0);\n"
"    gl_Position = p;\n"
"    vec3 c = clamp(a_color.rgb + u_ambColor, 0.0, 1.0);\n"
"    v_color = vec4(c, a_color.a) * u_matColor;\n"
"    v_uv0 = a_tex0;\n"
"    v_fog = clamp((u_fogParams.y - p.w) * u_fogParams.z + u_fogParams.w, 0.0, 1.0);\n"
"}\n";

static const char *vs_world_lit =
"uniform mat4 u_mvp;\n"
"uniform vec3 u_ambColor;\n"
"uniform vec3 u_dirDir0;\n"
"uniform vec3 u_dirCol0;\n"
"uniform vec3 u_dirDir1;\n"
"uniform vec3 u_dirCol1;\n"
"uniform vec4 u_matColor;\n"
"uniform vec4 u_fogParams;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"attribute vec3 a_normal;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 p = u_mvp * vec4(a_pos, 1.0);\n"
"    gl_Position = p;\n"
"    float d0 = max(dot(a_normal, u_dirDir0), 0.0);\n"
"    float d1 = max(dot(a_normal, u_dirDir1), 0.0);\n"
"    vec3 c = clamp(a_color.rgb + u_ambColor + d0 * u_dirCol0 + d1 * u_dirCol1, 0.0, 1.0);\n"
"    v_color = vec4(c, a_color.a) * u_matColor;\n"
"    v_uv0 = a_tex0;\n"
"    v_fog = clamp((u_fogParams.y - p.w) * u_fogParams.z + u_fogParams.w, 0.0, 1.0);\n"
"}\n";

static const char *vs_skin =
"uniform mat4 u_mvp;\n"
"uniform vec4 u_bones[192];\n"
"uniform vec3 u_ambColor;\n"
"uniform vec3 u_dirDir0;\n"
"uniform vec3 u_dirCol0;\n"
"uniform vec3 u_dirDir1;\n"
"uniform vec3 u_dirCol1;\n"
"uniform vec4 u_matColor;\n"
"uniform vec4 u_fogParams;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"attribute vec3 a_normal;\n"
"attribute vec4 a_weights;\n"
"attribute vec4 a_indices;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    int i0 = int(a_indices.x) * 3;\n"
"    int i1 = int(a_indices.y) * 3;\n"
"    int i2 = int(a_indices.z) * 3;\n"
"    int i3 = int(a_indices.w) * 3;\n"
"    vec4 r0 = u_bones[i0] * a_weights.x + u_bones[i1] * a_weights.y + u_bones[i2] * a_weights.z + u_bones[i3] * a_weights.w;\n"
"    vec4 r1 = u_bones[i0 + 1] * a_weights.x + u_bones[i1 + 1] * a_weights.y + u_bones[i2 + 1] * a_weights.z + u_bones[i3 + 1] * a_weights.w;\n"
"    vec4 r2 = u_bones[i0 + 2] * a_weights.x + u_bones[i1 + 2] * a_weights.y + u_bones[i2 + 2] * a_weights.z + u_bones[i3 + 2] * a_weights.w;\n"
"    vec4 pos = vec4(dot(r0, vec4(a_pos, 1.0)), dot(r1, vec4(a_pos, 1.0)), dot(r2, vec4(a_pos, 1.0)), 1.0);\n"
"    vec3 nrm = vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal));\n"
"    vec4 p = u_mvp * pos;\n"
"    gl_Position = p;\n"
"    float d0 = max(dot(nrm, u_dirDir0), 0.0);\n"
"    float d1 = max(dot(nrm, u_dirDir1), 0.0);\n"
"    vec3 c = clamp(a_color.rgb + u_ambColor + d0 * u_dirCol0 + d1 * u_dirCol1, 0.0, 1.0);\n"
"    v_color = vec4(c, a_color.a) * u_matColor;\n"
"    v_uv0 = a_tex0;\n"
"    v_fog = clamp((u_fogParams.y - p.w) * u_fogParams.z + u_fogParams.w, 0.0, 1.0);\n"
"}\n";

static const char *vs_matfx_env =
"uniform mat4 u_mvp;\n"
"uniform vec3 u_ambColor;\n"
"uniform vec3 u_dirDir0;\n"
"uniform vec3 u_dirCol0;\n"
"uniform vec3 u_dirDir1;\n"
"uniform vec3 u_dirCol1;\n"
"uniform vec4 u_matColor;\n"
"uniform vec4 u_fogParams;\n"
"uniform vec3 u_envRow0;\n"
"uniform vec3 u_envRow1;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"attribute vec3 a_normal;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying vec2 v_uvEnv;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 p = u_mvp * vec4(a_pos, 1.0);\n"
"    gl_Position = p;\n"
"    float d0 = max(dot(a_normal, u_dirDir0), 0.0);\n"
"    float d1 = max(dot(a_normal, u_dirDir1), 0.0);\n"
"    vec3 c = clamp(a_color.rgb + u_ambColor + d0 * u_dirCol0 + d1 * u_dirCol1, 0.0, 1.0);\n"
"    v_color = vec4(c, a_color.a) * u_matColor;\n"
"    v_uv0 = a_tex0;\n"
"    v_uvEnv = vec2(0.5 + dot(a_normal, u_envRow0), 0.5 + dot(a_normal, u_envRow1));\n"
"    v_fog = clamp((u_fogParams.y - p.w) * u_fogParams.z + u_fogParams.w, 0.0, 1.0);\n"
"}\n";

static const char *vs_im2d =
"uniform vec4 u_xform;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"void main() {\n"
"    gl_Position = vec4(a_pos.xy * u_xform.xy + u_xform.zw, a_pos.z, 1.0);\n"
"    v_color = a_color;\n"
"    v_uv0 = a_tex0;\n"
"}\n";

static const char *vs_im3d =
"uniform mat4 u_mvp;\n"
"uniform vec4 u_fogParams;\n"
"attribute vec3 a_pos;\n"
"attribute vec4 a_color;\n"
"attribute vec2 a_tex0;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 p = u_mvp * vec4(a_pos, 1.0);\n"
"    gl_Position = p;\n"
"    v_color = a_color;\n"
"    v_uv0 = a_tex0;\n"
"    v_fog = clamp((u_fogParams.y - p.w) * u_fogParams.z + u_fogParams.w, 0.0, 1.0);\n"
"}\n";

static const char *fs_world =
"precision mediump float;\n"
"uniform sampler2D u_tex0;\n"
"uniform vec4 u_fogColor;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 tex = texture2D(u_tex0, v_uv0) * v_color;\n"
"    gl_FragColor = vec4(mix(u_fogColor.rgb, tex.rgb, v_fog), tex.a);\n"
"}\n";

static const char *fs_world_at =
"precision mediump float;\n"
"uniform sampler2D u_tex0;\n"
"uniform vec4 u_fogColor;\n"
"uniform float u_alphaRef;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 tex = texture2D(u_tex0, v_uv0) * v_color;\n"
"    if (tex.a < u_alphaRef) discard;\n"
"    gl_FragColor = vec4(mix(u_fogColor.rgb, tex.rgb, v_fog), tex.a);\n"
"}\n";

static const char *fs_matfx_env =
"precision mediump float;\n"
"uniform sampler2D u_tex0;\n"
"uniform sampler2D u_tex1;\n"
"uniform vec4 u_fogColor;\n"
"uniform float u_envCoef;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"varying vec2 v_uvEnv;\n"
"varying float v_fog;\n"
"void main() {\n"
"    vec4 base = texture2D(u_tex0, v_uv0) * v_color;\n"
"    vec3 env = texture2D(u_tex1, v_uvEnv).rgb * v_color.rgb * u_envCoef;\n"
"    gl_FragColor = vec4(mix(u_fogColor.rgb, base.rgb + env, v_fog), base.a);\n"
"}\n";

static const char *fs_im2d =
"precision mediump float;\n"
"uniform sampler2D u_tex0;\n"
"uniform float u_alphaRef;\n"
"varying vec4 v_color;\n"
"varying vec2 v_uv0;\n"
"void main() {\n"
"    vec4 tex = texture2D(u_tex0, v_uv0) * v_color;\n"
"    if (tex.a < u_alphaRef) discard;\n"
"    gl_FragColor = tex;\n"
"}\n";

static GLuint
compileShader(GLenum type, const char *src, const char *name)
{
	GLuint sh = glCreateShader(type);
	glShaderSource(sh, 1, &src, NULL);
	glCompileShader(sh);
	GLint ok = 0;
	glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if(!ok){
		char log[512];
		GLsizei len = 0;
		glGetShaderInfoLog(sh, sizeof(log), &len, log);
		ogles2Log("shader compile failed (%s): %s", name, log);
		glDeleteShader(sh);
		return 0;
	}
	return sh;
}

static bool
linkProgram(ShaderProgId id, const char *vsSrc, const char *fsSrc, const char *name)
{
	GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc, name);
	GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSrc, name);
	if(!vs || !fs){
		if(vs) glDeleteShader(vs);
		if(fs) glDeleteShader(fs);
		return false;
	}
	GLuint p = glCreateProgram();
	glAttachShader(p, vs);
	glAttachShader(p, fs);
	glBindAttribLocation(p, ATTRIB_POS, "a_pos");
	glBindAttribLocation(p, ATTRIB_COLOR, "a_color");
	glBindAttribLocation(p, ATTRIB_TEXCOORDS0, "a_tex0");
	glBindAttribLocation(p, ATTRIB_NORMAL, "a_normal");
	glBindAttribLocation(p, ATTRIB_WEIGHTS, "a_weights");
	glBindAttribLocation(p, ATTRIB_INDICES, "a_indices");
	glLinkProgram(p);
	glDeleteShader(vs);
	glDeleteShader(fs);

	GLint ok = 0;
	glGetProgramiv(p, GL_LINK_STATUS, &ok);
	if(!ok){
		char log[512];
		GLsizei len = 0;
		glGetProgramInfoLog(p, sizeof(log), &len, log);
		ogles2Log("program link failed (%s): %s", name, log);
		glDeleteProgram(p);
		return false;
	}

	ShaderProg *sp = &g_progs[id];
	memset(sp, 0, sizeof(*sp));
	sp->prog = p;
	sp->u_mvp = glGetUniformLocation(p, "u_mvp");
	sp->u_xform = glGetUniformLocation(p, "u_xform");
	sp->u_matColor = glGetUniformLocation(p, "u_matColor");
	sp->u_ambColor = glGetUniformLocation(p, "u_ambColor");
	sp->u_dirDir0 = glGetUniformLocation(p, "u_dirDir0");
	sp->u_dirCol0 = glGetUniformLocation(p, "u_dirCol0");
	sp->u_dirDir1 = glGetUniformLocation(p, "u_dirDir1");
	sp->u_dirCol1 = glGetUniformLocation(p, "u_dirCol1");
	sp->u_fogParams = glGetUniformLocation(p, "u_fogParams");
	sp->u_fogColor = glGetUniformLocation(p, "u_fogColor");
	sp->u_alphaRef = glGetUniformLocation(p, "u_alphaRef");
	sp->u_tex0 = glGetUniformLocation(p, "u_tex0");
	sp->u_tex1 = glGetUniformLocation(p, "u_tex1");
	sp->u_bones = glGetUniformLocation(p, "u_bones");
	sp->u_envRow0 = glGetUniformLocation(p, "u_envRow0");
	sp->u_envRow1 = glGetUniformLocation(p, "u_envRow1");
	sp->u_envCoef = glGetUniformLocation(p, "u_envCoef");

	// Set sampler units once.
	bindProgram(p);
	if(sp->u_tex0 >= 0) glUniform1i(sp->u_tex0, 0);
	if(sp->u_tex1 >= 0) glUniform1i(sp->u_tex1, 1);

	// Poison cached values so first upload always writes.
	sp->c_alphaRef = -1.0f;
	sp->c_envCoef = -1.0f;
	sp->c_matColor[0] = -1.0f;
	sp->c_ambColor[0] = -1.0f;
	sp->c_dirCol0[0] = -1.0f;
	sp->c_dirCol1[0] = -1.0f;
	sp->c_fogParams[0] = -1.0f;
	sp->c_fogColor[0] = -1.0f;
	sp->c_xform[0] = -1.0f;
	sp->c_envRow0[0] = 1e9f;
	sp->c_envRow1[0] = 1e9f;
	sp->initialized = true;
	return true;
}

bool
initShaders(void)
{
	if(!linkProgram(PROG_WORLD_UNLIT, vs_world_unlit, fs_world, "world_unlit"))
		return false;
	if(!linkProgram(PROG_WORLD_UNLIT_AT, vs_world_unlit, fs_world_at, "world_unlit_at"))
		return false;
	if(!linkProgram(PROG_WORLD_LIT, vs_world_lit, fs_world, "world_lit"))
		return false;
	if(!linkProgram(PROG_WORLD_LIT_AT, vs_world_lit, fs_world_at, "world_lit_at"))
		return false;
	if(!linkProgram(PROG_SKIN, vs_skin, fs_world, "skin"))
		return false;
	if(!linkProgram(PROG_MATFX_ENV, vs_matfx_env, fs_matfx_env, "matfx_env"))
		return false;
	if(!linkProgram(PROG_IM2D, vs_im2d, fs_im2d, "im2d"))
		return false;
	if(!linkProgram(PROG_IM3D, vs_im3d, fs_world, "im3d"))
		return false;
	ogles2Log("shaders: %d programs linked", (int)NUM_PROGS);
	return true;
}

void
destroyShaders(void)
{
	bindProgram(0);
	for(int i = 0; i < NUM_PROGS; i++){
		if(g_progs[i].prog){
			glDeleteProgram(g_progs[i].prog);
			g_progs[i].prog = 0;
		}
		g_progs[i].initialized = false;
	}
}

void
setUniformMVP(ShaderProgId id, const float mvp[16])
{
	GLint loc = g_progs[id].u_mvp;
	if(loc >= 0)
		glUniformMatrix4fv(loc, 1, GL_FALSE, mvp);
}

void
setUniformMatColor(ShaderProgId id, const float c[4])
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_matColor < 0) return;
	if(sp->c_matColor[0] == c[0] && sp->c_matColor[1] == c[1] &&
	   sp->c_matColor[2] == c[2] && sp->c_matColor[3] == c[3])
		return;
	memcpy(sp->c_matColor, c, sizeof(float) * 4);
	glUniform4fv(sp->u_matColor, 1, c);
}

void
setUniformAmbColor(ShaderProgId id, float r, float g, float b)
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_ambColor < 0) return;
	if(sp->c_ambColor[0] == r && sp->c_ambColor[1] == g && sp->c_ambColor[2] == b)
		return;
	sp->c_ambColor[0] = r;
	sp->c_ambColor[1] = g;
	sp->c_ambColor[2] = b;
	glUniform3f(sp->u_ambColor, r, g, b);
}

void
setUniformDirLight0(ShaderProgId id, const float dir[3], const float col[3])
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_dirDir0 >= 0 &&
	   (sp->c_dirDir0[0] != dir[0] || sp->c_dirDir0[1] != dir[1] || sp->c_dirDir0[2] != dir[2])){
		memcpy(sp->c_dirDir0, dir, sizeof(float) * 3);
		glUniform3fv(sp->u_dirDir0, 1, dir);
	}
	if(sp->u_dirCol0 >= 0 &&
	   (sp->c_dirCol0[0] != col[0] || sp->c_dirCol0[1] != col[1] || sp->c_dirCol0[2] != col[2])){
		memcpy(sp->c_dirCol0, col, sizeof(float) * 3);
		glUniform3fv(sp->u_dirCol0, 1, col);
	}
}

void
setUniformDirLight1(ShaderProgId id, const float dir[3], const float col[3])
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_dirDir1 >= 0 &&
	   (sp->c_dirDir1[0] != dir[0] || sp->c_dirDir1[1] != dir[1] || sp->c_dirDir1[2] != dir[2])){
		memcpy(sp->c_dirDir1, dir, sizeof(float) * 3);
		glUniform3fv(sp->u_dirDir1, 1, dir);
	}
	if(sp->u_dirCol1 >= 0 &&
	   (sp->c_dirCol1[0] != col[0] || sp->c_dirCol1[1] != col[1] || sp->c_dirCol1[2] != col[2])){
		memcpy(sp->c_dirCol1, col, sizeof(float) * 3);
		glUniform3fv(sp->u_dirCol1, 1, col);
	}
}

void
setUniformFog(ShaderProgId id, float start, float end, float disable, const float col[4])
{
	ShaderProg *sp = &g_progs[id];
	float invRange = (end > start) ? (1.0f / (end - start)) : 0.0f;
	float fp[4] = { start, end, invRange, disable };
	if(sp->u_fogParams >= 0 &&
	   (sp->c_fogParams[0] != fp[0] || sp->c_fogParams[1] != fp[1] ||
	    sp->c_fogParams[2] != fp[2] || sp->c_fogParams[3] != fp[3])){
		memcpy(sp->c_fogParams, fp, sizeof(fp));
		glUniform4fv(sp->u_fogParams, 1, fp);
	}
	if(sp->u_fogColor >= 0 &&
	   (sp->c_fogColor[0] != col[0] || sp->c_fogColor[1] != col[1] ||
	    sp->c_fogColor[2] != col[2] || sp->c_fogColor[3] != col[3])){
		memcpy(sp->c_fogColor, col, sizeof(float) * 4);
		glUniform4fv(sp->u_fogColor, 1, col);
	}
}

void
setUniformAlphaRef(ShaderProgId id, float ref)
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_alphaRef >= 0 && sp->c_alphaRef != ref){
		sp->c_alphaRef = ref;
		glUniform1f(sp->u_alphaRef, ref);
	}
}

void
setUniformIm2DXform(ShaderProgId id, float sx, float sy, float ox, float oy)
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_xform >= 0 &&
	   (sp->c_xform[0] != sx || sp->c_xform[1] != sy ||
	    sp->c_xform[2] != ox || sp->c_xform[3] != oy)){
		sp->c_xform[0] = sx;
		sp->c_xform[1] = sy;
		sp->c_xform[2] = ox;
		sp->c_xform[3] = oy;
		glUniform4f(sp->u_xform, sx, sy, ox, oy);
	}
}

void
setUniformBones(ShaderProgId id, const float *vec4s, int numBones)
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_bones >= 0 && numBones > 0){
		if(numBones > OGLES2_MAX_BONES)
			numBones = OGLES2_MAX_BONES;
		glUniform4fv(sp->u_bones, numBones * 3, vec4s);
	}
}

void
setUniformEnv(ShaderProgId id, const float row0[3], const float row1[3], float coef)
{
	ShaderProg *sp = &g_progs[id];
	if(sp->u_envRow0 >= 0 &&
	   (sp->c_envRow0[0] != row0[0] || sp->c_envRow0[1] != row0[1] || sp->c_envRow0[2] != row0[2])){
		memcpy(sp->c_envRow0, row0, sizeof(float) * 3);
		glUniform3fv(sp->u_envRow0, 1, row0);
	}
	if(sp->u_envRow1 >= 0 &&
	   (sp->c_envRow1[0] != row1[0] || sp->c_envRow1[1] != row1[1] || sp->c_envRow1[2] != row1[2])){
		memcpy(sp->c_envRow1, row1, sizeof(float) * 3);
		glUniform3fv(sp->u_envRow1, 1, row1);
	}
	if(sp->u_envCoef >= 0 && sp->c_envCoef != coef){
		sp->c_envCoef = coef;
		glUniform1f(sp->u_envCoef, coef);
	}
}

}	// namespace ogles2
}	// namespace rw
