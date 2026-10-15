#pragma once
// ---------------------------------------------------------------------------
// CPU per-vertex lighting for the MINI backend.
//
// MiniGL is fixed-function only, so the MINI backend previously had no lighting
// path and rendered LIGHT geometry unshaded as texture*white. This is that path
// on the CPU.
//
// It mirrors librw's GL3 default vertex shader (gl/shaders/default.vert):
//     color = clamp(base + ambient*surfAmbient
//                       + sum(dir) max(0,dot(N,-dir)) * lightColor * surfDiffuse)
//             * materialColor
//   with base = 0 for non-prelit geometry, or the baked prelit colour for
//   PRELIT geometry. Only the directional term is implemented here: GTA drives
//   its dynamic point lights through the ambient/directional colours
//   (CPointLights -> SetAmbientAndDirectionalColours), not RpLight locals.
//
// The math is dependency-free so it can be unit-tested on the host, like
// miniskin.h / miniarray.h. Light directions are expected to be unit length
// (RW frame axes are orthonormal), so no runtime sqrt is needed.
// ---------------------------------------------------------------------------

#define MINI_MAX_DIR_LIGHTS 8

struct MiniDirLight
{
	float dx, dy, dz;	// direction the light shines along (RW frame "at")
	float r, g, b;		// light colour, 0..1
};

struct MiniLightState
{
	float ambR, ambG, ambB;	// summed ambient colour, 0..1
	int   numDir;
	MiniDirLight dir[MINI_MAX_DIR_LIGHTS];
};

static inline float
miniLightClamp01(float v)
{
	return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

// n: unit normal; base: incoming vertex colour 0..1 (0 for non-prelit).
static inline void
miniLightVertex(const float n[3], const MiniLightState *ls,
                float surfAmbient, float surfDiffuse,
                const float base[3], float out[3])
{
	float r = base[0] + ls->ambR*surfAmbient;
	float g = base[1] + ls->ambG*surfAmbient;
	float b = base[2] + ls->ambB*surfAmbient;

	for(int i = 0; i < ls->numDir; i++){
		const MiniDirLight *l = &ls->dir[i];
		// direction *to* the light is -dir, matching the GL3 shader.
		float ndl = -(n[0]*l->dx + n[1]*l->dy + n[2]*l->dz);
		if(ndl > 0.0f){
			float d = ndl*surfDiffuse;
			r += d*l->r;
			g += d*l->g;
			b += d*l->b;
		}
	}

	out[0] = miniLightClamp01(r);
	out[1] = miniLightClamp01(g);
	out[2] = miniLightClamp01(b);
}
