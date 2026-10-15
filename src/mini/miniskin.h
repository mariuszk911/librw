#ifndef RW_MINI_MINISKIN_H
#define RW_MINI_MINISKIN_H

//
// CPU skinning math shared by the MINI backend and its host/68k unit test.
//
// Dependency-free (plain float only, no librw types) so tests/amigaos can
// include it directly and exercise the exact code production runs. The MINI
// backend has no vertex-shader path, so the per-vertex 4-weight blend is done
// on the CPU; these helpers are the parts of that math that can be unit-tested.
//
// References (vendor/librw/src):
//   base.cpp      Matrix::mult_        -- affine compose, dst = src1*src2
//   base.cpp      V3d::transformPoints -- p' = x*r + y*u + z*a + p
//   gl3skin.cpp   uploadSkinMatrices   -- matrix derivation order (LOCAL/WORLD)
//   mini/minipipe.cpp skinRenderCB     -- blend semantics (skip w==0 / b>=nBones)
//
// MiniMat mirrors the Matrix basis layout (right/up/at/pos) but drops the
// per-row flags/pad fields. Production never reads the flags of a composed
// skin matrix, so the compact form is sufficient.
//

struct MiniMat
{
	float r[3];	// right (Matrix::right)
	float u[3];	// up    (Matrix::up)
	float a[3];	// at    (Matrix::at)
	float p[3];	// pos   (Matrix::pos)
};

inline void
miniMatIdentity(MiniMat *m)
{
	m->r[0] = 1.0f; m->r[1] = 0.0f; m->r[2] = 0.0f;
	m->u[0] = 0.0f; m->u[1] = 1.0f; m->u[2] = 0.0f;
	m->a[0] = 0.0f; m->a[1] = 0.0f; m->a[2] = 1.0f;
	m->p[0] = 0.0f; m->p[1] = 0.0f; m->p[2] = 0.0f;
}

// dst = s1 * s2, i.e. a vector is transformed by s1 first, then by s2.
// Port of Matrix::mult_ (vendor/librw/src/base.cpp:562), using a temporary so
// dst may alias s1 or s2. No IDENTITY fast path: MiniMat has no flags, and the
// full multiply is numerically identical to Matrix::mult's short-circuit.
inline void
miniMatMult(MiniMat *dst, const MiniMat *s1, const MiniMat *s2)
{
	MiniMat t;

	t.r[0] = s1->r[0]*s2->r[0] + s1->r[1]*s2->u[0] + s1->r[2]*s2->a[0];
	t.r[1] = s1->r[0]*s2->r[1] + s1->r[1]*s2->u[1] + s1->r[2]*s2->a[1];
	t.r[2] = s1->r[0]*s2->r[2] + s1->r[1]*s2->u[2] + s1->r[2]*s2->a[2];

	t.u[0] = s1->u[0]*s2->r[0] + s1->u[1]*s2->u[0] + s1->u[2]*s2->a[0];
	t.u[1] = s1->u[0]*s2->r[1] + s1->u[1]*s2->u[1] + s1->u[2]*s2->a[1];
	t.u[2] = s1->u[0]*s2->r[2] + s1->u[1]*s2->u[2] + s1->u[2]*s2->a[2];

	t.a[0] = s1->a[0]*s2->r[0] + s1->a[1]*s2->u[0] + s1->a[2]*s2->a[0];
	t.a[1] = s1->a[0]*s2->r[1] + s1->a[1]*s2->u[1] + s1->a[2]*s2->a[1];
	t.a[2] = s1->a[0]*s2->r[2] + s1->a[1]*s2->u[2] + s1->a[2]*s2->a[2];

	t.p[0] = s1->p[0]*s2->r[0] + s1->p[1]*s2->u[0] + s1->p[2]*s2->a[0] + s2->p[0];
	t.p[1] = s1->p[0]*s2->r[1] + s1->p[1]*s2->u[1] + s1->p[2]*s2->a[1] + s2->p[1];
	t.p[2] = s1->p[0]*s2->r[2] + s1->p[1]*s2->u[2] + s1->p[2]*s2->a[2] + s2->p[2];

	*dst = t;
}

// out[i] = inv[i] * hier[i], the LOCALSPACEMATRICES case of
// uploadSkinMatrices (gl3skin.cpp:226 / minipipe.cpp:658).
inline void
miniSkinComposeLocal(MiniMat *out, const MiniMat *inv, const MiniMat *hier, int n)
{
	for(int i = 0; i < n; i++)
		miniMatMult(&out[i], &inv[i], &hier[i]);
}

// out[i] = inv[i] * (hier[i] * invLTM), the world-space case
// (gl3skin.cpp:232 / minipipe.cpp:663). invLTM is passed in already inverted:
// production keeps librw's Matrix::invert so the type-flag dispatch is
// preserved. In this row-major convention a vector is transformed by invLTM
// first, then hier[i], then inv[i].
inline void
miniSkinComposeWorld(MiniMat *out, const MiniMat *inv, const MiniMat *hier,
                     const MiniMat *invLTM, int n)
{
	for(int i = 0; i < n; i++){
		MiniMat tmp;
		miniMatMult(&tmp, &hier[i], invLTM);
		miniMatMult(&out[i], &inv[i], &tmp);
	}
}

// Per-vertex 4-weight blend over precomposed bone matrices. Mirrors
// mini/minipipe.cpp skinRenderCB exactly:
//   - a weight of exactly 0.0f is skipped (verbatim float compare),
//   - a bone index >= nBones is skipped,
//   - terms accumulate in w = 0..3 order with no renormalisation,
//   - the point uses the V3d::transformPoints formula (base.cpp:161).
// No valid bone (or nBones <= 0) leaves (0,0,0), not the base point.
inline void
miniSkinBlend(float out[3], const float base[3],
              const float *w4, const unsigned char *idx4,
              int nBones, const MiniMat *mats)
{
	float px = 0.0f, py = 0.0f, pz = 0.0f;
	for(int w = 0; w < 4; w++){
		float wt = w4[w];
		if(wt == 0.0f) continue;
		int b = idx4[w];
		if(b >= nBones) continue;
		const MiniMat *m = &mats[b];
		float qx = base[0]*m->r[0] + base[1]*m->u[0] + base[2]*m->a[0] + m->p[0];
		float qy = base[0]*m->r[1] + base[1]*m->u[1] + base[2]*m->a[1] + m->p[1];
		float qz = base[0]*m->r[2] + base[1]*m->u[2] + base[2]*m->a[2] + m->p[2];
		px += wt*qx; py += wt*qy; pz += wt*qz;
	}
	out[0] = px; out[1] = py; out[2] = pz;
}

#endif
