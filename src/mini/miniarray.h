#ifndef RW_MINI_MINIARRAY_H
#define RW_MINI_MINIARRAY_H

//
// Client-array submission policy shared by the MINI backend and its host/68k
// unit test (tests/amigaos/miniarray_test.cpp).
//
// Dependency-free (plain int / unsigned short only) so the test can include it
// directly and exercise the exact decision + arithmetic the production
// submission helpers use. The GL calls stay in mini.cpp/minipipe.cpp; only the
// parts that can be checked without a GPU live here.
//
// Why the policy exists:
//   - D2: only triangle primitives may use glDrawElements. Classic MiniGL drops
//     non-triangle modes and PiStorm3D's library raises GL_INVALID_OPERATION
//     for them (PiStorm3D/.../dev/include/extra.h:31-36), so LINES/POINTS stay
//     immediate.
//   - D7: arrays only pay off above a small size. A 4-vertex sprite costs more
//     in client-state/pointer setup than in 4 immediate glVertex calls, so tiny
//     draws keep the immediate path. Tune by editing the constants below.
//

// D7 starting point (vertices for non-indexed, indices for indexed). Refined by
// the T1.6 A/B; keep it a named constant so tuning is a one-line change.
#define MINI_ARRAY_MIN_VERTICES 8
#define MINI_ARRAY_MIN_INDICES  12

// drawIndexedChunks (minipipe.cpp) chunk bounds, shared so the Im2D/Im3D array
// path cannot drift from the world path: triangle lists use a
// trichain[MGL_MAXVERTS*4] (4096) scratch, so cap at 4092 (a multiple of 3);
// strips use MGL_MAXVERTS (1024) scratch and keep a 2-vertex seam overlap.
#define MINI_ARRAY_TRI_CHUNK   4092
#define MINI_ARRAY_STRIP_CHUNK 1024

// Should this draw go through the client-array path?
//   enabled    : the RwMiniOptions::vertexArrays toggle.
//   isTriangle : TRILIST/TRISTRIP/TRIFAN (see the enum mapping in mini.cpp).
//   count      : numIndices for indexed draws, numVertices otherwise.
//   indexed    : selects which threshold applies.
inline int
miniArrayEligible(int enabled, int isTriangle, int count, int indexed)
{
	if(!enabled || !isTriangle)
		return 0;
	return count >= (indexed ? MINI_ARRAY_MIN_INDICES : MINI_ARRAY_MIN_VERTICES);
}

// Can this primitive be submitted through the array path at this size? Fans
// are drawn as a single glDrawElements (drawIndexedChunks keeps vertex 0 as the
// centre), so a fan larger than the library's triangle scratch cannot be
// chunked and must stay immediate. Non-fans are unaffected.
inline int
miniArrayPrimFits(int isFan, int count)
{
	return !isFan || count <= MINI_ARRAY_TRI_CHUNK;
}

// PiStorm3D's array pipeline transforms vertices by ABSOLUTE index into a fixed
// scratch (mglChooseVertexBufferSize(32768), clipping from size/2), so the
// largest index must stay below 16384 — the world path enforces this with
// arrayGeometryFits() (minipipe.cpp). Im2D/Im3D callers are arbitrary, so the
// array path must reject oversize magnitudes rather than assume small indices.
#define MINI_ARRAY_MAX_INDEX 16383

// Are the indices safe for the absolute-index budget? `indices` is nil for a
// non-indexed draw, where miniSeqIndices materialises 0..count-1; for an
// indexed draw it is the caller's list and the maximum is measured directly.
inline int
miniArrayIndicesFit(const unsigned short *indices, int count)
{
	if(count <= 0)
		return 0;
	unsigned int hi = indices ? 0u : (unsigned int)(count - 1);
	if(indices){
		for(int i = 0; i < count; i++)
			if(indices[i] > hi)
				hi = indices[i];
	}
	return hi <= MINI_ARRAY_MAX_INDEX;
}

// Fill a sequential index list 0..n-1. Non-indexed triangle draws are submitted
// through the validated glDrawElements path (glDrawArrays is present in both
// MiniGL flavours but its strictness on PiStorm3D HW is unverified, per T1/D3),
// so the helper materialises the trivial index sequence into a scratch buffer.
// Returns n.
inline int
miniSeqIndices(unsigned short *out, int n)
{
	for(int i = 0; i < n; i++)
		out[i] = (unsigned short)i;
	return n;
}

// Number of triangle-list indices in the next chunk starting at `first`.
// Returns < 3 when the remainder cannot fill a triangle (caller stops).
inline int
miniTriChunkLen(int numIndex, int first)
{
	int cnt = numIndex - first;
	if(cnt > MINI_ARRAY_TRI_CHUNK)
		cnt = MINI_ARRAY_TRI_CHUNK;
	cnt -= cnt % 3;
	return cnt;
}

// Number of triangle-strip indices in the next chunk starting at `first`.
// Always >= 1 while first < numIndex; the caller advances by cnt-2 (seam).
inline int
miniStripChunkLen(int numIndex, int first)
{
	int cnt = numIndex - first;
	if(cnt > MINI_ARRAY_STRIP_CHUNK)
		cnt = MINI_ARRAY_STRIP_CHUNK;
	return cnt;
}

// Immediate-mode (glBegin/glEnd) submission chunk. The immediate vertex buffer
// is fixed at 256 entries, so triangle lists are chunked to 192 to leave room
// for clipping. A triangle strip needs the previous chunk's last two vertices
// re-submitted (a seam), or the triangles spanning each boundary are dropped;
// the caller advances via miniImmediateChunkNext. Returns 0 for a strip tail
// that cannot form a triangle, so the caller stops.
#define MINI_IMMEDIATE_CHUNK 192

inline int
miniImmediateChunkLen(int numIndex, int first, int isStrip)
{
	int cnt = numIndex - first;
	if(cnt > MINI_IMMEDIATE_CHUNK)
		cnt = MINI_IMMEDIATE_CHUNK;
	if(isStrip && cnt < 3)
		return 0;
	return cnt;
}

inline int
miniImmediateChunkNext(int first, int cnt, int isStrip)
{
	return first + (isStrip ? cnt - 2 : cnt);
}

// --- Depth-state mapping (mini.cpp setRenderState) -------------------------
// OpenGL (and therefore minigl.library) only updates the depth buffer while the
// depth test is enabled, so RW's "ZWRITE on, ZTEST off" state -- used by
// CRadar::DrawRadarMask to stamp a depth mask for the round radar cut-out --
// must keep GL_DEPTH_TEST enabled with an always-passing function, exactly as
// librw's gl3 backend does. This mirrors gl3device.cpp setDepthTest/setDepthWrite
// and is pure so it can be unit-tested without a GPU.
#define MINI_DEPTH_NONE   0	// GL_DEPTH_TEST off
#define MINI_DEPTH_LEQUAL 1	// GL_DEPTH_TEST on, GL_LEQUAL
#define MINI_DEPTH_ALWAYS 2	// GL_DEPTH_TEST on, GL_ALWAYS (write-only)

inline int
miniDepthMode(int ztest, int zwrite)
{
	if(ztest)
		return MINI_DEPTH_LEQUAL;
	if(zwrite)
		return MINI_DEPTH_ALWAYS;
	return MINI_DEPTH_NONE;
}

#endif
