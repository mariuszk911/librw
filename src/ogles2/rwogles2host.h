#ifndef RW_OGLES2_HOST_H
#define RW_OGLES2_HOST_H

/*
 * Host interface for the librw AmigaOS ogles2.library backend (RW_OGLES2).
 *
 * Mirrors rwminihost.h so the backend never references application symbols
 * directly. rwogles2host.cpp provides weak default definitions for standalone
 * librw builds; the AmigaOS host provides strong definitions and calls
 * rwogles2SetOptions().
 */

#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

void rwogles2HostLog(const char *s);
void rwogles2HostDelay(int ticks);
FILE *rwogles2HostFopen(const char *name, const char *mode);
unsigned int rwogles2HostMicros(void);

/* Fill widths/heights/modeIDs with 32-bit RTG display modes and return count. */
int rwogles2HostGetModes(int *widths, int *heights, unsigned long *modeIDs, int maxModes);

/* Fill modeIDs with all >=24-bit candidate modeIDs matching (width, height). */
int rwogles2HostGetModeCandidates(int width, int height, unsigned long *modeIDs, int maxModes);

typedef struct RwOgles2Options {
	int vsync;      /* OGLES2_CCT_VSYNC (default 0) */
	int depthBits;  /* OGLES2_CCT_DEPTH: 16 or 24 (default 16) */
	int windowed;   /* open on Workbench screen */
	int matfx;      /* single-pass MatFX ENVMAP reflection */
	int hwDxt1;     /* upload opaque DXT1 compressed (Phase 2) */
	int batchIm2d;  /* batch consecutive Im2D/Im3D draws (Phase 2) */
} RwOgles2Options;

void rwogles2SetOptions(const RwOgles2Options *o);
const RwOgles2Options *rwogles2GetOptions(void);

typedef struct RwOgles2Stats {
	unsigned int drawUs, skinUs, im2dUs, im3dUs;
	unsigned int meshes, skinMeshes, drawCalls, texBinds, stateChanges, chunks, verts;
	unsigned int maxTextureSize;
	unsigned int vertexBufferSize;
	unsigned int textureBufferSize;
	unsigned int vertexArrays;
} RwOgles2Stats;

void rwogles2StatsEnable(int on);
void rwogles2GetFrameStats(RwOgles2Stats *out);

/* Fullscreen backdrop Window * returned by OGLES2_CCT_PISTORM_GET_WINDOW. */
void *rwogles2GetWindowHandle(void);

#ifdef __cplusplus
}
#endif

#endif /* RW_OGLES2_HOST_H */
