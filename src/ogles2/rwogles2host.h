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

/* Open a fullscreen screen of width x height (trying modeIDs in order) with a
 * borderless backdrop window covering it; return the window (struct Window *)
 * or NULL. The backend renders into it with OGLES2_CCT_WINDOW. */
void *rwogles2HostOpenFullscreen(int width, int height,
                                 const unsigned long *modeIDs, int numModeIDs);
/* Close a window returned by rwogles2HostOpenFullscreen() and its screen. */
void rwogles2HostCloseFullscreen(void *window);

typedef struct RwOgles2Options {
	int vsync;      /* OGLES2_CCT_VSYNC at context creation (default 0);
	                 * rwogles2SetVsync() changes it at run time */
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

/* Texture accounting (always on, a few integer increments per texture). */
typedef struct RwOgles2TexStats {
	unsigned int live, created, destroyed;	/* GL texture objects */
	unsigned int uploads;			/* glTexImage2D / glCompressedTexImage2D calls */
	unsigned int uploadBytes;		/* bytes handed to those calls, wraps at 4 GB */
	unsigned int glErrors;			/* uploads followed by a GL error */
	unsigned int lastGlError;		/* GL error code of the last such upload */
} RwOgles2TexStats;
void rwogles2GetTexStats(RwOgles2TexStats *out);

/* Geometry instancing counters (always on). badIdx = meshes whose largest
 * index is past the vertex count, layoutChanged = re-instances whose vertex
 * layout differs from the previous instance of the same VBO. */
typedef struct RwOgles2GeoStats {
	unsigned int instanced, reinstanced, layoutChanged, badIdx;
} RwOgles2GeoStats;
void rwogles2GetGeoStats(RwOgles2GeoStats *out);

void rwogles2StatsEnable(int on);
void rwogles2GetFrameStats(RwOgles2Stats *out);

/* Wait for the vertical blank in aglSwapBuffers() or not. Applies to the live
 * context at once (OGLES2_CCT_VSYNC via aglSetParams2) and is remembered for any
 * context created later. Cheap to call every frame: an unchanged value is a
 * no-op. */
void rwogles2SetVsync(int on);

/* Fullscreen backdrop Window * returned by OGLES2_CCT_PISTORM_GET_WINDOW. */
void *rwogles2GetWindowHandle(void);

/* Bracket an engine restart for a video-mode change: while on, the device
 * keeps its GL context (and ogles2.library) across DEVICETERM/DEVICECLOSE and
 * the next context shares its objects, so textures and buffers that outlive
 * the restart stay valid. Turn it off after the restart, failed or not. */
void rwogles2SetModeSwitch(int on);

#ifdef __cplusplus
}
#endif

#endif /* RW_OGLES2_HOST_H */
