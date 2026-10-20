#ifndef RW_MINI_HOST_H
#define RW_MINI_HOST_H

/*
 * Host interface for the librw AmigaOS MiniGL backend (RW_MINI).
 *
 * This header is the backend's single contact point with the application that
 * hosts it. librw must build and be optimised standalone, so the backend never
 * references application symbols: everything it needs from the host is declared
 * here. rwminihost.cpp provides weak default definitions, so a plain librw build
 * links with no host at all; an application that wants real logging, hardware
 * delays, its own file layer, or non-default feature toggles provides strong
 * definitions and (for the toggles) calls rwminiSetOptions().
 *
 * No application types appear here -- FILE is the C library's.
 */

#include <stdio.h>	/* FILE */

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------------
 * Platform services
 * ------------------------------------------------------------------------- */

/* Write one line to the host's boot log (the default drops it). */
void rwminiHostLog(const char *s);

/* Sleep for `ticks` scheduler ticks; used while a freshly opened screen settles
 * (the default does nothing). */
void rwminiHostDelay(int ticks);

/* Bring the MiniGL screen to the front (default: nothing); called before
 * retrying mglLockDisplay() on a screen that is not front yet. */
void rwminiHostFrontScreen(void);

/* Open a file for librw's engine. The default is the C library's fopen(); a
 * host whose volume needs case-correction/normalisation supplies its own. */
FILE *rwminiHostFopen(const char *name, const char *mode);

/* Monotonic microseconds for the per-pass render-stats timers. The default
 * returns 0 (no clock); it is read only while stats collection is enabled, so
 * the disabled path pays nothing. */
unsigned int rwminiHostMicros(void);

/* Fill widths/heights with system display modes (up to maxModes) and return
 * the count. The default reports none; the AmigaOS host queries the graphics
 * display database so the synthetic mode list reflects real screen modes. */
int rwminiHostGetModes(int *widths, int *heights, int maxModes);

/* ---------------------------------------------------------------------------
 * Feature options
 *
 * The backend's render-path switches. The host sets these once from its own
 * configuration before the device is opened; the defaults preserve the
 * backend's shipping behaviour. They are read through rwminiGetOptions() so the
 * hot paths never branch on a host symbol.
 * ------------------------------------------------------------------------- */

typedef struct RwMiniOptions {
	int vertexArrays;	/* client-array/indexed draws (glDrawElements) */
	int lockArrays;		/* glLockArrays around the mesh loop */
	int lockWin;		/* locked <=1024-vertex draw windows */
	int motionBlur;		/* front-buffer capture for CMBlur */
	int drawSort;		/* coalesce equal-key material ranges */
	int texUniq;		/* per-frame distinct-texture census (diagnostic) */
	int miniLight;		/* CPU per-vertex LIGHT shading */
	int matfx;		/* MatFX ENVMAP reflection pass */
	int windowed;		/* open on the Workbench screen */

	/* QPU fixed-function lighting (GL_LIGHTING + GL_NORMAL_ARRAY). Appended
	 * after the existing fields: the struct is copied by value through
	 * rwminiSetOptions(), so nothing before them may move. Each switch is
	 * independent so the CPU path stays the A/B baseline and a prelit step can
	 * be reverted without touching the non-prelit path.
	 *
	 * miniLightQpu: non-prelit LIGHT geometry, exact.
	 * miniLightQpuPrelit: additionally opaque non-MODULATE prelit geometry via
	 *     GL_COLOR_MATERIAL = GL_EMISSION (exact for alpha 255); requires
	 *     miniLightQpu.
	 * miniLightQpuPrelitModulate: the MODULATE prelit visual prototype (tinted
	 *     scratch base*matColor); requires miniLightQpuPrelit and is not
	 *     bit-exact because GL clamps after the material multiply while the CPU
	 *     path clamps the light sum before it. */
	int miniLightQpu;
	int miniLightQpuPrelit;
	int miniLightQpuPrelitModulate;
} RwMiniOptions;

/* Install the host's options (copied). Pass nil to restore the defaults. Must
 * be called before the device is opened. */
void rwminiSetOptions(const RwMiniOptions *o);

/* The options in effect (never nil). */
const RwMiniOptions *rwminiGetOptions(void);

/* ---------------------------------------------------------------------------
 * Render statistics
 *
 * The backend collects per-frame render numbers plus the static device caps;
 * the application pulls a snapshot with rwminiGetFrameStats() -- librw never
 * pushes to the application. Collection is off by default: enabling it makes
 * each timed pass read rwminiHostMicros(), so the application turns it on only
 * while profiling. Everything is a plain unsigned int (no bitfields) so the
 * layout is identical on the 68k target and the host.
 * ------------------------------------------------------------------------- */

typedef struct RwMiniStats {
	/* per-pass timing, microseconds, last published frame */
	unsigned int drawUs, skinUs, im2dUs, im3dUs;
	/* submission counts, items, last published frame */
	unsigned int meshes, skinMeshes, drawCalls, texBinds, stateChanges, chunks, verts;
	/* static capabilities (not per-frame) */
	unsigned int maxTextureSize;	/* texels */
	unsigned int vertexBufferSize;	/* vertices */
	unsigned int textureBufferSize;	/* texture-object slots */
	unsigned int vertexArrays;	/* 1 = client-array path, 0 = immediate */
} RwMiniStats;

/* Enable/disable collection (off by default). Enabling adds a clock read to
 * each timed pass, so call it only while profiling. Call before the device is
 * opened; the caps are filled at device init regardless. */
void rwminiStatsEnable(int on);

/* Copy the last published frame plus the static caps. The per-frame fields are
 * zero while collection is off and before the first frame is published. */
void rwminiGetFrameStats(RwMiniStats *out);

#ifdef __cplusplus
}
#endif

#endif /* RW_MINI_HOST_H */
