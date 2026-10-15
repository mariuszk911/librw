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
} RwMiniOptions;

/* Install the host's options (copied). Pass nil to restore the defaults. Must
 * be called before the device is opened. */
void rwminiSetOptions(const RwMiniOptions *o);

/* The options in effect (never nil). */
const RwMiniOptions *rwminiGetOptions(void);

#ifdef __cplusplus
}
#endif

#endif /* RW_MINI_HOST_H */
