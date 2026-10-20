/*
 * Default host interface for the librw MINI backend (see rwminihost.h).
 *
 * The platform services are weak definitions so a standalone librw build links
 * with no application; a host that provides strong rwminiHost* definitions (an
 * extern "C" definition of the same name) overrides them. The options store is
 * owned here and configured through rwminiSetOptions().
 */

#include "rwminihost.h"

#include <string.h>	/* memset for the zeroed stats default */

#if defined(__GNUC__)
#define RWMINI_WEAK __attribute__((weak))
#else
#define RWMINI_WEAK
#endif

extern "C" {

/* The default log sink drops the line: the library must not assume a log. */
RWMINI_WEAK void
rwminiHostLog(const char *s)
{
	(void)s;
}

/* No-op delay/flush: harmless on a host without the AmigaOS scheduler calls. */
RWMINI_WEAK void
rwminiHostDelay(int ticks)
{
	(void)ticks;
}

RWMINI_WEAK void
rwminiHostFrontScreen(void)
{
}

/* The neutral default is the C library's open, so file loading works without a
 * host override. */
RWMINI_WEAK FILE *
rwminiHostFopen(const char *name, const char *mode)
{
	return fopen(name, mode);
}

/* No host clock: harmless because it is only read while stats collection is
 * enabled, and a zero delta merely reports no measured time. */
RWMINI_WEAK unsigned int
rwminiHostMicros(void)
{
	return 0u;
}

RWMINI_WEAK int
rwminiHostGetModes(int *widths, int *heights, int maxModes)
{
	(void)widths;
	(void)heights;
	(void)maxModes;
	return 0;
}

/* Without the MINI backend (or before rwminiStatsEnable) the stats query
 * returns a zeroed snapshot with zero caps. */
RWMINI_WEAK void
rwminiStatsEnable(int on)
{
	(void)on;
}

RWMINI_WEAK void
rwminiGetFrameStats(RwMiniStats *out)
{
	memset(out, 0, sizeof(*out));
}

} /* extern "C" */

/*
 * Defaults preserve the shipping behaviour. minigl.library 29.x implements the
 * indexed array pipeline, so the client-array path is on by default.
 */
static const RwMiniOptions miniOptionDefaults = {
	1,	/* vertexArrays */
	1,	/* lockArrays */
	1,	/* lockWin */
	0,	/* motionBlur */
	1,	/* drawSort */
	0,	/* texUniq */
	1,	/* miniLight */
	1,	/* matfx */
	0,	/* windowed */
	0,	/* miniLightQpu */
	0,	/* miniLightQpuPrelit */
	0,	/* miniLightQpuPrelitModulate */
};

static RwMiniOptions miniOptions = miniOptionDefaults;

extern "C" void
rwminiSetOptions(const RwMiniOptions *o)
{
	miniOptions = o ? *o : miniOptionDefaults;
}

extern "C" const RwMiniOptions *
rwminiGetOptions(void)
{
	return &miniOptions;
}
