#include "rwogles2host.h"
#include <string.h>

#ifdef __GNUC__
#define RWOGLES2_WEAK __attribute__((weak))
#else
#define RWOGLES2_WEAK
#endif

static RwOgles2Options g_options = {
	0,  /* vsync */
	16, /* depthBits */
	0,  /* windowed */
	1,  /* matfx */
	1,  /* hwDxt1 */
	1,  /* batchIm2d */
};

extern "C" {

RWOGLES2_WEAK void rwogles2HostLog(const char *s) { (void)s; }
RWOGLES2_WEAK void rwogles2HostDelay(int ticks) { (void)ticks; }
RWOGLES2_WEAK FILE *rwogles2HostFopen(const char *name, const char *mode)
{
	return fopen(name, mode);
}
RWOGLES2_WEAK unsigned int rwogles2HostMicros(void) { return 0; }
RWOGLES2_WEAK int rwogles2HostGetModes(int *widths, int *heights,
                                       unsigned long *modeIDs, int maxModes)
{
	(void)widths; (void)heights; (void)modeIDs; (void)maxModes;
	return 0;
}
RWOGLES2_WEAK int rwogles2HostGetModeCandidates(int width, int height,
                                                unsigned long *modeIDs, int maxModes)
{
	(void)width; (void)height; (void)modeIDs; (void)maxModes;
	return 0;
}

RWOGLES2_WEAK void *rwogles2HostOpenFullscreen(int width, int height,
                                               const unsigned long *modeIDs, int numModeIDs)
{
	(void)width; (void)height; (void)modeIDs; (void)numModeIDs;
	return NULL;	/* the backend falls back to an ogles2-opened screen */
}
RWOGLES2_WEAK void rwogles2HostCloseFullscreen(void *window) { (void)window; }

void
rwogles2SetOptions(const RwOgles2Options *o)
{
	if(o == NULL){
		RwOgles2Options def = { 0, 16, 0, 1, 1, 1 };
		g_options = def;
		return;
	}
	g_options = *o;
}

const RwOgles2Options *
rwogles2GetOptions(void)
{
	return &g_options;
}

}
