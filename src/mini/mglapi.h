#ifndef RW_MINI_MGLAPI_H
#define RW_MINI_MGLAPI_H

/*
 * MiniGL API selection for the librw MINI backend.
 *
 * Two flavours are supported, chosen by the build's render platform:
 *
 *   RW_MINI_PISTORM3D defined:
 *     PiStorm3D shared minigl.library. The import library exports only
 *     MiniGLOpen, MiniGLClose and MiniGLDispatch, so every call goes through
 *     the MGLDispatchTable wrappers from <proto/minigl.h>.
 *
 *   RW_MINI_PISTORM3D not defined (classic):
 *     Classic MiniGL v1.2 raw API (Hyperion tree / Aminet minigl.library):
 *     the lowercase wrappers in <mgl/gl.h> call the GL and MGL entry points
 *     directly.
 *
 * Both provide the same lowercase names (glBegin, mglCreateContext,
 * mglGetWindowHandle, mglSwitchDisplay, ...), so the backend is written once.
 * Only the library lifecycle differs, hence mglApiOpen and mglApiClose.
 */

#if defined(RW_MINI_PISTORM3D)
#include <proto/minigl.h>
#define mglApiOpen()   MiniGLOpen()
#define mglApiClose()  MiniGLClose()
#define mglApiCreateContext(offx, offy, w, h) \
	((GLcontext)mglCreateContext((offx), (offy), (w), (h)))
#define mglApiCreateContextFromID(id, w, h) \
	((GLcontext)mglCreateContextFromID((id), (w), (h)))
#define mglApiChooseWindowMode(flag) mglChooseWindowMode((flag))
#else
#include <mgl/gl.h>
#define mglApiOpen()   MGLInit()
#define mglApiClose()  MGLTerm()
#define mglApiChooseWindowMode(flag) mglChooseWindowMode((flag))
/* Hyperion's mglCreateContext macro assigns a void* to the GLcontext
 * mini_CurrentContext without a cast, which is not valid C++; call the
 * underlying entry point and cast here instead. */
static __inline__ GLcontext
mglApiCreateContext(int offx, int offy, int w, int h)
{
	mini_CurrentContext = (GLcontext)MGLCreateContext(offx, offy, w, h);
	return mini_CurrentContext;
}
static __inline__ GLcontext
mglApiCreateContextFromID(GLint id, GLint *w, GLint *h)
{
	// Must install the new context as mini_CurrentContext: the static MiniGL
	// API's gl*/mgl* wrappers all read it, so forgetting this made every later
	// call operate on a NULL context (garbage state, first crash in texture
	// setup).
	mini_CurrentContext = (GLcontext)MGLCreateContextFromID(id, w, h);
	return mini_CurrentContext;
}
#endif

#endif /* RW_MINI_MGLAPI_H */
