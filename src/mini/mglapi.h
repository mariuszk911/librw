#ifndef RW_MINI_MGLAPI_H
#define RW_MINI_MGLAPI_H

/*
 * MiniGL API for the librw MINI backend.
 *
 * The backend targets the PiStorm3D shared minigl.library 29.x SDK. The import
 * library exports only MiniGLOpen, MiniGLClose and MiniGLDispatch, so every
 * call goes through the MGLDispatchTable wrappers from <proto/minigl.h>.
 *
 * The wrappers provide the lowercase names (glBegin, mglCreateContext,
 * mglGetWindowHandle, mglSwitchDisplay, ...), so the backend is written once.
 * Only the library lifecycle differs, hence mglApiOpen and mglApiClose.
 */

#include <proto/minigl.h>
#define mglApiOpen()   MiniGLOpen()
#define mglApiClose()  MiniGLClose()
#define mglApiCreateContext(offx, offy, w, h) \
	((GLcontext)mglCreateContext((offx), (offy), (w), (h)))
#define mglApiCreateContextFromWindow(win) \
	((GLcontext)mglCreateContextFromWindow((struct Window *)(win)))
#define mglApiChooseWindowMode(flag) mglChooseWindowMode((flag))

#endif /* RW_MINI_MGLAPI_H */
