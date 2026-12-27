#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "mglapi.h"

#include "rwmini.h"
#include "minidecode.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace mini {

int32 nativeRasterOffset;

static uint32
getLevelSize(Raster *raster, int32 level)
{
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	int w = raster->width;
	int h = raster->height;
	int s = raster->stride;
	for(int i = 0; i < level; i++){
		if(w > 1){ w /= 2; s /= 2; }
		if(h > 1) h /= 2;
	}
	return s*h;
}

// ---------------------------------------------------------------------------
// Raster creation
// ---------------------------------------------------------------------------

static Raster*
rasterCreateTexture(Raster *raster)
{
	if(raster->format & (Raster::PAL4 | Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
		ras->format = GL_RGBA;
		ras->type = GL_UNSIGNED_BYTE;
		ras->bpp = 4;
		ras->hasAlpha = 1;
		raster->depth = 32;
		break;
	case Raster::C888:
	default:
		ras->format = GL_RGB;
		ras->type = GL_UNSIGNED_BYTE;
		ras->bpp = 3;
		ras->hasAlpha = 0;
		raster->depth = 24;
		break;
	}
	raster->stride = raster->width*ras->bpp;
	ras->numLevels = 1;
	ras->autogenMipmap = 0;

	glGenTextures(1, &ras->texid);
	glBindTexture(GL_TEXTURE_2D, ras->texid);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
	// A Raster::TEXTURE is always defined by the real glTexImage2D with pixel data
	// in rasterUnlock() (Raster::setFromImage -> rasterFromImage), so issuing a
	// sized glTexImage2D(..., nil) here would be a second, redundant definition
	// of the same storage -- and it was the dominant cost of texture creation on
	// PiStorm3D (a plain nil allocation that scaled with area).
	//
	// Every OTHER type routed here (notably Raster::CAMERATEXTURE, used by
	// src/renderer/ShadowCamera.cpp and src/renderer/MBlur.cpp) is never
	// rasterUnlock()ed and MINI has no render-to-texture, so that nil allocation
	// is their only storage definition -- keep it, or they sample an incomplete
	// texture. Only skip it for the TEXTURE path.
	if(raster->type != Raster::TEXTURE){
		glTexImage2D(GL_TEXTURE_2D, 0, ras->format, raster->width, raster->height,
		             0, ras->format, ras->type, nil);
		ras->hasStorage = 1;
	}
	// Do not leave MiniGL bound to the texture just created while the RW mirror
	// still points at whatever was current before it.
	restoreTextureBinding();

	ras->filterMode = 0;
	ras->addressU = 0;
	ras->addressV = 0;

	return raster;
}

static Raster*
rasterCreateCamera(Raster *raster)
{
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	raster->format = Raster::C8888;
	ras->format = GL_RGBA;
	ras->type = GL_UNSIGNED_BYTE;
	ras->bpp = 4;
	ras->hasAlpha = 0;
	ras->numLevels = 1;
	ras->autogenMipmap = 0;
	ras->texid = 0;
	ras->hasStorage = 0;
	return raster;
}

Raster*
rasterCreate(Raster *raster)
{
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	ras->texid = 0;
	ras->hasAlpha = 0;
	ras->hasSmoothAlpha = 0;
	ras->hasStorage = 0;
	ras->numLevels = 1;
	ras->autogenMipmap = 0;

	if(raster->width == 0 || raster->height == 0){
		raster->flags |= Raster::DONTALLOCATE;
		raster->stride = 0;
		goto ret;
	}
	if(raster->flags & Raster::DONTALLOCATE)
		goto ret;

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		rasterCreateTexture(raster);
		break;
	case Raster::ZBUFFER:
		rasterCreateCamera(raster);
		break;
	case Raster::CAMERA:
		rasterCreateCamera(raster);
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

ret:
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	raster->originalPixels = raster->pixels;
	return raster;
}

// ---------------------------------------------------------------------------
// Raster lock / unlock
// ---------------------------------------------------------------------------

uint8*
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
	uint8 *px;
	uint32 allocSz;

	for(int i = 0; i < level; i++){
		if(raster->width > 1){ raster->width /= 2; raster->stride /= 2; }
		if(raster->height > 1) raster->height /= 2;
	}

	allocSz = getLevelSize(raster, level);
	px = (uint8*)rwMalloc(allocSz, MEMDUR_EVENT | ID_DRIVER);
	assert(raster->pixels == nil);
	raster->pixels = px;

	// MiniGL has no glGetTexImage, so we cannot fetch texture contents back
	// into CPU memory; LOCKREAD falls back to an uninitialized buffer (the
	// caller must not rely on it for textures).
	raster->privateFlags = lockMode;
	return px;
}

void
rasterUnlock(Raster *raster, int32 level)
{
	MiniRaster *ras = GETMINIRASTEREXT(raster);
	assert(raster->pixels);

	if((raster->privateFlags & Raster::LOCKWRITE) &&
	   (raster->type == Raster::NORMAL || raster->type == Raster::TEXTURE ||
	    raster->type == Raster::CAMERATEXTURE) &&
	   ras->texid != 0){
		glBindTexture(GL_TEXTURE_2D, ras->texid);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		glTexImage2D(GL_TEXTURE_2D, level, ras->format,
		             raster->width, raster->height,
		             0, ras->format, ras->type, raster->pixels);
		ras->hasStorage = 1;
		// Re-apply the default texture parameters *after* the data upload.
		// rasterCreateTexture no longer allocates storage, so this upload is the
		// first storage-defining glTexImage2D and MiniGL resets the parameter
		// state to its defaults. setTexture() (mini.cpp) only re-sets params when
		// the rwt filter differs from the cached ras->filterMode, and the cache
		// starts at 0/NAFILTER, so textures with filter 0 would keep MiniGL's
		// default minification and look pixelated. Re-asserting the create-time
		// defaults here (and resetting the cache so a non-zero filter set later
		// by setTexture still takes effect) restores the pre-optimisation state.
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
		ras->filterMode = 0;
		ras->addressU = 0;
		ras->addressV = 0;
		// The upload bound this texture (and MiniGL resets its parameter state
		// on the storage-defining glTexImage2D). Restore whatever the RW render
		// state says is bound instead of unbinding to 0, which left
		// currentTextureRaster/appliedTex2D claiming a texture MiniGL no longer
		// had bound. A draw after a streaming upload could then sample stale or
		// unbound state.
		restoreTextureBinding();
	}

	rwFree(raster->pixels);
	raster->pixels = nil;
	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->pixels = raster->originalPixels;
	raster->privateFlags = 0;
}

int32
rasterNumLevels(Raster *raster)
{
	return GETMINIRASTEREXT(raster)->numLevels;
}

// ---------------------------------------------------------------------------
// Image <-> raster
// ---------------------------------------------------------------------------

bool32
imageFindRasterFormat(Image *img, int32 type,
	int32 *pWidth, int32 *pHeight, int32 *pDepth, int32 *pFormat)
{
	int32 width, height, depth, format;
	int imgHasAlpha, imgHasSmooth;

	width = img->width;
	height = img->height;
	depth = img->depth;

	// Same implementation rasterFromImage() uses for ras->hasAlpha, so the
	// raster format and the blending flags can never disagree about alpha.
	miniImageAlphaFlags(img->pixels, img->width, img->height, img->bpp,
	                    img->stride, img->depth, img->palette,
	                    &imgHasAlpha, &imgHasSmooth);
	(void)imgHasSmooth;

	if(depth <= 8)
		depth = 32;

	switch(depth){
	case 32:
		if(imgHasAlpha)
			format = Raster::C8888;
		else{
			format = Raster::C888;
			depth = 24;
		}
		break;
	case 24:
		format = Raster::C888;
		break;
	case 16:
		// MiniGL has no GL_UNSIGNED_SHORT_5_5_5_1, so upconvert 16-bit images
		// to 32-bit RGBA (converted in rasterFromImage).
		format = Raster::C8888;
		depth = 32;
		break;
	case 8:
	case 4:
	default:
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	format |= type;

	*pWidth = width;
	*pHeight = height;
	*pDepth = depth;
	*pFormat = format;
	return 1;
}

bool32
rasterFromImage(Raster *raster, Image *image)
{
	if((raster->type & 0xF) != Raster::TEXTURE)
		return 0;

	void (*conv)(uint8 *out, uint8 *in) = nil;

	Image *truecolimg = nil;
	if(image->depth <= 8){
		truecolimg = Image::create(image->width, image->height, image->depth);
		truecolimg->pixels = image->pixels;
		truecolimg->stride = image->stride;
		truecolimg->palette = image->palette;
		truecolimg->unpalettize();
		image = truecolimg;
	}

	MiniRaster *ras = GETMINIRASTEREXT(raster);
	int32 format = raster->format & 0xF00;
	switch(image->depth){
	case 32:
		if(format == Raster::C8888)
			conv = conv_RGBA8888_from_RGBA8888;
		else if(format == Raster::C888)
			conv = conv_RGB888_from_RGB888;
		else
			goto err;
		break;
	case 24:
		if(format == Raster::C8888)
			conv = conv_RGBA8888_from_RGB888;
		else if(format == Raster::C888)
			conv = conv_RGB888_from_RGB888;
		else
			goto err;
		break;
	case 16:
		if(format == Raster::C8888)
			conv = conv_RGBA8888_from_ARGB1555;
		else
			goto err;
		break;
	default:
	err:
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	int hasAlpha, hasSmoothAlpha;
	miniImageAlphaFlags(image->pixels, image->width, image->height,
	                    image->bpp, image->stride, image->depth,
	                    image->palette, &hasAlpha, &hasSmoothAlpha);
	ras->hasAlpha = hasAlpha != 0;
	ras->hasSmoothAlpha = hasSmoothAlpha != 0;

	bool unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		unlock = true;
	}

	// minigl.library uses a top-left texture origin (unlike desktop OpenGL), so
	// the image is copied top-down with no flip.
	//
	// For the format pairs whose conv() is a plain byte copy the per-pixel
	// function-pointer call is pure overhead: RGBA8888->RGBA8888 and
	// RGB888->RGB888 become one memcpy per row, opaque 32-bit -> C888 is a
	// 3-byte pack (no alpha byte written) and RGB888 -> RGBA8888 adds 0xFF.
	// Everything else (16-bit sources) keeps the generic conv loop.
	uint8 *pixels = raster->pixels;
	assert(pixels);
	if(image->bpp == ras->bpp &&
	   (conv == conv_RGBA8888_from_RGBA8888 || conv == conv_RGB888_from_RGB888)){
		for(int y = 0; y < image->height; y++){
			uint8 *src = image->pixels + y*image->stride;
			if(image->bpp == 4)
				miniCopyRGBA8888Row(pixels, src, image->width);
			else
				miniCopyRGB888Row(pixels, src, image->width);
			pixels += raster->stride;
		}
	}else if(conv == conv_RGB888_from_RGB888 && image->bpp == 4 && ras->bpp == 3){
		for(int y = 0; y < image->height; y++){
			miniPackRGB888fromRGBA8888Row(pixels,
				image->pixels + y*image->stride, image->width);
			pixels += raster->stride;
		}
	}else if(conv == conv_RGBA8888_from_RGB888 && image->bpp == 3 && ras->bpp == 4){
		for(int y = 0; y < image->height; y++){
			miniExpandRGBA8888fromRGB888Row(pixels,
				image->pixels + y*image->stride, image->width);
			pixels += raster->stride;
		}
	}else{
		for(int y = 0; y < image->height; y++){
			uint8 *imgrow = image->pixels + y*image->stride;
			uint8 *rasrow = pixels;
			for(int x = 0; x < image->width; x++){
				conv(rasrow, imgrow);
				imgrow += image->bpp;
				rasrow += ras->bpp;
			}
			pixels += raster->stride;
		}
	}
	if(unlock)
		raster->unlock(0);

	if(truecolimg)
		truecolimg->destroy();

	return 1;
}

Image*
rasterToImage(Raster *raster)
{
	int32 depth;
	Image *image;
	void (*conv)(uint8 *out, uint8 *in) = nil;

	bool unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKREAD);
		unlock = true;
	}

	MiniRaster *ras = GETMINIRASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
		depth = 32;
		conv = conv_RGBA8888_from_RGBA8888;
		break;
	case Raster::C888:
		depth = 24;
		conv = conv_RGB888_from_RGB888;
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	image = Image::create(raster->width, raster->height, depth);
	image->allocate();

	uint8 *imgpixels = image->pixels + (image->height-1)*image->stride;
	uint8 *pixels = raster->pixels;
	for(int y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(int x = 0; x < image->width; x++){
			conv(imgrow, rasrow);
			imgrow += image->bpp;
			rasrow += ras->bpp;
		}
		imgpixels -= image->stride;
		pixels += raster->stride;
	}

	if(unlock)
		raster->unlock(0);

	return image;
}

// ---------------------------------------------------------------------------
// Native raster plugin
// ---------------------------------------------------------------------------

static void*
createNativeRaster(void *object, int32 offset, int32)
{
	MiniRaster *ras = PLUGINOFFSET(MiniRaster, object, offset);
	ras->format = 0;
	ras->type = 0;
	ras->bpp = 0;
	ras->texid = 0;
	ras->hasAlpha = 0;
	ras->hasSmoothAlpha = 0;
	ras->hasStorage = 0;
	ras->autogenMipmap = 0;
	ras->numLevels = 1;
	ras->filterMode = 0;
	ras->addressU = 0;
	ras->addressV = 0;
	return object;
}

static void*
destroyNativeRaster(void *object, int32 offset, int32)
{
	Raster *raster = (Raster*)object;
	MiniRaster *ras = PLUGINOFFSET(MiniRaster, object, offset);
	// Drop the render-state mirror before the raster (and its GL name) goes
	// away; otherwise a later upload/copy refresh would dereference it. Mirrors
	// gl3raster.cpp's evictRaster call in destroyNativeRaster.
	evictTextureBinding(raster);
	if(ras->texid){
		glDeleteTextures(1, &ras->texid);
		ras->texid = 0;
	}
	ras->hasStorage = 0;
	return object;
}

static void*
copyNativeRaster(void *dst, void *src, int32 offset, int32)
{
	MiniRaster *d = PLUGINOFFSET(MiniRaster, dst, offset);
	MiniRaster *s = PLUGINOFFSET(MiniRaster, src, offset);
	d->texid = 0;
	d->hasStorage = 0;
	d->hasAlpha = s->hasAlpha;
	d->hasSmoothAlpha = s->hasSmoothAlpha;
	return dst;
}

void
registerNativeRaster(void)
{
	nativeRasterOffset = Raster::registerPlugin(sizeof(MiniRaster),
	                                            ID_RASTERMINI,
	                                            createNativeRaster,
	                                            destroyNativeRaster,
	                                            copyNativeRaster);
}

// ---------------------------------------------------------------------------
// Native texture streaming (MINI platform).
//
// GTA III/VC TXDs store each texture as a D3D8-native blob (platform 8/9).
// The engine's native-texture hack reads it here and then calls
// Raster::convertTexToCurrentPlatform on the result, so the raster we build
// must be a normal MINI raster.
//
// The blob layout (see d3d/d3d8.cpp readNativeTexture):
//   platform u32, filterAddressing u32, name[32], mask[32],
//   format u32, hasAlpha i32, width u16, height u16,
//   depth u8, numLevels u8, type u8, compression u8,
//   [palette 4*32 if PAL4 | 4*256 if PAL8],
//   per level: size u32, data[size]
// compression: 0 = raw, 1/2 = DXT1/2, 3/4 = DXT3/4, 5 = DXT5.
// Texels are stored in the D3D byte order: 32-bit BGRA, 24-bit BGR,
// 16-bit ARGB1555 (little-endian), palettes RGBA8888.
// ---------------------------------------------------------------------------

// Halve an RGBA image (box filter) until it fits maxSize. A small reported
// GL_MAX_TEXTURE_SIZE would otherwise fail the upload of 512x512 TXD textures
// and leave an undefined texture bound.
static void
downscaleToFit(Image **pimg, int32 maxSize)
{
	Image *src = *pimg;
	while(src != nil && (src->width > maxSize || src->height > maxSize)){
		int32 w = src->width, h = src->height;
		int32 nw = w > 1 ? w/2 : 1;
		int32 nh = h > 1 ? h/2 : 1;
		Image *dst = Image::create(nw, nh, 32);
		if(dst == nil)
			return;
		dst->allocate();
		miniHalveRGBA(src->pixels, w, h, dst->pixels);
		src->destroy();
		src = dst;
	}
	*pimg = src;
}

Texture*
readNativeTexture(Stream *stream)
{
	uint32 platform;
	Texture *tex;
	Raster *raster;
	Image *img;
	uint32 format;
	int32 width, height, depth, numLevels, compression, i;
	int32 pallength;
	int32 w, h, d, f;
	uint8 palette[256*4];
	uint8 *data;
	uint32 baseSize = 0;

	if(!findChunk(stream, ID_STRUCT, nil, nil)){
		RWERROR((ERR_CHUNK, "STRUCT"));
		return nil;
	}
	platform = stream->readU32();
	if(platform != PLATFORM_D3D8 && platform != PLATFORM_D3D9){
		RWERROR((ERR_PLATFORM, platform));
		return nil;
	}

	tex = Texture::create(nil);
	if(tex == nil)
		return nil;

	// Texture
	tex->filterAddressing = stream->readU32();
	stream->read8(tex->name, 32);
	stream->read8(tex->mask, 32);

	// Raster
	format = stream->readU32();
	int32 hdrAlpha = stream->readI32();	// the TXD's own alpha flag
	width = stream->readU16();
	height = stream->readU16();
	depth = stream->readU8();
	numLevels = stream->readU8();
	stream->readU8();		// type
	compression = stream->readU8();

	// Palette (RGBA8888). PAL4 blobs carry 32 entries in the native format.
	pallength = 0;
	if(format & Raster::PAL4)
		pallength = 32;
	else if(format & Raster::PAL8)
		pallength = 256;
	if(pallength)
		stream->read8(palette, 4*pallength);

	// Read the base level only; skip the mip chain (mipmapping is off).
	// Memory streams expose the base level in place (StreamMemory::getData), so
	// the whole texture does not have to be copied into a temporary first; the
	// decoders below consume it synchronously, before the stream moves on.
	data = nil;
	uint8 *zeroCopy = nil;
	for(i = 0; i < numLevels; i++){
		uint32 size = stream->readU32();
		if(i == 0){
			baseSize = size;
			zeroCopy = stream->getData(size);
			if(zeroCopy != nil){
				data = zeroCopy;
				stream->seek(size);
			}else{
				data = rwNewT(uint8, size ? size : 1, MEMDUR_EVENT);
				if(data == nil){
					tex->destroy();
					return nil;
				}
				stream->read8(data, size);
			}
		}else
			stream->seek(size);
	}
	if(data == nil){
		tex->destroy();
		return nil;
	}

	// The decoders below read a byte count derived from the declared dimensions,
	// not from baseSize, so reject a level that cannot hold its own pixels -- a
	// malformed/truncated TXD would otherwise read past the buffer. DXT also
	// needs both dimensions to be multiples of 4 or the 4x4 blocks overrun.
	{
		uint64 need;
		if(compression >= 1 && compression <= 5){
			if((width & 3) || (height & 3)){
				miniLog("mini: tex %dx%d not DXT-aligned, ignoring",
				        (int)width, (int)height);
				tex->destroy();
				return nil;
			}
			// DXT1/2 carry 8 bytes per 4x4 block, DXT3/4/5 carry 16.
			need = ((compression == 1 || compression == 2) ? (uint64)1 : (uint64)2) *
			       (uint64)width * (uint64)height / 2;
		}else if(pallength){
			need = (format & Raster::PAL4) ? (uint64)width * (uint64)height / 2
			                               : (uint64)width * (uint64)height;
		}else{
			need = (uint64)width * (uint64)height * (uint64)depth / 8;
		}
		if((uint64)baseSize < need){
			miniLog("mini: tex %dx%d level %u bytes < %u needed, ignoring",
			        (int)width, (int)height, (unsigned)baseSize, (unsigned)need);
			tex->destroy();
			return nil;
		}
	}

	// Hardware DXT (GL_EXT_texture_compression_s3tc): the
	// blocks go to glCompressedTexImage2D as the TXD stores them -- no CPU decode,
	// no RGBA8 copy, 0.5 (DXT1) or 1 byte per texel. DXT2 and DXT4 are uploaded
	// as DXT3 and DXT5, as the CPU path below decodes them. Raster format and
	// alpha flags as in the fused path.
	if(compression >= 1 && compression <= 5 && miniCaps.s3tc && rwminiGetOptions()->hwDxt &&
	   (miniCaps.maxTextureSize <= 0 ||
	    (width <= miniCaps.maxTextureSize && height <= miniCaps.maxTextureSize))){
		int dxt = compression == 2 ? 3 : (compression == 4 ? 5 : compression);
		int any, smooth;
		miniDXTAlphaFlags(dxt, data, width, height, &any, &smooth);
		if(dxt == 1 && !hdrAlpha){
			any = 0;
			smooth = 0;
		}
		GLenum glfmt = dxt == 5 ? GL_COMPRESSED_RGBA_S3TC_DXT5_EXT :
		               dxt == 3 ? GL_COMPRESSED_RGBA_S3TC_DXT3_EXT :
		               any ? GL_COMPRESSED_RGBA_S3TC_DXT1_EXT : GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
		uint32 size = (uint32)(dxt == 1 ? 8 : 16) * (uint32)(width/4) * (uint32)(height/4);
		int d = any ? 32 : 24;
		int f = (any ? Raster::C8888 : Raster::C888) | Raster::TEXTURE;
		raster = Raster::create(width, height, d, f);
		if(raster != nil){
			MiniRaster *ras = GETMINIRASTEREXT(raster);
			ras->hasAlpha = any;
			ras->hasSmoothAlpha = smooth;
			glBindTexture(GL_TEXTURE_2D, ras->texid);
			glCompressedTexImage2D(GL_TEXTURE_2D, 0, glfmt, width, height, 0,
			                       (GLsizei)size, data);
			{
				static int saidError;
				GLenum err = glGetError();
				if(err != GL_NO_ERROR && !saidError++)
					miniLog("mini: glCompressedTexImage2D %dx%d DXT%d: GL error 0x%x",
					        (int)width, (int)height, dxt, (unsigned)err);
			}
			ras->hasStorage = 1;
			// The parameters rasterUnlock re-applies after a storage-defining upload.
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
			ras->filterMode = 0;
			ras->addressU = 0;
			ras->addressV = 0;
			restoreTextureBinding();
		}
		if(data != zeroCopy)
			rwFree(data);
		if(raster == nil){
			tex->destroy();
			return nil;
		}
		tex->raster = raster;
		return tex;
	}

	// Fused DXT1/DXT3 path (99.9% of the stock assets): pick C888/C8888 from
	// the block alpha probe, decode straight into the raster staging buffer and
	// skip the 32-bit Image, the two alpha scans and rasterFromImage entirely.
	// Oversized textures keep the legacy Image + downscaleToFit path; comp 2/4
	// (premultiplied) and DXT5 also stay on the legacy path.
	if((compression == 1 || compression == 3) &&
	   (miniCaps.maxTextureSize <= 0 ||
	    (width <= miniCaps.maxTextureSize && height <= miniCaps.maxTextureSize))){
		int any, smooth;
		miniDXTAlphaFlags(compression, data, width, height, &any, &smooth);
		// DXT1's three-colour mode gives index 3 transparent black, but
		// encoders also use it for opaque black: the TXD's hasAlpha flag
		// decides, as in librw's D3D loader. Without it the texture is
		// opaque and those texels black (the 24-bit decode drops alpha).
		if(compression == 1 && !hdrAlpha){
			any = 0;
			smooth = 0;
		}
		int d = any ? 32 : 24;
		int f = (any ? Raster::C8888 : Raster::C888) | Raster::TEXTURE;
		raster = Raster::create(width, height, d, f);
		if(raster != nil){
			MiniRaster *ras = GETMINIRASTEREXT(raster);
			ras->hasAlpha = any;
			ras->hasSmoothAlpha = smooth;
			uint8 *pixels = raster->lock(0,
				Raster::LOCKWRITE|Raster::LOCKNOFETCH);
			if(pixels != nil){
				if(compression == 1)
					miniDecompressDXT1To(pixels, raster->stride, d/8,
					                     width, height, data);
				else
					miniDecompressDXT3To(pixels, raster->stride, d/8,
					                     width, height, data);
				raster->unlock(0);
			}else{
				raster->destroy();
				raster = nil;
			}
		}
		if(data != zeroCopy)
			rwFree(data);
		if(raster == nil){
			tex->destroy();
			return nil;
		}
		tex->raster = raster;
		return tex;
	}

	// Decode the base level into a 32-bit RGBA Image. The shared
	// rasterFromImage() path then converts and flips (it reads the Image
	// bottom-up, which matches D3D's top-down storage).
	img = nil;
	if(compression == 1 || compression == 2 ||
	   compression == 3 || compression == 4 || compression == 5){
		int32 dxt = compression;
		if(dxt == 2) dxt = 3;	// DXT2 == DXT3 with premultiplied alpha
		if(dxt == 4) dxt = 5;	// DXT4 == DXT5 with premultiplied alpha
		img = Image::create(width, height, 32);
		if(img){
			img->allocate();
			img->setPixelsDXT(dxt, data);
		}
	}else if(pallength){
		// Expand PAL4 to one index byte per pixel, then unpalettize to RGBA.
		Image *pal = Image::create(width, height, 8);
		if(pal){
			pal->allocate();
			if(format & Raster::PAL4)
				miniExpandPal4(pal->pixels, width, data, width/2, width, height);
			else
				miniCopyPal8(pal->pixels, width, data, width, width, height);
			memcpy(pal->palette, palette, 4*pallength);
			pal->convertTo32();
			img = pal;
		}
	}else{
		uint32 n = (uint32)width * (uint32)height;	// 64-bit-safe pixel count
		uint8 *s = data, *p = nil;
		img = Image::create(width, height, 32);
		if(img){
			img->allocate();
			p = img->pixels;
			if(depth == 16){
				for(uint32 k = 0; k < n; k++){
					miniConvRGBA8888fromARGB1555(p, s);
					s += 2; p += 4;
				}
			}else if(depth == 24){
				for(uint32 k = 0; k < n; k++){	// BGR -> RGBA
					miniConvBGRA8888fromRGB888(p, s);
					s += 3; p += 4;
				}
			}else{
				for(uint32 k = 0; k < n; k++){	// BGRA -> RGBA
					miniConvBGRA8888fromRGBA8888(p, s);
					s += 4; p += 4;
				}
			}
		}
	}
	if(data != zeroCopy)
		rwFree(data);

	if(img == nil){
		tex->destroy();
		return nil;
	}

	if(miniCaps.maxTextureSize > 0 &&
	   (img->width > miniCaps.maxTextureSize || img->height > miniCaps.maxTextureSize)){
		miniLog("mini: tex '%dx%d' exceeds maxTextureSize %d, downscaling",
		        (int)img->width, (int)img->height, (int)miniCaps.maxTextureSize);
		downscaleToFit(&img, miniCaps.maxTextureSize);
	}

	w = width; h = height;
	Raster::imageFindRasterFormat(img, Raster::TEXTURE, &w, &h, &d, &f);
	raster = Raster::create(w, h, d, f);
	if(raster != nil)
		raster->setFromImage(img);
	img->destroy();

	if(raster == nil){
		tex->destroy();
		return nil;
	}
	tex->raster = raster;
	return tex;
}

void
writeNativeTexture(Texture *tex, Stream *stream)
{
	RWERROR((ERR_PLATFORM, PLATFORM_MINI));
}

uint32
getSizeNativeTexture(Texture *tex)
{
	return 0;
}

}
}
