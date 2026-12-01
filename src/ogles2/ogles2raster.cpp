#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <proto/ogles2.h>
#include <GLES2/gl2ext.h>

#define PLUGIN_ID 0

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "rwogles2.h"
#include "../mini/minidecode.h"

static RwOgles2TexStats gTexStats;

extern "C" void
rwogles2GetTexStats(RwOgles2TexStats *out)
{
	if(out)
		*out = gTexStats;
}

static void
texUploaded(unsigned int bytes)
{
	GLenum e = glGetError();

	gTexStats.uploads++;
	gTexStats.uploadBytes += bytes;
	if(e != GL_NO_ERROR){
		gTexStats.glErrors++;
		gTexStats.lastGlError = (unsigned int)e;
	}
}


namespace rw {
namespace ogles2 {

int32 nativeRasterOffset = 0;

// ---------------------------------------------------------------------------
// Texture binding cache (stage 0 & stage 1)
// ---------------------------------------------------------------------------

static int32 appliedActiveTex = -1;
static GLuint appliedTexId[2] = { 0, 0 };
static Raster *boundStageRaster[2] = { nil, nil };

static void
setActiveTexUnit(int32 stage)
{
	if(appliedActiveTex != stage){
		appliedActiveTex = stage;
		glActiveTexture(stage == 0 ? GL_TEXTURE0 : GL_TEXTURE1);
	}
}

static GLenum
mapFilterMin(uint8 f)
{
	switch(f){
	case Texture::NEAREST:                return GL_NEAREST;
	case Texture::LINEAR:                 return GL_LINEAR;
	case Texture::MIPNEAREST:             return GL_NEAREST;
	case Texture::MIPLINEAR:              return GL_LINEAR;
	case Texture::LINEARMIPNEAREST:       return GL_LINEAR;
	case Texture::LINEARMIPLINEAR:        return GL_LINEAR;
	default:                              return GL_LINEAR;
	}
}

static GLenum
mapFilterMag(uint8 f)
{
	switch(f){
	case Texture::NEAREST:
	case Texture::MIPNEAREST:
	case Texture::LINEARMIPNEAREST:
		return GL_NEAREST;
	default:
		return GL_LINEAR;
	}
}

static GLenum
mapWrap(uint8 a)
{
	switch(a){
	case Texture::CLAMP:  return GL_CLAMP_TO_EDGE;
	case Texture::MIRROR: return GL_MIRRORED_REPEAT;
	default:              return GL_REPEAT;
	}
}

void
setTexture(int32 stage, Texture *tex)
{
	if(stage < 0 || stage > 1)
		return;

	Raster *r = (tex && tex->raster) ? tex->raster : nil;
	Ogles2Raster *ras = r ? GETOGLES2RASTEREXT(r) : nil;
	GLuint tid = (ras && ras->hasStorage && ras->texid) ? ras->texid : whiteTex;

	boundStageRaster[stage] = (tid == whiteTex) ? nil : r;

	if(appliedTexId[stage] != tid){
		setActiveTexUnit(stage);
		glBindTexture(GL_TEXTURE_2D, tid);
		appliedTexId[stage] = tid;
		if(ogles2StatsEnabled)
			ogles2RenderStats.cur.texBinds++;
	}

	if(tid != whiteTex && tex != nil && ras != nil){
		uint8 fm = (uint8)(tex->filterAddressing & 0xFF);
		uint8 au = (uint8)((tex->filterAddressing >> 8) & 0xF);
		uint8 av = (uint8)((tex->filterAddressing >> 12) & 0xF);
		if(fm == 0) fm = Texture::LINEAR;
		if(ras->filterMode != fm){
			setActiveTexUnit(stage);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, mapFilterMin(fm));
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mapFilterMag(fm));
			ras->filterMode = fm;
		}
		if(ras->addressU != au){
			setActiveTexUnit(stage);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, mapWrap(au));
			ras->addressU = au;
		}
		if(ras->addressV != av){
			setActiveTexUnit(stage);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, mapWrap(av));
			ras->addressV = av;
		}
	}
}

void
restoreTextureBinding(int32 stage)
{
	if(stage < 0 || stage > 1) return;
	Raster *r = boundStageRaster[stage];
	GLuint tid = whiteTex;
	if(r){
		Ogles2Raster *ras = GETOGLES2RASTEREXT(r);
		if(ras && ras->hasStorage && ras->texid)
			tid = ras->texid;
	}
	setActiveTexUnit(stage);
	glBindTexture(GL_TEXTURE_2D, tid);
	appliedTexId[stage] = tid;
}

void
resetTextureCache(void)
{
	appliedActiveTex = -1;
	appliedTexId[0] = 0;
	appliedTexId[1] = 0;
	boundStageRaster[0] = nil;
	boundStageRaster[1] = nil;
}

void
evictTextureBinding(Raster *raster)
{
	for(int32 s = 0; s < 2; s++){
		if(boundStageRaster[s] == raster){
			boundStageRaster[s] = nil;
			appliedTexId[s] = 0;
		}
	}
}

// ---------------------------------------------------------------------------
// Raster create / destroy / lock / unlock
// ---------------------------------------------------------------------------

static Raster *
rasterCreateTexture(Raster *raster)
{
	Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
		ras->format = GL_RGBA;
		ras->bpp = 4;
		raster->depth = 32;
		break;
	case Raster::C888:
	case Raster::C565:
	case Raster::C555:
		ras->format = GL_RGB;
		ras->bpp = 3;
		raster->depth = 24;
		break;
	case Raster::C1555:
	case Raster::C4444:
		ras->format = GL_RGBA;
		ras->bpp = 4;
		raster->depth = 32;
		break;
	default:
		ras->format = GL_RGBA;
		ras->bpp = 4;
		raster->depth = 32;
		break;
	}
	ras->type = GL_UNSIGNED_BYTE;
	ras->hasStorage = 0;
	ras->isCompressed = 0;
	ras->numLevels = 1;
	raster->stride = raster->width * ras->bpp;
	glGenTextures(1, &ras->texid);
	gTexStats.created++;
	gTexStats.live++;
	return raster;
}

Raster *
rasterCreate(Raster *raster)
{
	if(raster->width == 0 || raster->height == 0){
		raster->flags |= Raster::DONTALLOCATE;
		raster->stride = 0;
		return raster;
	}
	if(raster->flags & Raster::DONTALLOCATE)
		return raster;

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		return rasterCreateTexture(raster);
	case Raster::ZBUFFER:
	case Raster::CAMERA:
		return raster;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}
}

uint8 *
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
	(void)level;
	(void)lockMode;
	Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	raster->originalPixels = raster->pixels;

	uint32 size = (uint32)raster->stride * (uint32)raster->height;
	if(size == 0) size = 4;
	raster->pixels = rwNewT(uint8, size, MEMDUR_EVENT | ID_RASTEROGLES2);
	raster->privateFlags = lockMode;
	return raster->pixels;
}

void
rasterUnlock(Raster *raster, int32 level)
{
	Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
	assert(raster->pixels);

	if((raster->privateFlags & Raster::LOCKWRITE) &&
	   (raster->type == Raster::NORMAL || raster->type == Raster::TEXTURE ||
	    raster->type == Raster::CAMERATEXTURE) &&
	   ras->texid != 0){
		setActiveTexUnit(0);
		glBindTexture(GL_TEXTURE_2D, ras->texid);
		appliedTexId[0] = ras->texid;
		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		glTexImage2D(GL_TEXTURE_2D, level, ras->format,
		             raster->width, raster->height,
		             0, ras->format, ras->type, raster->pixels);
		texUploaded((unsigned int)raster->stride * (unsigned int)raster->height);
		ras->hasStorage = 1;
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
		ras->filterMode = 0;
		ras->addressU = 0;
		ras->addressV = 0;
		restoreTextureBinding(0);
	}

	rwFree(raster->pixels);
	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->pixels = raster->originalPixels;
	raster->privateFlags = 0;
}

int32
rasterNumLevels(Raster *raster)
{
	return GETOGLES2RASTEREXT(raster)->numLevels;
}

bool32
imageFindRasterFormat(Image *img, int32 type,
	int32 *width, int32 *height, int32 *depth, int32 *format)
{
	int32 w = img->width;
	int32 h = img->height;
	int32 maxTex = (int32)ogles2RenderStats.last.maxTextureSize;
	if(maxTex <= 0) maxTex = 1024;
	while(w > maxTex) w >>= 1;
	while(h > maxTex) h >>= 1;
	*width = w;
	*height = h;
	*depth = (img->depth <= 24 && !img->hasAlpha()) ? 24 : 32;
	*format = ((*depth == 24) ? Raster::C888 : Raster::C8888) | (type & 0xFF);
	return 1;
}

bool32
rasterFromImage(Raster *raster, Image *image)
{
	if(image == nil || raster == nil)
		return 0;

	Image *conv = image;
	bool ownConv = false;
	if(image->width != raster->width || image->height != raster->height){
		// Simple nearest downscale if oversized.
		conv = Image::create(raster->width, raster->height, image->depth);
		if(conv == nil) return 0;
		conv->allocate();
		int sx = image->width / raster->width;
		int sy = image->height / raster->height;
		if(sx < 1) sx = 1;
		if(sy < 1) sy = 1;
		int bpp = image->bpp;
		for(int y = 0; y < raster->height; y++){
			uint8 *srcRow = image->pixels + (y * sy) * image->stride;
			uint8 *dstRow = conv->pixels + y * conv->stride;
			for(int x = 0; x < raster->width; x++)
				memcpy(dstRow + x*bpp, srcRow + (x*sx)*bpp, bpp);
		}
		ownConv = true;
	}

	bool anyAlpha = conv->hasAlpha();
	bool smoothAlpha = false;
	if(anyAlpha && conv->depth == 32){
		for(int y = 0; y < conv->height && !smoothAlpha; y++){
			const uint8 *row = conv->pixels + y * conv->stride;
			for(int x = 0; x < conv->width; x++){
				uint8 a = row[x*4 + 3];
				if(a != 0 && a != 255){
					smoothAlpha = true;
					break;
				}
			}
		}
	}

	Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
	ras->hasAlpha = anyAlpha;
	ras->hasSmoothAlpha = smoothAlpha;

	uint8 *pixels = raster->lock(0, Raster::LOCKWRITE | Raster::LOCKNOFETCH);
	if(pixels == nil){
		if(ownConv) conv->destroy();
		return 0;
	}

	int dstBpp = ras->bpp;
	if(conv->depth == 32){
		for(int y = 0; y < raster->height; y++){
			const uint8 *s = conv->pixels + y * conv->stride;
			uint8 *d = pixels + y * raster->stride;
			if(dstBpp == 4){
				memcpy(d, s, (size_t)raster->width * 4);
			}else{
				for(int x = 0; x < raster->width; x++){
					d[x*3 + 0] = s[x*4 + 0];
					d[x*3 + 1] = s[x*4 + 1];
					d[x*3 + 2] = s[x*4 + 2];
				}
			}
		}
	}else if(conv->depth == 24){
		for(int y = 0; y < raster->height; y++){
			const uint8 *s = conv->pixels + y * conv->stride;
			uint8 *d = pixels + y * raster->stride;
			if(dstBpp == 3){
				memcpy(d, s, (size_t)raster->width * 3);
			}else{
				for(int x = 0; x < raster->width; x++){
					d[x*4 + 0] = s[x*3 + 0];
					d[x*4 + 1] = s[x*3 + 1];
					d[x*4 + 2] = s[x*3 + 2];
					d[x*4 + 3] = 255;
				}
			}
		}
	}else if(conv->depth == 8 || conv->depth == 4){
		const uint8 *pal = conv->palette;
		for(int y = 0; y < raster->height; y++){
			const uint8 *s = conv->pixels + y * conv->stride;
			uint8 *d = pixels + y * raster->stride;
			for(int x = 0; x < raster->width; x++){
				uint8 idx = (conv->depth == 8) ? s[x] : ((x & 1) ? (s[x>>1] >> 4) : (s[x>>1] & 0xF));
				const uint8 *c = pal + idx * 4;
				d[x*dstBpp + 0] = c[0];
				d[x*dstBpp + 1] = c[1];
				d[x*dstBpp + 2] = c[2];
				if(dstBpp == 4) d[x*4 + 3] = c[3];
			}
		}
	}else{
		memset(pixels, 255, (size_t)raster->stride * raster->height);
	}

	raster->unlock(0);
	if(ownConv) conv->destroy();
	return 1;
}

Image *
rasterToImage(Raster *raster)
{
	(void)raster;
	return nil;
}

// ---------------------------------------------------------------------------
// Native TXD reader (D3D8 / D3D9)
// ---------------------------------------------------------------------------

// Whether a native DXT texture is drawn with alpha. DXT1's three-colour mode
// gives index 3 transparent black, but encoders also use that mode for
// opaque black, so the TXD's own hasAlpha flag decides, as in librw's D3D
// loader (d3d8.cpp: ras->hasAlpha = the flag): without it the texture is
// opaque and those texels black. DXT3/DXT5 alpha is unambiguous.
static void
dxtAlpha(int32 compression, const uint8 *data, int32 width, int32 height,
         int32 hdrAlpha, int *any, int *smooth)
{
	miniDXTAlphaFlags(compression, data, width, height, any, smooth);
	if(compression == 1 && !hdrAlpha){
		*any = 0;
		*smooth = 0;
	}
}

Texture *
readNativeTexture(Stream *stream)
{
	if(!findChunk(stream, ID_STRUCT, nil, nil)){
		RWERROR((ERR_CHUNK, "STRUCT"));
		return nil;
	}
	uint32 platform = stream->readU32();
	if(platform != PLATFORM_D3D8 && platform != PLATFORM_D3D9){
		RWERROR((ERR_PLATFORM, platform));
		return nil;
	}

	Texture *tex = Texture::create(nil);
	if(tex == nil)
		return nil;

	tex->filterAddressing = stream->readU32();
	stream->read8(tex->name, 32);
	stream->read8(tex->mask, 32);

	uint32 format = stream->readU32();
	int32 hdrAlpha = stream->readI32();	// the TXD's own alpha flag
	int32 width = stream->readU16();
	int32 height = stream->readU16();
	int32 depth = stream->readU8();
	int32 numLevels = stream->readU8();
	stream->readU8();	// type
	int32 compression = stream->readU8();

	int32 pallength = 0;
	uint8 palette[256 * 4];
	if(format & Raster::PAL4) pallength = 32;
	else if(format & Raster::PAL8) pallength = 256;
	if(pallength)
		stream->read8(palette, 4 * pallength);

	uint8 *data = nil;
	uint8 *zeroCopy = nil;
	uint32 baseSize = 0;
	for(int32 i = 0; i < numLevels; i++){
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
		}else{
			stream->seek(size);
		}
	}
	if(data == nil){
		tex->destroy();
		return nil;
	}

	uint64 need;
	if(compression >= 1 && compression <= 5){
		if((width & 3) || (height & 3)){
			if(zeroCopy == nil) rwFree(data);
			tex->destroy();
			return nil;
		}
		need = ((compression == 1 || compression == 2) ? (uint64)1 : (uint64)2) *
		       (uint64)width * (uint64)height / 2;
	}else if(pallength){
		need = (format & Raster::PAL4) ? (uint64)width * (uint64)height / 2
		                               : (uint64)width * (uint64)height;
	}else{
		need = (uint64)width * (uint64)height * (uint64)depth / 8;
	}
	if((uint64)baseSize < need){
		if(zeroCopy == nil) rwFree(data);
		tex->destroy();
		return nil;
	}

	int32 maxTex = (int32)ogles2RenderStats.last.maxTextureSize;
	if(maxTex <= 0) maxTex = 1024;

	// Hardware S3TC/DXT1 upload (opaque + RGBA DXT1) when enabled; DXT3 stays
	// on the fused CPU RGBA8 path.
	if(compression == 1 && rwogles2GetOptions()->hwDxt1 &&
	   width <= maxTex && height <= maxTex){
		int any, smooth;
		dxtAlpha(1, data, width, height, hdrAlpha, &any, &smooth);
		GLenum glfmt = any ? GL_COMPRESSED_RGBA_S3TC_DXT1_EXT : GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
		int d = any ? 32 : 24;
		int f = (any ? Raster::C8888 : Raster::C888) | Raster::TEXTURE | Raster::DONTALLOCATE;
		Raster *raster = Raster::create(width, height, d, f);
		if(raster != nil){
			Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
			ras->format = glfmt;
			ras->bpp = 0;
			ras->isCompressed = 1;
			ras->hasAlpha = any;
			ras->hasSmoothAlpha = smooth;
			ras->numLevels = 1;
			glGenTextures(1, &ras->texid);
			gTexStats.created++;
			gTexStats.live++;
			setActiveTexUnit(0);
			glBindTexture(GL_TEXTURE_2D, ras->texid);
			appliedTexId[0] = ras->texid;
			glCompressedTexImage2D(GL_TEXTURE_2D, 0,
			                       glfmt,
			                       width, height, 0,
			                       (GLsizei)need, data);
			texUploaded((unsigned int)need);
			ras->hasStorage = 1;
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
			restoreTextureBinding(0);
			if(zeroCopy == nil) rwFree(data);
			tex->raster = raster;
			return tex;
		}
	}

	// Fused DXT1/DXT3 RGBA8/RGB8 path.
	if((compression == 1 || compression == 3) &&
	   width <= maxTex && height <= maxTex){
		int any, smooth;
		dxtAlpha(compression, data, width, height, hdrAlpha, &any, &smooth);
		int d = any ? 32 : 24;
		int f = (any ? Raster::C8888 : Raster::C888) | Raster::TEXTURE;
		Raster *raster = Raster::create(width, height, d, f);
		if(raster != nil){
			Ogles2Raster *ras = GETOGLES2RASTEREXT(raster);
			ras->hasAlpha = any;
			ras->hasSmoothAlpha = smooth;
			uint8 *pixels = raster->lock(0, Raster::LOCKWRITE | Raster::LOCKNOFETCH);
			if(pixels != nil){
				if(compression == 1)
					miniDecompressDXT1To(pixels, raster->stride, d / 8, width, height, data);
				else
					miniDecompressDXT3To(pixels, raster->stride, d / 8, width, height, data);
				raster->unlock(0);
				if(zeroCopy == nil) rwFree(data);
				tex->raster = raster;
				return tex;
			}
			raster->destroy();
		}
	}

	// General path via Image (palettised, uncompressed, DXT5, oversized).
	Image *img = Image::create(width, height, (format & Raster::PAL4) ? 8 : depth);
	if(img == nil){
		if(zeroCopy == nil) rwFree(data);
		tex->destroy();
		return nil;
	}
	img->allocate();
	if(pallength){
		img->setPalette(palette);
		if(format & Raster::PAL4){
			for(int32 i = 0; i < width * height; i++)
				img->pixels[i] = (data[i >> 1] >> ((i & 1) ? 0 : 4)) & 0xF;
		}else{
			memcpy(img->pixels, data, (size_t)width * height);
		}
	}else if(compression){
		Image *rgbaImg = Image::create(width, height, 32);
		rgbaImg->allocate();
		if(compression == 1)
			miniDecompressDXT1To(rgbaImg->pixels, rgbaImg->stride, 4, width, height, data);
		else if(compression == 3)
			miniDecompressDXT3To(rgbaImg->pixels, rgbaImg->stride, 4, width, height, data);
		else if(compression == 5 || compression == 4)
			miniDecompressDXT5(rgbaImg->pixels, width, height, data);
		img->destroy();
		img = rgbaImg;
	}else{
		// BGRA / BGR -> RGBA / RGB swap for D3D8/D3D9 uncompressed textures.
		int bpp = depth / 8;
		for(int32 y = 0; y < height; y++){
			const uint8 *s = data + y * (width * bpp);
			uint8 *d = img->pixels + y * img->stride;
			if(bpp == 4){
				for(int32 x = 0; x < width; x++){
					d[x*4 + 0] = s[x*4 + 2];
					d[x*4 + 1] = s[x*4 + 1];
					d[x*4 + 2] = s[x*4 + 0];
					d[x*4 + 3] = s[x*4 + 3];
				}
			}else if(bpp == 3){
				for(int32 x = 0; x < width; x++){
					d[x*3 + 0] = s[x*3 + 2];
					d[x*3 + 1] = s[x*3 + 1];
					d[x*3 + 2] = s[x*3 + 0];
				}
			}else{
				memcpy(d, s, (size_t)width * bpp);
			}
		}
	}

	if(zeroCopy == nil) rwFree(data);

	int32 w, h, d, f;
	imageFindRasterFormat(img, Raster::TEXTURE, &w, &h, &d, &f);
	Raster *raster = Raster::create(w, h, d, f);
	if(raster != nil)
		rasterFromImage(raster, img);
	img->destroy();
	tex->raster = raster;
	return tex;
}

void
writeNativeTexture(Texture *tex, Stream *stream)
{
	(void)tex; (void)stream;
}

uint32
getSizeNativeTexture(Texture *tex)
{
	(void)tex;
	return 0;
}

// ---------------------------------------------------------------------------
// Native raster plugin
// ---------------------------------------------------------------------------

static void *
createNativeRaster(void *object, int32 offset, int32)
{
	Ogles2Raster *ras = PLUGINOFFSET(Ogles2Raster, object, offset);
	memset(ras, 0, sizeof(*ras));
	return object;
}

static void *
destroyNativeRaster(void *object, int32 offset, int32)
{
	Raster *raster = (Raster*)object;
	Ogles2Raster *ras = PLUGINOFFSET(Ogles2Raster, object, offset);
	if(ras->texid){
		evictTextureBinding(raster);
		glDeleteTextures(1, &ras->texid);
		gTexStats.destroyed++;
		if(gTexStats.live) gTexStats.live--;
		ras->texid = 0;
	}
	return object;
}

static void *
copyNativeRaster(void *dst, void *, int32 offset, int32)
{
	Ogles2Raster *ras = PLUGINOFFSET(Ogles2Raster, dst, offset);
	memset(ras, 0, sizeof(*ras));
	return dst;
}

void
registerNativeRaster(void)
{
	nativeRasterOffset = Raster::registerPlugin(sizeof(Ogles2Raster),
	                                            ID_RASTEROGLES2,
	                                            createNativeRaster,
	                                            destroyNativeRaster,
	                                            copyNativeRaster);
}

}	// namespace ogles2
}	// namespace rw
