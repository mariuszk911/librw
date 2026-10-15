#ifndef RW_MINI_MINIBMP_H
#define RW_MINI_MINIBMP_H

//
// BMP (DIB) decode shared by librw readBMP (vendor/librw/src/bmp.cpp) and its
// host+68k unit test (tests/amigaos/bmp_test.cpp).
//
// Dependency-free: no librw includes, no <stdint.h>; plain int / unsigned int /
// unsigned char so the header compiles unchanged on the little-endian host,
// under -O0/-fno-builtin, and on big-endian 68k.
//
// The whole point (part 52 of the bring-up log) is that every BMP multi-byte
// field is read little-endian byte-wise and must never use a native load: on
// big-endian 68k a native read of the width/height/offset would mis-parse the
// file. The pixel decode is an exact extract of the production loop (row order,
// padding, per-depth channel order, alpha forcing), so production and the tests
// run the same instructions.
//
// Reference: vendor/librw/src/bmp.cpp readBMP (before extraction).

struct MiniBMPHeader
{
	int width;
	int height;
	int depth;
	int bpp;          // bytes per pixel (depth < 8 ? 1 : depth/8)
	int stride;       // width*bpp
	int paletteCount; // 0, 16 or 256
	int noalpha;      // 1 => force every alpha to opaque
	unsigned int headerEnd;   // 14 + headerSize: where palette data begins
	unsigned int pixelOffset;
};

// The DIB is a 40-byte BITMAPINFOHEADER followed by up to 16 bytes of optional
// BI_BITFIELDS masks; the parser reads the fields it needs in place, so no
// header struct is mirrored here.

struct MiniBmpCursor
{
	const unsigned char *data;
	unsigned int len;
	unsigned int pos;
};

#define MINIBMP_EOF 0xFFFFFFFFu

inline void
miniBmpCursorInit(MiniBmpCursor *c, const unsigned char *data, unsigned int len)
{
	c->data = data;
	c->len = len;
	c->pos = 0;
}

inline unsigned int
miniBmpU8(MiniBmpCursor *c)
{
	if(c->pos == MINIBMP_EOF || c->pos >= c->len){
		c->pos = MINIBMP_EOF;
		return 0;
	}
	return c->data[c->pos++];
}

inline unsigned int
miniBmpU16(MiniBmpCursor *c)
{
	unsigned int lo = miniBmpU8(c);
	unsigned int hi = miniBmpU8(c);
	return lo | (hi << 8);
}

inline unsigned int
miniBmpU32(MiniBmpCursor *c)
{
	unsigned int b0 = miniBmpU8(c);
	unsigned int b1 = miniBmpU8(c);
	unsigned int b2 = miniBmpU8(c);
	unsigned int b3 = miniBmpU8(c);
	return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

inline void
miniBmpSeek(MiniBmpCursor *c, int offset, int whence)
{
	if(whence == 0)
		c->pos = (unsigned int)offset;
	else if(whence == 1)
		c->pos = (unsigned int)((int)c->pos + offset);
	else
		c->pos = (unsigned int)((int)c->len - offset);
}

// Parse the BMP/DIB headers. Returns 1 on success and fills *h; 0 on any
// malformed/unsupported input (bad magic, compression != BI_RGB/BI_BITFIELDS,
// wrong bitfield masks, depth not in {4,8,16,24,32}). pixelOffset is where the
// pixel (or palette) data starts.
inline int
miniReadBMPHeader(const unsigned char *src, unsigned int len, MiniBMPHeader *h)
{
	MiniBmpCursor c;
	unsigned int magic, headerSize, pixelOffset, compression;
	unsigned int rmask, gmask, bmask, amask;
	int width, height, depth, noalpha;

	miniBmpCursorInit(&c, src, len);

	magic = miniBmpU16(&c);
	(void)miniBmpU32(&c);  // file size
	(void)miniBmpU16(&c);  // reserved[0]
	(void)miniBmpU16(&c);  // reserved[1]
	pixelOffset = miniBmpU32(&c);
	if(magic != 0x4D42)
		return 0;

	headerSize = miniBmpU32(&c);
	width = (int)miniBmpU32(&c);
	height = (int)miniBmpU32(&c);
	(void)miniBmpU16(&c);  // planes
	depth = (int)miniBmpU16(&c);
	compression = miniBmpU32(&c);
	(void)miniBmpU32(&c);  // imgSize
	(void)miniBmpU32(&c);  // hres
	(void)miniBmpU32(&c);  // vres
	(void)miniBmpU32(&c);  // paletteLen
	(void)miniBmpU32(&c);  // numImportant
	rmask = miniBmpU32(&c);
	gmask = miniBmpU32(&c);
	bmask = miniBmpU32(&c);
	amask = miniBmpU32(&c);

	if(headerSize <= 16)
		compression = 0;

	noalpha = 1;

	// Recognize 32 bit formats
	if(compression == 3){
		if(rmask != 0xFF0000 ||
		   gmask != 0x00FF00 ||
		   bmask != 0x0000FF)
			return 0;
		compression = 0;
		if(headerSize > 52 && amask == 0xFF000000)
			noalpha = 0;
	}

	if(compression != 0)
		return 0;

	if(depth != 4 && depth != 8 && depth != 16 && depth != 24 && depth != 32)
		return 0;

	h->width = width;
	h->height = height;
	h->depth = depth;
	h->bpp = depth < 8 ? 1 : depth/8;
	h->stride = width * h->bpp;
	h->paletteCount = depth == 4 ? 16 : depth == 8 ? 256 : 0;
	h->noalpha = noalpha;
	// Palette data (if any) begins right after the DIB header.
	h->headerEnd = 14 + headerSize;
	h->pixelOffset = pixelOffset;
	return 1;
}

// Decode the palette (depth 4/8 only; palette must be non-null then) and the
// pixel rows into the caller's buffers. pixels must hold h->stride*h->height
// bytes; palette must hold h->paletteCount*4 bytes. Rows are stored bottom-up
// in the file and written top-down here, matching Image::allocate()/readBMP.
inline void
miniReadBMPPixels(const unsigned char *src, unsigned int len,
                  const MiniBMPHeader *h,
                  unsigned char *palette, unsigned char *pixels)
{
	MiniBmpCursor c;
	unsigned char *px, *line;
	int i, x, y, pad;

	miniBmpCursorInit(&c, src, len);

	// Palette data (if any) starts immediately after the DIB header.
	miniBmpSeek(&c, (int)h->headerEnd, 0);

	if(palette != 0 && h->paletteCount != 0){
		int count = h->paletteCount;
		for(i = 0; i < count; i++){
			palette[i*4 + 2] = (unsigned char)miniBmpU8(&c); // blue
			palette[i*4 + 1] = (unsigned char)miniBmpU8(&c); // green
			palette[i*4 + 0] = (unsigned char)miniBmpU8(&c); // red
			palette[i*4 + 3] = (unsigned char)miniBmpU8(&c); // alpha
			if(h->noalpha)
				palette[i*4 + 3] = 0xFF;
		}
	}

	miniBmpSeek(&c, (int)h->pixelOffset, 0);

	pad = h->width*h->bpp % 4;

	line = pixels + (h->height-1)*h->stride;
	for(y = 0; y < h->height; y++){
		px = line;
		for(x = 0; x < h->width; x++){
			switch(h->depth){
			case 4:
				i = (int)miniBmpU8(&c);
				px[x+0] = (unsigned char)((i>>4)&0xF);
				px[x+1] = (unsigned char)(i&0xF);
				x++;
				break;

			case 8:
				px[x] = (unsigned char)miniBmpU8(&c);
				break;

			case 16:
				px[x*2 + 0] = (unsigned char)miniBmpU8(&c);
				px[x*2 + 1] = (unsigned char)miniBmpU8(&c);
				break;

			case 24:
				px[x*3 + 2] = (unsigned char)miniBmpU8(&c);
				px[x*3 + 1] = (unsigned char)miniBmpU8(&c);
				px[x*3 + 0] = (unsigned char)miniBmpU8(&c);
				break;

			case 32:
				px[x*4 + 2] = (unsigned char)miniBmpU8(&c);
				px[x*4 + 1] = (unsigned char)miniBmpU8(&c);
				px[x*4 + 0] = (unsigned char)miniBmpU8(&c);
				px[x*4 + 3] = (unsigned char)miniBmpU8(&c);
				if(h->noalpha)
					px[x*4 + 3] = 0xFF;
				break;

			default:
				return;
			}
		}

		line -= h->stride;
		miniBmpSeek(&c, pad, 1);
	}
}

#endif
