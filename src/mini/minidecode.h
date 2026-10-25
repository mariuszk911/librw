#ifndef RW_MINI_MINIDECODE_H
#define RW_MINI_MINIDECODE_H

#include <string.h>	// memcpy fast path in miniCopyPal8

//
// DXT / palette / colour-conversion / downscale pixel math shared by the MINI
// backend and its host+68k unit test (tests/amigaos/texture_decode_test.cpp).
//
// Dependency-free: no librw includes, no <stdint.h>; plain int / unsigned int /
// unsigned char / unsigned long long (same style as miniskin.h) so the header
// compiles unchanged on the little-endian host, under -O0/-fno-builtin, and on
// big-endian 68k.
//
// The DXT decoders and the LE readers are the H4 endianness contract: multi-byte
// fields are read byte-wise little-endian and must never use a native load.
// Everything here is an exact extract of the production code (formulas, integer
// truncation and accumulation order unchanged) so that production and the tests
// run the same instructions.
//
// References (vendor/librw/src):
//   image.cpp:28-47      readLE16/32/64
//   image.cpp:139-349    decompressDXT1/3/5
//   raster.cpp:226-338   conv_* colour/platform conversions
//   raster.cpp:341-349   expandPal4        (low nibble first)
//   raster.cpp:378-385   copyPal8
//   image.cpp:729-764    Image::unpalettize (forceAlpha=true form)
//   mini/miniraster.cpp:487-504 downscaleToFit box filter
//   mini/miniraster.cpp:621-624 PAL4 inline expand (high nibble first: MINI)
//

// --- Little-endian field readers (image.cpp:28-47) -------------------------
inline unsigned int
miniReadLE16(const unsigned char *p)
{
	return (unsigned int)p[0] | ((unsigned int)p[1] << 8);
}

inline unsigned int
miniReadLE32(const unsigned char *p)
{
	return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
	       ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

inline unsigned long long
miniReadLE64(const unsigned char *p)
{
	unsigned long long v = 0;
	for(int k = 7; k >= 0; k--)
		v = (v << 8) | p[k];
	return v;
}

// --- DXT1/3/5 block decoders (image.cpp:139-349) ---------------------------
// Each decoder writes a tightly packed 32-bit RGBA buffer (w*h*4 bytes) and
// consumes the whole block stream (4x4 texel blocks, row-major block order).
inline void
miniDecompressDXT1(unsigned char *adst, int w, int h, const unsigned char *src)
{
	/* j loops through old texels
	 * x and y loop through new texels */
	int x = 0, y = 0;
	unsigned int c[4][4];
	unsigned char idx[16];
	unsigned char (*dst)[4] = (unsigned char(*)[4])adst;
	for(int j = 0; j < w*h/2; j += 8){
		/* calculate colors */
		unsigned int col0 = miniReadLE16(&src[j+0]);
		unsigned int col1 = miniReadLE16(&src[j+2]);
		c[0][0] = ((col0>>11) & 0x1F)*0xFF/0x1F;
		c[0][1] = ((col0>> 5) & 0x3F)*0xFF/0x3F;
		c[0][2] = ( col0      & 0x1F)*0xFF/0x1F;
		c[0][3] = 0xFF;

		c[1][0] = ((col1>>11) & 0x1F)*0xFF/0x1F;
		c[1][1] = ((col1>> 5) & 0x3F)*0xFF/0x3F;
		c[1][2] = ( col1      & 0x1F)*0xFF/0x1F;
		c[1][3] = 0xFF;
		if(col0 > col1){
			c[2][0] = (2*c[0][0] + 1*c[1][0])/3;
			c[2][1] = (2*c[0][1] + 1*c[1][1])/3;
			c[2][2] = (2*c[0][2] + 1*c[1][2])/3;
			c[2][3] = 0xFF;

			c[3][0] = (1*c[0][0] + 2*c[1][0])/3;
			c[3][1] = (1*c[0][1] + 2*c[1][1])/3;
			c[3][2] = (1*c[0][2] + 2*c[1][2])/3;
			c[3][3] = 0xFF;
		}else{
			c[2][0] = (c[0][0] + c[1][0])/2;
			c[2][1] = (c[0][1] + c[1][1])/2;
			c[2][2] = (c[0][2] + c[1][2])/2;
			c[2][3] = 0xFF;

			c[3][0] = 0x00;
			c[3][1] = 0x00;
			c[3][2] = 0x00;
			c[3][3] = 0x00;
		}

		/* make index list */
		unsigned int indices = miniReadLE32(&src[j+4]);
		for(int k = 0; k < 16; k++){
			idx[k] = indices & 0x3;
			indices >>= 2;
		}

		/* write bytes */
		for(unsigned int l = 0; l < 4; l++)
			for(unsigned int k = 0; k < 4; k++){
				dst[(y+l)*w + x+k][0] = c[idx[l*4+k]][0];
				dst[(y+l)*w + x+k][1] = c[idx[l*4+k]][1];
				dst[(y+l)*w + x+k][2] = c[idx[l*4+k]][2];
				dst[(y+l)*w + x+k][3] = c[idx[l*4+k]][3];
			}
		x += 4;
		if(x >= w){
			y += 4;
			x = 0;
		}
	}
}

inline void
miniDecompressDXT3(unsigned char *adst, int w, int h, const unsigned char *src)
{
	/* j loops through old texels
	 * x and y loop through new texels */
	int x = 0, y = 0;
	unsigned int c[4][4];
	unsigned char idx[16];
	unsigned char a[16];
	unsigned char (*dst)[4] = (unsigned char(*)[4])adst;
	for(int j = 0; j < w*h; j += 16){
		/* calculate colors */
		unsigned int col0 = miniReadLE16(&src[j+8]);
		unsigned int col1 = miniReadLE16(&src[j+10]);
		c[0][0] = ((col0>>11) & 0x1F)*0xFF/0x1F;
		c[0][1] = ((col0>> 5) & 0x3F)*0xFF/0x3F;
		c[0][2] = ( col0      & 0x1F)*0xFF/0x1F;

		c[1][0] = ((col1>>11) & 0x1F)*0xFF/0x1F;
		c[1][1] = ((col1>> 5) & 0x3F)*0xFF/0x3F;
		c[1][2] = ( col1      & 0x1F)*0xFF/0x1F;

		c[2][0] = (2*c[0][0] + 1*c[1][0])/3;
		c[2][1] = (2*c[0][1] + 1*c[1][1])/3;
		c[2][2] = (2*c[0][2] + 1*c[1][2])/3;

		c[3][0] = (1*c[0][0] + 2*c[1][0])/3;
		c[3][1] = (1*c[0][1] + 2*c[1][1])/3;
		c[3][2] = (1*c[0][2] + 2*c[1][2])/3;

		/* make index list */
		unsigned int indices = miniReadLE32(&src[j+12]);
		for(int k = 0; k < 16; k++){
			idx[k] = indices & 0x3;
			indices >>= 2;
		}
		unsigned long long alphas = miniReadLE64(&src[j+0]);
		for(int k = 0; k < 16; k++){
			a[k] = (alphas & 0xF)*17;
			alphas >>= 4;
		}

		/* write bytes */
		for(unsigned int l = 0; l < 4; l++)
			for(unsigned int k = 0; k < 4; k++){
				dst[(y+l)*w + x+k][0] = c[idx[l*4+k]][0];
				dst[(y+l)*w + x+k][1] = c[idx[l*4+k]][1];
				dst[(y+l)*w + x+k][2] = c[idx[l*4+k]][2];
				dst[(y+l)*w + x+k][3] = a[l*4+k];
			}
		x += 4;
		if(x >= w){
			y += 4;
			x = 0;
		}
	}
}

inline void
miniDecompressDXT5(unsigned char *adst, int w, int h, const unsigned char *src)
{
	/* j loops through old texels
	 * x and y loop through new texels */
	int x = 0, y = 0;
	unsigned int c[4][4];
	unsigned int a[8];
	unsigned char idx[16];
	unsigned char aidx[16];
	unsigned char (*dst)[4] = (unsigned char(*)[4])adst;
	for(int j = 0; j < w*h; j += 16){
		/* calculate colors */
		unsigned int col0 = miniReadLE16(&src[j+8]);
		unsigned int col1 = miniReadLE16(&src[j+10]);
		c[0][0] = ((col0>>11) & 0x1F)*0xFF/0x1F;
		c[0][1] = ((col0>> 5) & 0x3F)*0xFF/0x3F;
		c[0][2] = ( col0      & 0x1F)*0xFF/0x1F;

		c[1][0] = ((col1>>11) & 0x1F)*0xFF/0x1F;
		c[1][1] = ((col1>> 5) & 0x3F)*0xFF/0x3F;
		c[1][2] = ( col1      & 0x1F)*0xFF/0x1F;
		if(col0 > col1){
			c[2][0] = (2*c[0][0] + 1*c[1][0])/3;
			c[2][1] = (2*c[0][1] + 1*c[1][1])/3;
			c[2][2] = (2*c[0][2] + 1*c[1][2])/3;

			c[3][0] = (1*c[0][0] + 2*c[1][0])/3;
			c[3][1] = (1*c[0][1] + 2*c[1][1])/3;
			c[3][2] = (1*c[0][2] + 2*c[1][2])/3;
		}else{
			c[2][0] = (c[0][0] + c[1][0])/2;
			c[2][1] = (c[0][1] + c[1][1])/2;
			c[2][2] = (c[0][2] + c[1][2])/2;

			c[3][0] = 0x00;
			c[3][1] = 0x00;
			c[3][2] = 0x00;
		}

		a[0] = src[j+0];
		a[1] = src[j+1];
		if(a[0] > a[1]){
			a[2] = (6*a[0] + 1*a[1])/7;
			a[3] = (5*a[0] + 2*a[1])/7;
			a[4] = (4*a[0] + 3*a[1])/7;
			a[5] = (3*a[0] + 4*a[1])/7;
			a[6] = (2*a[0] + 5*a[1])/7;
			a[7] = (1*a[0] + 6*a[1])/7;
		}else{
			a[2] = (4*a[0] + 1*a[1])/5;
			a[3] = (3*a[0] + 2*a[1])/5;
			a[4] = (2*a[0] + 3*a[1])/5;
			a[5] = (1*a[0] + 4*a[1])/5;
			a[6] = 0;
			a[7] = 0xFF;
		}

		/* make index list */
		unsigned int indices = miniReadLE32(&src[j+12]);
		for(int k = 0; k < 16; k++){
			idx[k] = indices & 0x3;
			indices >>= 2;
		}
		// only 6 indices
		unsigned long long alphas = miniReadLE64(&src[j+2]);
		for(int k = 0; k < 16; k++){
			aidx[k] = alphas & 0x7;
			alphas >>= 3;
		}

		/* write bytes */
		for(unsigned int l = 0; l < 4; l++)
			for(unsigned int k = 0; k < 4; k++){
				dst[(y+l)*w + x+k][0] = c[idx[l*4+k]][0];
				dst[(y+l)*w + x+k][1] = c[idx[l*4+k]][1];
				dst[(y+l)*w + x+k][2] = c[idx[l*4+k]][2];
				dst[(y+l)*w + x+k][3] = a[aidx[l*4+k]];
			}
		x += 4;
		if(x >= w){
			y += 4;
			x = 0;
		}
	}
}

// --- Fused DXT -> raster decode (MINI readNativeTexture) --------------------
// The legacy path decoded into a tightly packed 32-bit Image and rasterFromImage
// then copied/packed it into the raster. These writers produce the final raster
// bytes directly: 3-byte RGB for opaque DXT1 (the 98.5% stock case) or 4-byte
// RGBA otherwise. The color math is identical to the decoders above; the host
// test compares every byte against the legacy decode + pack.
//
// dst must be 4-byte aligned for dstBpp==4; the MINI raster stride is
// width*4 and width is a multiple of 4 here, so it always is.

inline void
miniStoreRGBA(unsigned char *dst, unsigned int v)
{
#ifdef BIGENDIAN
	*(unsigned int *)(void *)dst = v;
#else
	dst[0] = (unsigned char)(v >> 24);
	dst[1] = (unsigned char)(v >> 16);
	dst[2] = (unsigned char)(v >> 8);
	dst[3] = (unsigned char)v;
#endif
}

// The four DXT color words in R,G,B,A byte order. c[3] is transparent black in
// DXT1's three-color mode; c[] always has alpha 0xFF for the other entries so a
// DXT3 writer can OR in the per-texel alpha.
inline void
miniDXTColorWords(unsigned int col0, unsigned int col1, int fourColor,
                  unsigned int c[4])
{
	unsigned int r0 = ((col0 >> 11) & 0x1F) * 0xFF / 0x1F;
	unsigned int g0 = ((col0 >> 5) & 0x3F) * 0xFF / 0x3F;
	unsigned int b0 = (col0 & 0x1F) * 0xFF / 0x1F;
	unsigned int r1 = ((col1 >> 11) & 0x1F) * 0xFF / 0x1F;
	unsigned int g1 = ((col1 >> 5) & 0x3F) * 0xFF / 0x3F;
	unsigned int b1 = (col1 & 0x1F) * 0xFF / 0x1F;

	c[0] = (r0 << 24) | (g0 << 16) | (b0 << 8) | 0xFF;
	c[1] = (r1 << 24) | (g1 << 16) | (b1 << 8) | 0xFF;
	if(fourColor){
		unsigned int r2 = (2*r0 + 1*r1) / 3;
		unsigned int g2 = (2*g0 + 1*g1) / 3;
		unsigned int b2 = (2*b0 + 1*b1) / 3;
		unsigned int r3 = (1*r0 + 2*r1) / 3;
		unsigned int g3 = (1*g0 + 2*g1) / 3;
		unsigned int b3 = (1*b0 + 2*b1) / 3;
		c[2] = (r2 << 24) | (g2 << 16) | (b2 << 8) | 0xFF;
		c[3] = (r3 << 24) | (g3 << 16) | (b3 << 8) | 0xFF;
	}else{
		unsigned int r2 = (r0 + r1) / 2;
		unsigned int g2 = (g0 + g1) / 2;
		unsigned int b2 = (b0 + b1) / 2;
		c[2] = (r2 << 24) | (g2 << 16) | (b2 << 8) | 0xFF;
		c[3] = 0;
	}
}

inline void
miniDecompressDXT1To(unsigned char *dst, int dstStride, int dstBpp,
                     int w, int h, const unsigned char *src)
{
	if((dstBpp != 3 && dstBpp != 4) || (w & 3) || (h & 3))
		return;
	int bw = w / 4;
	for(int by = 0; by < h; by += 4){
		for(int bx = 0; bx < w; bx += 4){
			const unsigned char *blk = src + ((by/4)*bw + bx/4)*8;
			unsigned int col0 = miniReadLE16(blk);
			unsigned int col1 = miniReadLE16(blk + 2);
			unsigned int c[4];
			miniDXTColorWords(col0, col1, col0 > col1, c);
			unsigned int idxw = miniReadLE32(blk + 4);
			for(int y = 0; y < 4; y++){
				unsigned int rowIdx = idxw & 0xFF;
				idxw >>= 8;
				unsigned char *row = dst + (by + y)*dstStride + bx*dstBpp;
				if(dstBpp == 4){
					for(int x = 0; x < 4; x++){
						miniStoreRGBA(row + x*4, c[rowIdx & 3]);
						rowIdx >>= 2;
					}
				}else{
					for(int x = 0; x < 4; x++){
						unsigned int v = c[rowIdx & 3];
						row[x*3 + 0] = (unsigned char)(v >> 24);
						row[x*3 + 1] = (unsigned char)(v >> 16);
						row[x*3 + 2] = (unsigned char)(v >> 8);
						rowIdx >>= 2;
					}
				}
			}
		}
	}
}

inline void
miniDecompressDXT3To(unsigned char *dst, int dstStride, int dstBpp,
                     int w, int h, const unsigned char *src)
{
	if((dstBpp != 3 && dstBpp != 4) || (w & 3) || (h & 3))
		return;
	int bw = w / 4;
	for(int by = 0; by < h; by += 4){
		for(int bx = 0; bx < w; bx += 4){
			const unsigned char *blk = src + ((by/4)*bw + bx/4)*16;
			unsigned char av[16];
			for(int k = 0; k < 16; k++){
				unsigned int nib = (blk[k >> 1] >> ((k & 1) * 4)) & 0xF;
				av[k] = (unsigned char)((nib << 4) | nib);
			}
			unsigned int c[4];
			miniDXTColorWords(miniReadLE16(blk + 8), miniReadLE16(blk + 10),
			                  1, c);
			unsigned int idxw = miniReadLE32(blk + 12);
			for(int y = 0; y < 4; y++){
				unsigned int rowIdx = idxw & 0xFF;
				idxw >>= 8;
				unsigned char *row = dst + (by + y)*dstStride + bx*dstBpp;
				if(dstBpp == 4){
					for(int x = 0; x < 4; x++){
						unsigned int v = (c[rowIdx & 3] & 0xFFFFFF00u) |
						                 av[y*4 + x];
						miniStoreRGBA(row + x*4, v);
						rowIdx >>= 2;
					}
				}else{
					for(int x = 0; x < 4; x++){
						unsigned int v = c[rowIdx & 3];
						row[x*3 + 0] = (unsigned char)(v >> 24);
						row[x*3 + 1] = (unsigned char)(v >> 16);
						row[x*3 + 2] = (unsigned char)(v >> 8);
						rowIdx >>= 2;
					}
				}
			}
		}
	}
}

/*
 * Block-level alpha probe for the fused path. Returns exactly the flags the
 * legacy Image::hasAlpha() + imageHasSmoothAlpha() pair would see after the
 * decode: DXT1 alpha is 0/255 (index 3 in a col0<=col1 block), DXT3 is 4-bit,
 * DXT5 is interpolated. Used to pick C888 vs C8888 before decoding, so no
 * 32-bit Image or alpha scan is needed.
 */
inline void
miniDXTAlphaFlags(int type, const unsigned char *src, int w, int h,
                  int *hasAlpha, int *hasSmoothAlpha)
{
	int any = 0, smooth = 0;
	if((w & 3) || (h & 3)){
		if(hasAlpha) *hasAlpha = 0;
		if(hasSmoothAlpha) *hasSmoothAlpha = 0;
		return;
	}
	int blocks = (w * h) / 16;

	if(type == 1){
		for(int b = 0; b < blocks; b++){
			const unsigned char *p = src + b*8;
			if(miniReadLE16(p) <= miniReadLE16(p + 2)){
				unsigned int idx = miniReadLE32(p + 4);
				for(int k = 0; k < 16; k++)
					if(((idx >> (2*k)) & 3) == 3){
						any = 1;
						break;
					}
			}
			if(any)
				break;
		}
	}else if(type == 3){
		for(int b = 0; b < blocks; b++){
			const unsigned char *p = src + b*16;
			for(int k = 0; k < 16; k++){
				unsigned int a = (p[k >> 1] >> ((k & 1) * 4)) & 0xF;
				if(a != 0xF) any = 1;
				if(a != 0 && a != 0xF) smooth = 1;
			}
			if(smooth)
				break;
		}
	}else if(type == 5){
		for(int b = 0; b < blocks; b++){
			const unsigned char *p = src + b*16;
			unsigned int a0 = p[0], a1 = p[1], av[8];
			av[0] = a0;
			av[1] = a1;
			if(a0 > a1){
				av[2] = (6*a0 + 1*a1)/7; av[3] = (5*a0 + 2*a1)/7;
				av[4] = (4*a0 + 3*a1)/7; av[5] = (3*a0 + 4*a1)/7;
				av[6] = (2*a0 + 5*a1)/7; av[7] = (1*a0 + 6*a1)/7;
			}else{
				av[2] = (4*a0 + 1*a1)/5; av[3] = (3*a0 + 2*a1)/5;
				av[4] = (2*a0 + 3*a1)/5; av[5] = (1*a0 + 4*a1)/5;
				av[6] = 0; av[7] = 0xFF;
			}
			unsigned long long bits = 0;
			for(int i = 0; i < 6; i++)
				bits |= (unsigned long long)p[2 + i] << (8*i);
			for(int k = 0; k < 16; k++){
				unsigned int a = av[(bits >> (3*k)) & 7];
				if(a != 0xFF) any = 1;
				if(a != 0 && a != 0xFF) smooth = 1;
			}
			if(smooth)
				break;
		}
	}

	if(hasAlpha) *hasAlpha = any;
	if(hasSmoothAlpha) *hasSmoothAlpha = smooth;
}

// --- Colour / platform conversions (raster.cpp:226-338) --------------------
inline void
miniConvRGBA8888fromRGBA8888(unsigned char *out, const unsigned char *in)
{
	out[0] = in[0];
	out[1] = in[1];
	out[2] = in[2];
	out[3] = in[3];
}

inline void
miniConvBGRA8888fromRGBA8888(unsigned char *out, const unsigned char *in)
{
	out[2] = in[0];
	out[1] = in[1];
	out[0] = in[2];
	out[3] = in[3];
}

inline void
miniConvRGBA8888fromRGB888(unsigned char *out, const unsigned char *in)
{
	out[0] = in[0];
	out[1] = in[1];
	out[2] = in[2];
	out[3] = 0xFF;
}

inline void
miniConvBGRA8888fromRGB888(unsigned char *out, const unsigned char *in)
{
	out[2] = in[0];
	out[1] = in[1];
	out[0] = in[2];
	out[3] = 0xFF;
}

inline void
miniConvRGB888fromRGB888(unsigned char *out, const unsigned char *in)
{
	out[0] = in[0];
	out[1] = in[1];
	out[2] = in[2];
}

inline void
miniConvBGR888fromRGB888(unsigned char *out, const unsigned char *in)
{
	out[2] = in[0];
	out[1] = in[1];
	out[0] = in[2];
}

inline void
miniConvARGB1555fromARGB1555(unsigned char *out, const unsigned char *in)
{
	out[0] = in[0];
	out[1] = in[1];
}

inline void
miniConvARGB1555fromRGB555(unsigned char *out, const unsigned char *in)
{
	out[0] = in[0];
	out[1] = in[1] | 0x80;
}

inline void
miniConvRGBA5551fromARGB1555(unsigned char *out, const unsigned char *in)
{
	unsigned int r, g, b, a;
	a = (in[1]>>7) & 1;
	r = (in[1]>>2) & 0x1F;
	g = (in[1]&3)<<3 | ((in[0]>>5)&7);
	b = in[0] & 0x1F;
	out[0] = a | b<<1 | g<<6;
	out[1] = g>>2 | r<<3;
}

inline void
miniConvARGB1555fromRGBA5551(unsigned char *out, const unsigned char *in)
{
	unsigned int r, g, b, a;
	a = in[0] & 1;
	b = (in[0]>>1) & 0x1F;
	g = (in[1]&7)<<2 | ((in[0]>>6)&3);
	r = (in[1]>>3) & 0x1F;
	out[0] = b | g<<5;
	out[1] = g>>3 | r<<2 | a<<7;
}

inline void
miniConvRGBA8888fromARGB1555(unsigned char *out, const unsigned char *in)
{
	unsigned int r, g, b, a;
	a = (in[1]>>7) & 1;
	r = (in[1]>>2) & 0x1F;
	g = (in[1]&3)<<3 | ((in[0]>>5)&7);
	b = in[0] & 0x1F;
	out[0] = r*0xFF/0x1f;
	out[1] = g*0xFF/0x1f;
	out[2] = b*0xFF/0x1f;
	out[3] = a*0xFF;
}

inline void
miniConvABGR1555fromARGB1555(unsigned char *out, const unsigned char *in)
{
	unsigned int r, b;
	r = (in[1]>>2) & 0x1F;
	b = in[0] & 0x1F;
	out[1] = (in[1]&0x83) | b<<2;
	out[0] = (in[0]&0xE0) | r;
}

// --- Palette expand / copy / unpalettize -----------------------------------
// MINI's TXD PAL4 order: even pixel = HIGH nibble (miniraster.cpp:621-624).
// NOTE: raster.cpp's expandPal4 uses the opposite order; that differing path is
// kept byte-identical via miniExpandPal4Lo below and is a documented open
// question (needs a real PAL4 texture to settle), not changed here.
inline void
miniExpandPal4(unsigned char *dst, unsigned int dststride,
               const unsigned char *src, unsigned int srcstride, int w, int h)
{
	for(int y = 0; y < h; y++)
		for(int x = 0; x < w/2; x++){
			dst[y*dststride + x*2 + 0] = src[y*srcstride + x] >> 4;
			dst[y*dststride + x*2 + 1] = src[y*srcstride + x] & 0xF;
		}
}

// raster.cpp:341-348 expandPal4 order: even pixel = LOW nibble.
inline void
miniExpandPal4Lo(unsigned char *dst, unsigned int dststride,
                 const unsigned char *src, unsigned int srcstride, int w, int h)
{
	for(int y = 0; y < h; y++)
		for(int x = 0; x < w/2; x++){
			dst[y*dststride + x*2 + 0] = src[y*srcstride + x] & 0xF;
			dst[y*dststride + x*2 + 1] = src[y*srcstride + x] >> 4;
		}
}

inline void
miniCopyPal8(unsigned char *dst, unsigned int dststride,
             const unsigned char *src, unsigned int srcstride, int w, int h)
{
	// Contiguous index planes (the TXD native case: stride == width) keep the
	// original bulk memcpy; the per-byte loop only serves the strided case.
	if(dststride == (unsigned int)w && srcstride == (unsigned int)w){
		memcpy(dst, src, (size_t)w*h);
		return;
	}
	for(int y = 0; y < h; y++)
		for(int x = 0; x < w; x++)
			dst[y*dststride + x] = src[y*srcstride + x];
}

// One index byte per pixel -> 32-bit RGBA. This is Image::unpalettize with
// forceAlpha=true (what convertTo32() uses for depth 4/8), so alpha always
// comes from the palette and the result is always 32-bit.
inline void
miniUnpalettizeRGBA(unsigned char *dst, unsigned int dststride,
                    const unsigned char *src, unsigned int srcstride,
                    const unsigned char *palette, int w, int h)
{
	for(int y = 0; y < h; y++){
		const unsigned char *p = src + y*srcstride;
		unsigned char *np = dst + y*dststride;
		for(int x = 0; x < w; x++){
			np[0] = palette[*p*4+0];
			np[1] = palette[*p*4+1];
			np[2] = palette[*p*4+2];
			np[3] = palette[*p*4+3];
			p++;
			np += 4;
		}
	}
}

// --- Downscale box filter (miniraster.cpp:487-504) -------------------------
// One 2:1 halving step. src is tightly packed 32-bit RGBA (stride = sw*4);
// dst is max(1,sw/2) x max(1,sh/2) RGBA (stride = that width *4). Edge samples
// clamp to the last row/column, matching downscaleToFit for odd dimensions.
inline void
miniHalveRGBA(const unsigned char *src, int sw, int sh, unsigned char *dst)
{
	int nw = sw > 1 ? sw/2 : 1;
	int nh = sh > 1 ? sh/2 : 1;
	for(int y = 0; y < nh; y++){
		for(int x = 0; x < nw; x++){
			int r = 0, g = 0, b = 0, a = 0, n = 0;
			for(int dy = 0; dy < 2; dy++){
				int sy = y*2 + dy;
				if(sy >= sh) sy = sh-1;
				for(int dx = 0; dx < 2; dx++){
					int sx = x*2 + dx;
					if(sx >= sw) sx = sw-1;
					const unsigned char *p = src + (sy*sw + sx)*4;
					r += p[0]; g += p[1]; b += p[2]; a += p[3];
					n++;
				}
			}
			unsigned char *d = dst + (y*nw + x)*4;
			d[0] = r/n; d[1] = g/n; d[2] = b/n; d[3] = a/n;
		}
	}
}

// --- Raster row copies (miniraster.cpp rasterFromImage fast paths) ----------
// These are the exact byte moves used when the source Image format already
// matches the destination raster (or only needs the alpha byte added/dropped).
// Keeping them here lets the host test run the same code as the target.
inline void
miniCopyRGBA8888Row(unsigned char *dst, const unsigned char *src, int width)
{
	memcpy(dst, src, (size_t)width * 4);
}

inline void
miniCopyRGB888Row(unsigned char *dst, const unsigned char *src, int width)
{
	memcpy(dst, src, (size_t)width * 3);
}

// Opaque 32-bit source -> C888: keep R,G,B, drop alpha.
inline void
miniPackRGB888fromRGBA8888Row(unsigned char *dst, const unsigned char *src,
                              int width)
{
	for(int x = 0; x < width; x++){
		dst[0] = src[0];
		dst[1] = src[1];
		dst[2] = src[2];
		src += 4;
		dst += 3;
	}
}

// RGB888 source -> RGBA8888: add an opaque alpha byte.
inline void
miniExpandRGBA8888fromRGB888Row(unsigned char *dst, const unsigned char *src,
                                int width)
{
	for(int x = 0; x < width; x++){
		dst[0] = src[0];
		dst[1] = src[1];
		dst[2] = src[2];
		dst[3] = 0xFF;
		src += 3;
		dst += 4;
	}
}

// Merged Image::hasAlpha()/imageHasSmoothAlpha() scan. The old path scanned
// the image twice for 1-bit-alpha textures (hasAlpha, then smooth) and once
// for opaque ones; this is one pass. Semantics are byte-identical:
//   hasAlpha        : any alpha byte != 0xFF (32-bit), alpha bit clear
//                     (16-bit), or used palette alpha != 0xFF (8-bit)
//   hasSmoothAlpha  : any alpha outside {0x00, 0xFF}; only 32-bit images can
//                     produce it, matching the old imageHasSmoothAlpha()
inline void
miniImageAlphaFlags(const unsigned char *pixels, int width, int height,
                    int bpp, int stride, int depth,
                    const unsigned char *palette,
                    int *hasAlpha, int *hasSmoothAlpha)
{
	*hasAlpha = 0;
	*hasSmoothAlpha = 0;
	if(pixels == 0)
		return;

	if(depth == 32){
		int smooth = 0, any = 0;
		for(int y = 0; y < height && !smooth; y++){
			const unsigned char *line = pixels + y*stride;
			for(int x = 0; x < width; x++){
				unsigned a = line[3];
				if(a != 0xFF)
					any = 1;
				if(a != 0 && a != 0xFF){
					smooth = 1;
					break;
				}
				line += bpp;
			}
		}
		*hasAlpha = any;
		*hasSmoothAlpha = smooth;
	}else if(depth == 16){
		unsigned ret = 0xFF;
		for(int y = 0; y < height; y++){
			const unsigned char *line = pixels + y*stride;
			for(int x = 0; x < width; x++){
				ret &= line[1] & 0x80;
				line += bpp;
			}
		}
		*hasAlpha = ret != 0x80;
	}else if(depth <= 8 && palette){
		unsigned ret = 0xFF;
		for(int y = 0; y < height; y++){
			const unsigned char *line = pixels + y*stride;
			for(int x = 0; x < width; x++){
				ret &= palette[*line*4+3];
				line += bpp;
			}
		}
		*hasAlpha = ret != 0xFF;
	}
}

#endif
