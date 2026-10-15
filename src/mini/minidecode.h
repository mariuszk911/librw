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

#endif
