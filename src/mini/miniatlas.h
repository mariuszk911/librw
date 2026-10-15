#ifndef __RW_MINIATLAS_H__
#define __RW_MINIATLAS_H__

//
// Runtime per-TXD texture atlas: pure packing/UV-transform math (Option B for the
// PiStorm3D draw-call bottleneck, see .kilo/plans/1791390000000-txd-runtime-atlas.md).
//
// `draw ≈ 60-85 us * glDrawElements` on PiStorm3D and binds/draws ≈ 0.96 (nearly
// every material range has its own texture), so the only way to cut draws is to
// put several textures into one page and merge by page. This header only lays out
// POT textures into page(s) and computes the UV transform each texture needs; it
// is dependency-light so the engine and tests/amigaos/miniatlas_test.cpp share it.
//
// `miniAtlasPack` shelves POT rectangles left-to-right, top-to-bottom, with a
// `pad` gutter between cells (page-edge bleeding), wrapping to a new shelf then a
// new page. Textures are placed in the given order. Returns the number of pages
// used, or -1 if any rectangle is invalid/too large or the layout needs more than
// `maxPages`.
//
// The host/68k unit test (miniatlas_test) pins the packing, the UV transform and
// the overflow/edge cases.
//

struct MiniAtlasRect {
	int page;
	int x, y, w, h;
	// Top-left UV of the cell and its size in UV units, for remapping a mesh's
	// texcoords as uv' = (u0 + u*du, v0 + v*dv). The atlas is used without
	// GL_REPEAT (tiled/out-of-range UVs are not atlased).
	float u0, v0, du, dv;
};

inline int
miniAtlasPack(const int *ws, const int *hs, int n, int pageSize, int pad,
              int maxPages, MiniAtlasRect *out)
{
	int i;
	int page = 0;
	int shelfX = 0, shelfY = 0, shelfH = 0;

	if(n <= 0 || pageSize <= 0 || maxPages <= 0)
		return -1;

	for(i = 0; i < n; i++){
		int w = ws[i];
		int h = hs[i];

		if(w <= 0 || h <= 0 || w > pageSize || h > pageSize)
			return -1;

		// Wrap to a new shelf if this cell would leave the page width.
		if(shelfX + w > pageSize){
			shelfY += shelfH + pad;
			shelfX = 0;
			shelfH = 0;
		}
		// Wrap to a new page if the shelf would leave the page height.
		if(shelfY + h > pageSize){
			page++;
			shelfX = 0;
			shelfY = 0;
			shelfH = 0;
			if(page >= maxPages)
				return -1;
		}

		out[i].page = page;
		out[i].x = shelfX;
		out[i].y = shelfY;
		out[i].w = w;
		out[i].h = h;
		out[i].u0 = (float)shelfX / (float)pageSize;
		out[i].v0 = (float)shelfY / (float)pageSize;
		out[i].du = (float)w / (float)pageSize;
		out[i].dv = (float)h / (float)pageSize;

		shelfX += w + pad;
		if(h > shelfH)
			shelfH = h;
	}

	return page + 1;
}

#endif // __RW_MINIATLAS_H__
