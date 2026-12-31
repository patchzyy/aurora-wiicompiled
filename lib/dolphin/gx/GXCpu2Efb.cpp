#include "gx.hpp"
#include "__gx.h"
#include "../../gfx/depth_peek.hpp"
#include "../../gfx/color_peek.hpp"
#include <atomic>

#include <dolphin/gx/GXAurora.h>
#include <dolphin/gx/GXCpu2Efb.h>

void GXPeekZ(u16 x, u16 y, u32* z) {
	if (z != nullptr && aurora::gfx::color_peek::read_depth(x, y, *z)) {
		return;
	}

  if (z != nullptr) {
    u32 value = 0;
    if (aurora::gfx::depth_peek::read_latest(x, y, value)) {
      *z = value;
    } else {
      *z = 0;
    }
  }

	aurora::gfx::depth_peek::request_snapshot();
}

namespace {
std::atomic<GXAlphaReadMode> sAlphaRead{GX_READ_NONE};
bool sPokeColorUpdate = true;
bool sPokeAlphaUpdate = true;
bool sDither = false;
u16 sBlend = 0;
GXCompare sAlphaFunc = GX_ALWAYS;
u8 sAlphaThreshold = 0;
bool sReplaceAlpha = false;
u8 sDstAlpha = 0;
GXCompare sDepthFunc = GX_ALWAYS;

bool alpha_passes(u8 alpha) {
  switch (sAlphaFunc) {
  case GX_NEVER: return false;
  case GX_LESS: return alpha < sAlphaThreshold;
  case GX_EQUAL: return alpha == sAlphaThreshold;
  case GX_LEQUAL: return alpha <= sAlphaThreshold;
  case GX_GREATER: return alpha > sAlphaThreshold;
  case GX_NEQUAL: return alpha != sAlphaThreshold;
  case GX_GEQUAL: return alpha >= sAlphaThreshold;
  default: return true;
  }
}
}

void GXPokeAlphaMode(GXCompare func, u8 threshold) {
  sAlphaFunc = func;
  sAlphaThreshold = threshold;
}

void GXPokeDither(GXBool dither) { sDither = dither != GX_FALSE; }

void GXPokeBlendMode(GXBlendMode mode, GXBlendFactor src, GXBlendFactor dst, GXLogicOp op) {
  sBlend = mode == GX_BM_NONE ? 0 : mode | (src << 2) | (dst << 5) | (op << 8);
}

void GXPokeDstAlpha(GXBool enable, u8 alpha) {
  sReplaceAlpha = enable != GX_FALSE;
  sDstAlpha = alpha;
}

void GXPokeZMode(GXBool compare, GXCompare func, GXBool update) {
  sDepthFunc = compare && update ? func : GX_NEVER;
}

void GXPokeColorUpdate(GXBool enable) { sPokeColorUpdate = enable != GX_FALSE; }

void GXPokeAlphaUpdate(GXBool enable) { sPokeAlphaUpdate = enable != GX_FALSE; }

static void poke_efb(u16 x, u16 y, u32 value, u8 flags) {
  GX_WRITE_AURORA(GX_AURORA_POKE_EFB);
  GX_WRITE_U16(x);
  GX_WRITE_U16(y);
  GX_WRITE_U32(value);
  GX_WRITE_U8(flags);
}

void GXPokeARGB(u16 x, u16 y, u32 color) {
  if (!alpha_passes(color >> 24)) return;
  // the fifo may drain after another setter. store the state with this pixel.
  const u8 flags = (sPokeColorUpdate ? 0 : GX_AURORA_POKE_SKIP_RGB) |
                   (sPokeAlphaUpdate ? 0 : GX_AURORA_POKE_SKIP_ALPHA) |
                   (sDither ? GX_AURORA_POKE_DITHER : 0) | (sBlend ? GX_AURORA_POKE_BLEND : 0) |
                   (sReplaceAlpha ? GX_AURORA_POKE_DST_ALPHA : 0);
  poke_efb(x, y, color, flags);
  if (sBlend) GX_WRITE_U16(sBlend);
  if (sReplaceAlpha) GX_WRITE_U8(sDstAlpha);
}

void GXPokeZ(u16 x, u16 y, u32 z) {
  if (sDepthFunc == GX_NEVER) return;
  const bool compare = sDepthFunc != GX_ALWAYS;
  poke_efb(x, y, z, GX_AURORA_POKE_DEPTH | (compare ? GX_AURORA_POKE_Z_COMPARE : 0));
  if (compare) GX_WRITE_U8(sDepthFunc);
}

void GXPokeAlphaRead(GXAlphaReadMode mode) {
	sAlphaRead.store(mode);
    __gx->alphaRead = mode;
}

void GXPeekARGB(u16 x, u16 y, u32* color) {
	if (color == nullptr) {
		return;
	}

	u8 rgba[4]{};
	aurora::gfx::color_peek::read(x, y, rgba);
	aurora::gfx::color_peek::request_snapshot();
	const auto mode = sAlphaRead.load();
	if (mode == GX_READ_00) {
		rgba[3] = 0;
	} else if (mode == GX_READ_FF) {
		rgba[3] = 255;
	}

	*color = (u32(rgba[3]) << 24) | (u32(rgba[0]) << 16) | (u32(rgba[1]) << 8) | rgba[2];
}
