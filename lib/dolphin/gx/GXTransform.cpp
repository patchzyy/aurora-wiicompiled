#include "gx.hpp"
#include <bit>
#include "__gx.h"
#include "dolphin/mtx/GeoTypes.h"

static inline void CacheProjectionVector(const f32* ptr, GXProjectionType type) {
  __gx->projType = type;
  for (int i = 0; i < 6; ++i) {
    __gx->projMtx[i] = ptr[i + 1];
  }
}

static void WriteTransform(u32 value, u32 bytes) {
  if (g_guestRegisterWriter) g_guestRegisterWriter(value, bytes);
  else if (bytes == 1) GX_WRITE_U8(value);
  else if (bytes == 2) GX_WRITE_U16(value);
  else GX_WRITE_U32(value);
}

static void WriteProjection() {
  // XF bulk write: 6 params + projection type at 0x1020-0x1026
  WriteTransform(0x10, 1);
  WriteTransform(0x00061020, 4);
  for (int i = 0; i < 6; ++i) {
    WriteTransform(std::bit_cast<u32>(__gx->projMtx[i]), 4);
  }
  WriteTransform(__gx->projType, 4);
  __gx->bpSent = 0;
}

extern "C" {

void GXSetProjection(const void* mtx_, GXProjectionType type) {
  const auto& mtx = *reinterpret_cast<const aurora::Mat4x4<float>*>(mtx_);
  const f32 projVec[] = {
      static_cast<f32>(type == GX_ORTHOGRAPHIC),
      mtx[0][0],
      type == GX_ORTHOGRAPHIC ? mtx[0][3] : mtx[0][2],
      mtx[1][1],
      type == GX_ORTHOGRAPHIC ? mtx[1][3] : mtx[1][2],
      mtx[2][2],
      mtx[2][3],
  };
  CacheProjectionVector(projVec, type);

  WriteProjection();
}

void GXSetProjectionv(const f32* ptr) {
  CHECK(ptr != nullptr, "null projection vector");

  const GXProjectionType type = ptr[0] == 0.0f ? GX_PERSPECTIVE : GX_ORTHOGRAPHIC;
  CacheProjectionVector(ptr, type);

  WriteProjection();
}

void GXLoadPosMtxImm(const void* mtx_, u32 id) {
  CHECK(id >= GX_PNMTX0 && id <= GX_PNMTX9, "invalid pn mtx {}", static_cast<int>(id));
  const auto* mtx = reinterpret_cast<const f32*>(mtx_);

  WriteTransform(0x10, 1);
  WriteTransform((id * 4) | 0xB0000, 4);
  for (int i = 0; i < 12; i++) {
    WriteTransform(std::bit_cast<u32>(mtx[i]), 4);
  }
}

void GXLoadPosMtxIndx(u16 mtxIndx, u32 id) {
  CHECK(id >= GX_PNMTX0 && id <= GX_PNMTX9, "invalid pn mtx {}", static_cast<int>(id));

  WriteTransform(GX_LOAD_INDX_A, 1);
  WriteTransform(mtxIndx, 2);
  WriteTransform((11u << 12) | id * 4, 2);
}

void GXLoadNrmMtxImm(const void* mtx_, u32 id) {
  CHECK(id >= GX_PNMTX0 && id <= GX_PNMTX9, "invalid pn mtx {}", static_cast<int>(id));
  const auto* mtx = reinterpret_cast<const f32*>(mtx_);

  WriteTransform(0x10, 1);
  WriteTransform((id * 3 + 0x400) | 0x80000, 4);
  // Write 3x3 from 3x4 matrix (skip translation column)
  WriteTransform(std::bit_cast<u32>(mtx[0]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[1]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[2]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[4]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[5]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[6]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[8]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[9]), 4);
  WriteTransform(std::bit_cast<u32>(mtx[10]), 4);
}

void GXSetCurrentMtx(u32 id) {
  CHECK(id >= GX_PNMTX0 && id <= GX_PNMTX9, "invalid pn mtx {}", id);
  SET_REG_FIELD(0, __gx->matIdxA, 6, 0, id);
  __GXSetMatrixIndex(GX_VA_PNMTXIDX);
}

void GXLoadTexMtxImm(const void* mtx_, u32 id, GXTexMtxType type) {
  CHECK((id >= GX_TEXMTX0 && id <= GX_IDENTITY) || (id >= GX_PTTEXMTX0 && id <= GX_PTIDENTITY), "invalid tex mtx {}",
        id);

  u32 addr;
  if (id >= GX_PTTEXMTX0) {
    addr = (id - GX_PTTEXMTX0) * 4 + 0x500;
    CHECK(type == GX_MTX3x4, "invalid pt mtx type {}", underlying(type));
  } else {
    addr = id * 4;
  }

  u32 count = (type == GX_MTX2x4) ? 8 : 12;
  u32 reg = addr | ((count - 1) << 16);

  WriteTransform(0x10, 1);
  WriteTransform(reg, 4);

  const auto* mtx = reinterpret_cast<const f32*>(mtx_);
  for (u32 i = 0; i < count; i++) {
    WriteTransform(std::bit_cast<u32>(mtx[i]), 4);
  }
}

namespace {
// GXSetZScaleOffset state; the defaults reproduce the plain 24-bit depth mapping.
f32 sZScale = 1.6777215e7f;
f32 sZOffset = 0.0f;
} // namespace

void GXSetViewport(float left, float top, float width, float height, float nearZ, float farZ) {
  GXSetViewportJitter(left, top, width, height, nearZ, farZ, 1);
}

void GXSetViewportJitter(float left, float top, float width, float height, float nearZ, float farZ, u32 field) {
  float sx;
  float sy;
  float sz;
  float ox;
  float oy;
  float oz;
  float zmin;
  float zmax;

  if (field == 0) {
    top -= 0.5f;
  }

  sx = width / 2.0f;
  sy = -height / 2.0f;
  ox = 342.0f + (left + width / 2.0f);
  oy = 342.0f + (top + height / 2.0f);
  zmin = sZScale * nearZ;
  zmax = sZScale * farZ;
  sz = zmax - zmin;
  oz = zmax + sZOffset;

  __gx->vpLeft = left;
  __gx->vpTop = top;
  __gx->vpWd = width;
  __gx->vpHt = height;
  __gx->vpNearz = nearZ;
  __gx->vpFarz = farZ;

  WriteTransform(0x10, 1);
  WriteTransform(0x0005101A, 4);
  WriteTransform(std::bit_cast<u32>(sx), 4);
  WriteTransform(std::bit_cast<u32>(sy), 4);
  WriteTransform(std::bit_cast<u32>(sz), 4);
  WriteTransform(std::bit_cast<u32>(ox), 4);
  WriteTransform(std::bit_cast<u32>(oy), 4);
  WriteTransform(std::bit_cast<u32>(oz), 4);
  __gx->bpSent = 0;
}

void GXProject(f32 x, f32 y, f32 z, const f32 mtx[3][4], const f32* pm, const f32* vp, f32* sx,
               f32* sy, f32* sz) {
  Vec peye;
  f32 xc;
  f32 yc;
  f32 zc;
  f32 wc;

  peye.x = mtx[0][3] + ((mtx[0][2] * z) + ((mtx[0][0] * x) + (mtx[0][1] * y)));
  peye.y = mtx[1][3] + ((mtx[1][2] * z) + ((mtx[1][0] * x) + (mtx[1][1] * y)));
  peye.z = mtx[2][3] + ((mtx[2][2] * z) + ((mtx[2][0] * x) + (mtx[2][1] * y)));
  if (pm[0] == 0.0f) {
    xc = (peye.x * pm[1]) + (peye.z * pm[2]);
    yc = (peye.y * pm[3]) + (peye.z * pm[4]);
    zc = pm[6] + (peye.z * pm[5]);
    wc = 1.0f / -peye.z;
  } else {
    xc = pm[2] + (peye.x * pm[1]);
    yc = pm[4] + (peye.y * pm[3]);
    zc = pm[6] + (peye.z * pm[5]);
    wc = 1.0f;
  }
  *sx = (vp[2] / 2.0f) + (vp[0] + (wc * (xc * vp[2] / 2.0f)));
  *sy = (vp[3] / 2.0f) + (vp[1] + (wc * (-yc * vp[3] / 2.0f)));
  *sz = vp[5] + (wc * (zc * (vp[5] - vp[4])));
}

// TODO GXLoadNrmMtxImm3x3
void GXLoadNrmMtxIndx3x3(u16 mtxIndx, u32 id) {
  CHECK(id >= GX_PNMTX0 && id <= GX_PNMTX9, "invalid pn mtx {}", static_cast<int>(id));

  WriteTransform(GX_LOAD_INDX_B, 1);
  WriteTransform(mtxIndx, 2);
  WriteTransform((8u << 12) | (id * 3 + 0x400), 2);
}

// TODO GXLoadTexMtxIndx
void GXSetZScaleOffset(f32 scale, f32 offset) {
  sZOffset = offset * 16777215.0f;
  sZScale = scale * 16777215.0f + 1.0f;
  const f32 zmin = __gx->vpNearz * sZScale;
  const f32 zmax = __gx->vpFarz * sZScale;

  WriteTransform(0x10, 1);
  WriteTransform(0x101C, 4);
  WriteTransform(std::bit_cast<u32>(zmax - zmin), 4);
  WriteTransform(0x10, 1);
  WriteTransform(0x101F, 4);
  WriteTransform(std::bit_cast<u32>(zmax + sZOffset), 4);
  __gx->bpSent = 0;
}
}
