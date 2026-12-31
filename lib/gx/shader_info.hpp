#pragma once

#include "blended_fields.hpp"
#include "gx.hpp"

#include <array>

namespace aurora::gx {
// where the parts of a draw's uniform block start, in vec4s. zero means the draw doesn't have that part.
struct UniformLayout {
  u8 line = 0;
  u8 proj = 0;
  u8 posTexMtxs = 0;
  u8 nrmMtxs = 0;
  std::array<u8, MaxTevRegs> tevRegs{};
  u8 depthPlane = 0;
  u8 lights = 0;
  u8 lightState = 0;
  std::array<u8, MaxColorChannels> ambColors{};
  std::array<u8, MaxColorChannels> matColors{};
  std::array<u8, MaxKColors> kcolors{};
  u8 ptTexMtxs = 0;
  u8 fog = 0;
  u8 zTexture = 0;
  u8 texCoordScales = 0;
  u8 indTexMtxs = 0;
  std::array<u8, MaxTextures> textures{};
  u32 size = 0;
};

ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
// follows the order fill_uniform writes in
UniformLayout build_uniform_layout(const ShaderConfig& config, const ShaderInfo& info) noexcept;
gfx::Range build_uniform(const ShaderInfo& info) noexcept;
// Builds the block in `scratch` and stages a copy, for callers that read it back: the frame's
// staging memory is write-combined and very slow to read. `fields` receives what of it can be blended.
gfx::Range build_uniform(const ShaderInfo& info, const ShaderConfig& config, ByteBuffer& scratch,
                         BlendedFields& fields) noexcept;
// whether build_uniform writes the same block for both, as long as the GX state stays the same.
inline bool same_uniform_block(const ShaderInfo& a, const ShaderInfo& b) noexcept {
  return a.uniformSize == b.uniformSize && a.lineMode == b.lineMode && a.loadsTevReg == b.loadsTevReg &&
         a.lightingEnabled == b.lightingEnabled && a.sampledColorChannels == b.sampledColorChannels &&
         a.sampledKColors == b.sampledKColors && a.usesPTTexMtx.any() == b.usesPTTexMtx.any() &&
         a.usesFog == b.usesFog && a.usesZTexture == b.usesZTexture &&
         a.remapsDepth == b.remapsDepth &&
         a.usedIndTexMtxs.any() == b.usedIndTexMtxs.any() && a.sampledTextures == b.sampledTextures;
}
u8 color_channel(GXChannelID id) noexcept;

constexpr bool is_alpha_bump_channel(GXChannelID id) noexcept { return id == GX_ALPHA_BUMP || id == GX_ALPHA_BUMPN; }
constexpr bool is_emboss_texgen(GXTexGenType type) noexcept { return type >= GX_TG_BUMP0 && type <= GX_TG_BUMP7; }
// vertex colors are packed in order: a lone CLR1 feeds channel 0. GX_VA_NULL is a missing color, which reads white.
GXAttr vertex_color_attr(const ShaderConfig& config, u32 channel) noexcept;
bool has_binormals(const ShaderConfig& config) noexcept;
bool uses_texture_sample(const TevStage& stage) noexcept;

// which TEV registers hold a clamped value. The others wrap to 8 bits when read as a, b or c.
struct TevNormalized {
  std::array<bool, MaxTevRegs> color{};
  std::array<bool, MaxTevRegs> alpha{};

  bool test(GXTevColorArg arg) const noexcept;
  bool test(GXTevAlphaArg arg) const noexcept;
};
}; // namespace aurora::gx
