#include "uber_shader.hpp"

#include "../webgpu/gpu.hpp"
#include "shader_common.hpp"
#include "shader_module_cache.hpp"

#include <algorithm>
#include <string_view>

#include <tracy/Tracy.hpp>

namespace aurora::gx {
namespace {
constexpr Module Log{"aurora::gfx::gx"};

// word indices into UberConfig. The shader gets them as constants of the same name.
constexpr u32 CfgVertex = 0;
constexpr u32 CfgVertexOffsets = 1;
constexpr u32 CfgFragment = 2;
constexpr u32 CfgSharedOffsets = 3;
constexpr u32 CfgTevRegOffsets = 4;
constexpr u32 CfgPixelOffsets = 5;
constexpr u32 CfgAlphaCompare = 6;
constexpr u32 CfgChannels = 8;
constexpr u32 CfgChannelOffsets = 10;
constexpr u32 CfgIndStages = 12;
constexpr u32 CfgTexgens = 16;
constexpr u32 CfgAttrs = 24;
constexpr u32 CfgStages = 48;
constexpr u32 CfgStageWords = 6;
static_assert(CfgChannelOffsets == CfgChannels + MaxColorChannels / 2);
static_assert(CfgTexgens == CfgIndStages + MaxIndStages);
static_assert(CfgAttrs == CfgTexgens + MaxTexCoord);
static_assert(CfgStages >= CfgAttrs + GX_VA_TEX7 + 1);
static_assert(UberConfigWords == CfgStages + CfgStageWords * MaxTevStages && UberConfigWords % 4 == 0);

constexpr u32 SwapIdentity = 0xE4;
constexpr u32 KonstRgb = 4;

enum class TexgenType : u8 { Projected, Affine, Srtg, Emboss };
enum class TexgenSource : u8 { Default, TexCoord, Position, Vector, Color };
enum class TexgenMatrix : u8 { Identity, Fixed, PerVertex };
enum class RasterInput : u8 { Color0, Color1, Bump, BumpN };
enum class IndirectMatrix : u8 { None, Full, S, T };
enum class FogCurve : u8 { None, Linear, Exp, Exp2, RevExp, RevExp2 };

// fills a word from the low bit up. The shader reads the fields back with field() and flag().
class FieldWriter {
public:
  FieldWriter& put(u32 value, u32 width) noexcept {
    CHECK(value >> width == 0, "{} does not fit in {} bits", value, width);
    m_word |= (value & ((1u << width) - 1u)) << m_used;
    m_used += width;
    return *this;
  }
  operator u32() const noexcept { return m_word; }

private:
  u32 m_word = 0;
  u32 m_used = 0;
};

u32 pack_attr(GXAttr attr, const AttrConfig& mapping) noexcept {
  if (mapping.attrType == GX_NONE) {
    return 0;
  }
  const bool matrixIndex = attr < GX_VA_POS;
  const bool color = attr == GX_VA_CLR0 || attr == GX_VA_CLR1;
  if (!matrixIndex && mapping.compType > (color ? GX_RGBA8 : GX_F32)) {
    UNLIKELY FATAL("unimplemented component type {} for vtx attr {}", mapping.compType, underlying(attr));
  }
  const bool indexed = mapping.attrType != GX_DIRECT;
  return FieldWriter{}
      .put(mapping.attrType, 2)
      .put(matrixIndex ? 0 : mapping.compType, 3)
      .put(std::min<u32>(mapping.cnt, 3), 2)
      .put(indexed && mapping.le, 1)
      .put(mapping.nbt3, 1)
      .put(matrixIndex ? 0 : mapping.frac, 5)
      .put(mapping.offset, 8)
      .put(mapping.stride, 8);
}

u32 pack_channel(const ShaderConfig& config, u32 channel) noexcept {
  const auto& cc = config.colorChannels[channel];
  const auto& cca = config.colorChannels[channel + GX_ALPHA0];
  const auto readsVertex = [](const ColorChannelConfig& c) {
    return c.matSrc == GX_SRC_VTX || (c.lightingEnabled && c.ambSrc == GX_SRC_VTX);
  };
  const auto attr = readsVertex(cc) || readsVertex(cca) ? vertex_color_attr(config, channel) : GX_VA_NULL;
  return FieldWriter{}
      .put(1, 1)
      .put(cc.lightingEnabled, 1)
      .put(cca.lightingEnabled, 1)
      .put(cc.attnFn, 2)
      .put(cc.diffFn, 2)
      .put(cca.attnFn, 2)
      .put(cca.diffFn, 2)
      .put(attr == GX_VA_NULL ? 0 : attr, 5); // white without one
}

u32 pack_texgen(const ShaderConfig& config, const ShaderInfo& info, u32 idx) noexcept {
  const auto& tcg = config.tcgs[idx];
  if (is_emboss_texgen(tcg.type)) {
    return FieldWriter{}
        .put(underlying(TexgenType::Emboss), 2)
        .put(0, 3)
        .put(tcg.type - GX_TG_BUMP0, 5)
        .put(has_binormals(config) ? 0 : 3, 2)
        .put(0, 4)
        .put(tcg.embossSrc, 5);
  }

  auto type = TexgenType::Projected;
  switch (tcg.type) {
    DEFAULT_FATAL("invalid texgen type {}", underlying(tcg.type));
  case GX_TG_MTX3x4:
    break;
  case GX_TG_MTX2x4:
    type = TexgenType::Affine;
    break;
  case GX_TG_SRTG:
    type = TexgenType::Srtg;
    break;
  }

  // a texgen fed by an earlier one starts from what that one read, not from its result
  auto src = tcg.src;
  bool inputFormAB11 = tcg.inputFormAB11;
  for (u32 at = idx; src >= GX_TG_TEXCOORD0 && src <= GX_TG_TEXCOORD6;) {
    const u32 from = src - GX_TG_TEXCOORD0;
    if (from >= at) {
      src = GX_MAX_TEXGENSRC;
      break;
    }
    at = from;
    src = config.tcgs[at].src;
    inputFormAB11 |= config.tcgs[at].inputFormAB11;
  }

  auto source = TexgenSource::Default;
  u32 input = 0;
  u32 slice = 0;
  if (src >= GX_TG_TEX0 && src <= GX_TG_TEX7) {
    source = TexgenSource::TexCoord;
    input = GX_VA_TEX0 + (src - GX_TG_TEX0);
  } else if (src == GX_TG_POS) {
    source = TexgenSource::Position;
  } else if (src == GX_TG_NRM || src == GX_TG_BINRM || src == GX_TG_TANGENT) {
    source = TexgenSource::Vector;
    input = GX_VA_NRM;
    slice = src - GX_TG_NRM;
    if (slice != 0 && !has_binormals(config)) {
      slice = 3;
    }
  } else if (src == GX_TG_COLOR0 || src == GX_TG_COLOR1) {
    source = TexgenSource::Color;
    input = src - GX_TG_COLOR0;
  }

  auto matrix = TexgenMatrix::Identity;
  u32 matrixIdx = 0;
  if (info.indexAttr.test(GX_VA_TEX0MTXIDX + idx)) {
    matrix = TexgenMatrix::PerVertex;
  } else if (tcg.mtx != GX_IDENTITY) {
    matrix = TexgenMatrix::Fixed;
    matrixIdx = tcg.mtx / 3;
  }

  return FieldWriter{}
      .put(underlying(type), 2)
      .put(underlying(source), 3)
      .put(input, 5)
      .put(slice, 2)
      .put(inputFormAB11, 1)
      .put(tcg.normalize, 1)
      .put(underlying(matrix), 2)
      .put(matrixIdx, 5)
      .put(tcg.postMtx == GX_PTIDENTITY ? 0 : (tcg.postMtx - GX_PTTEXMTX0) / 3 + 1, 5);
}

bool is_projected(const ShaderConfig& config, u32 texCoord) noexcept {
  return texCoord < MaxTexCoord && config.tcgs[texCoord].type == GX_TG_MTX3x4;
}

u32 pack_ind_stage(const ShaderConfig& config, const UniformLayout& layout, u32 idx) noexcept {
  const auto& stage = config.indStages[idx];
  const u32 texCoord = underlying(stage.texCoordId);
  const u32 texMap = underlying(stage.texMapId);
  CHECK(texCoord < MaxTexCoord && texMap < MaxTextures, "invalid texture {} or texcoord {} for indirect stage {}",
        texMap, texCoord, idx);
  if (stage.scaleS > GX_ITS_256 || stage.scaleT > GX_ITS_256) {
    UNLIKELY FATAL("unhandled indirect scale {} {}", underlying(stage.scaleS), underlying(stage.scaleT));
  }
  return FieldWriter{}
      .put(texCoord, 3)
      .put(is_projected(config, texCoord), 1)
      .put(texMap, 3)
      .put(layout.textures[texMap % MaxTextures], 8)
      .put(stage.scaleS, 4)
      .put(stage.scaleT, 4);
}

u32 pack_swap(const TevSwap& swap) noexcept {
  return FieldWriter{}.put(swap.red, 2).put(swap.green, 2).put(swap.blue, 2).put(swap.alpha, 2);
}

// either a constant in eighths, or a konst color in the uniform block and the component to replicate.
u32 pack_konst(u32 sel, bool alpha, const UniformLayout& layout) noexcept {
  if (sel <= GX_TEV_KCSEL_1_8) {
    return FieldWriter{}.put(0, 8).put(8 - sel, 4);
  }
  // unsourced selectors read as zero on hardware.
  if (sel < (alpha ? u32{GX_TEV_KASEL_K0_R} : u32{GX_TEV_KCSEL_K0}) || sel > GX_TEV_KCSEL_K3_A) {
    return 0;
  }
  return FieldWriter{}
      .put(layout.kcolors[sel % MaxKColors], 8)
      .put(sel < GX_TEV_KCSEL_K0_R ? KonstRgb : (sel - GX_TEV_KCSEL_K0_R) / MaxKColors, 4);
}

u32 pack_tev_op(const TevOp& op) noexcept {
  if (op.op > GX_TEV_SUB && (op.op < GX_TEV_COMP_R8_GT || op.op > GX_TEV_COMP_RGB8_EQ)) {
    UNLIKELY FATAL("unimplemented tev op {}", underlying(op.op));
  }
  if (op.bias >= GX_MAX_TEVBIAS || op.scale >= GX_MAX_TEVSCALE) {
    UNLIKELY FATAL("invalid tev bias {} or scale {}", underlying(op.bias), underlying(op.scale));
  }
  return FieldWriter{}.put(op.op, 4).put(op.bias, 2).put(op.scale, 2).put(op.clamp, 1).put(op.outReg, 2);
}

// coordinates wrap to a power of two in S17.7 texels. 16 bits that sign-extend to a mask keeping everything, a wrapped
// coordinate or nothing.
u32 wrap_mask(GXIndTexWrap wrap) noexcept {
  switch (wrap) {
  case GX_ITW_OFF:
    return 0xFFFF;
  case GX_ITW_256:
  case GX_ITW_128:
  case GX_ITW_64:
  case GX_ITW_32:
  case GX_ITW_16:
    return ((256u << 7) >> (wrap - GX_ITW_256)) - 1;
  case GX_ITW_0:
    return 0;
  default:
    FATAL("unhandled indirect wrap {}", underlying(wrap));
  }
}

void pack_tev_stage(u32* out, const ShaderConfig& config, const UniformLayout& layout, const TevNormalized& normalized,
                    u32 idx) noexcept {
  const auto& stage = config.tevStages[idx];
  const auto& color = stage.colorPass;
  const auto& alpha = stage.alphaPass;
  const u32 texCoord = underlying(stage.texCoordId);
  const u32 texMap = underlying(stage.texMapId);
  const bool hasTexture = stage.texMapId != GX_TEXMAP_NULL;
  const bool hasTexCoord = stage.texCoordId != GX_TEXCOORD_NULL;
  const bool hasIndStage = stage.indTexStage < config.numIndStages;
  const bool usesCoordState = tev_stage_uses_coord_state(config, idx);
  const bool samples =
      uses_texture_sample(stage) || (config.zTextureOp != GX_ZT_DISABLE && idx == config.tevStageCount - 1);
  if (samples) {
    CHECK(texMap < MaxTextures, "invalid texture {} for stage {}", texMap, idx);
    CHECK(texCoord < MaxTexCoord, "unmapped texcoord for stage {}", idx);
  }

  const bool usesRaster =
      std::ranges::any_of(std::array{color.a, color.b, color.c, color.d},
                          [](GXTevColorArg arg) { return arg == GX_CC_RASC || arg == GX_CC_RASA; }) ||
      std::ranges::any_of(std::array{alpha.a, alpha.b, alpha.c, alpha.d},
                          [](GXTevAlphaArg arg) { return arg == GX_CA_RASA; });
  bool hasRaster = usesRaster && stage.channelId != GX_COLOR_ZERO && stage.channelId != GX_COLOR_NULL;
  auto raster = RasterInput::Color0;
  if (hasRaster) {
    if (is_alpha_bump_channel(stage.channelId)) {
      raster = stage.channelId == GX_ALPHA_BUMPN ? RasterInput::BumpN : RasterInput::Bump;
      hasRaster = hasIndStage && stage.indTexAlphaSel != GX_ITBA_OFF;
    } else if (color_channel(stage.channelId) != 0) {
      raster = RasterInput::Color1;
    }
  }

  // inputs without a source become constants here, and alpha inputs use the code of the matching color one.
  const auto color_input = [&](GXTevColorArg arg) -> u32 {
    switch (arg) {
    case GX_CC_TEXC:
    case GX_CC_TEXA:
      return hasTexture ? arg : GX_CC_ONE;
    case GX_CC_RASC:
    case GX_CC_RASA:
      return hasRaster ? arg : GX_CC_ZERO;
    default:
      if (arg > GX_CC_ZERO) {
        UNLIKELY FATAL("invalid color arg {}", underlying(arg));
      }
      return arg;
    }
  };
  const auto alpha_input = [&](GXTevAlphaArg arg) {
    static constexpr std::array ColorArgs{GX_CC_APREV, GX_CC_A0,   GX_CC_A1,    GX_CC_A2,
                                          GX_CC_TEXA,  GX_CC_RASA, GX_CC_KONST, GX_CC_ZERO};
    if (arg > GX_CA_ZERO) {
      UNLIKELY FATAL("invalid alpha arg {}", underlying(arg));
    }
    return color_input(ColorArgs[arg]);
  };
  out[0] = FieldWriter{}
               .put(color_input(color.a), 4)
               .put(color_input(color.b), 4)
               .put(color_input(color.c), 4)
               .put(color_input(color.d), 4)
               .put(alpha_input(alpha.a), 4)
               .put(alpha_input(alpha.b), 4)
               .put(alpha_input(alpha.c), 4)
               .put(alpha_input(alpha.d), 4);

  // d never wraps
  out[1] = FieldWriter{}
               .put(pack_tev_op(stage.colorOp), 11)
               .put(pack_tev_op(stage.alphaOp), 11)
               .put(!normalized.test(color.a), 1)
               .put(!normalized.test(color.b), 1)
               .put(!normalized.test(color.c), 1)
               .put(!normalized.test(alpha.a), 1)
               .put(!normalized.test(alpha.b), 1)
               .put(!normalized.test(alpha.c), 1)
               .put(samples, 1)
               .put(usesCoordState, 1)
               .put(underlying(raster), 2);

  out[2] = FieldWriter{}
               .put(pack_konst(stage.kcSel, false, layout), 12)
               .put(pack_konst(stage.kaSel, true, layout), 12);

  out[3] = FieldWriter{}
               .put(texCoord % MaxTexCoord, 3)
               .put(is_projected(config, texCoord), 1)
               .put(texMap % MaxTextures, 3)
               .put(samples ? layout.textures[texMap % MaxTextures] : 0, 8)
               .put(pack_swap(config.tevSwapTable[stage.tevSwapTex]), 8)
               .put(pack_swap(config.tevSwapTable[stage.tevSwapRas]), 8);

  if (stage.indTexFormat >= GX_MAX_ITFORMAT) {
    UNLIKELY FATAL("unhandled indirect format {}", underlying(stage.indTexFormat));
  }
  static constexpr std::array<u32, GX_MAX_ITFORMAT> FormatShifts{0, 3, 4, 5};
  static constexpr std::array<u32, GX_MAX_ITFORMAT> BumpMasks{0xF8, 0xE0, 0xF0, 0xF8};
  auto matrix = IndirectMatrix::None;
  u32 matrixIdx = 0;
  if (hasIndStage) {
    if (stage.indTexMtxId >= GX_ITM_0 && stage.indTexMtxId <= GX_ITM_2) {
      matrix = IndirectMatrix::Full;
      matrixIdx = stage.indTexMtxId - GX_ITM_0;
    } else if (stage.indTexMtxId >= GX_ITM_S0 && stage.indTexMtxId <= GX_ITM_S2 && hasTexCoord) {
      matrix = IndirectMatrix::S;
      matrixIdx = stage.indTexMtxId - GX_ITM_S0;
    } else if (stage.indTexMtxId >= GX_ITM_T0 && stage.indTexMtxId <= GX_ITM_T2 && hasTexCoord) {
      matrix = IndirectMatrix::T;
      matrixIdx = stage.indTexMtxId - GX_ITM_T0;
    }
  }
  out[4] = FieldWriter{}
               .put(FormatShifts[stage.indTexFormat], 3)
               .put(stage.indTexBiasSel, 3) // one bit each for s, t and u
               .put(stage.indTexFormat == GX_ITF_8, 1)
               .put(stage.indTexStage, 2)
               .put(underlying(matrix), 2)
               .put(matrixIdx, 2)
               .put(stage.indTexAddPrev, 1)
               .put(hasTexCoord, 1)
               .put(stage.indTexAlphaSel, 2)
               .put(BumpMasks[stage.indTexFormat], 8);
  if (usesCoordState) {
    out[5] = FieldWriter{}.put(wrap_mask(stage.indTexWrapS), 16).put(wrap_mask(stage.indTexWrapT), 16);
  }
}

FogCurve fog_curve(u8 type) noexcept {
  switch (type) {
    DEFAULT_FATAL("invalid fog type {}", type);
  case GX_FOG_NONE:
    return FogCurve::None;
  case 1:
  case 3:
  case GX_FOG_PERSP_LIN:
  case 9:
  case 11:
  case GX_FOG_ORTHO_LIN:
    return FogCurve::Linear;
  case GX_FOG_PERSP_EXP:
  case GX_FOG_ORTHO_EXP:
    return FogCurve::Exp;
  case GX_FOG_PERSP_EXP2:
  case GX_FOG_ORTHO_EXP2:
    return FogCurve::Exp2;
  case GX_FOG_PERSP_REVEXP:
  case GX_FOG_ORTHO_REVEXP:
    return FogCurve::RevExp;
  case GX_FOG_PERSP_REVEXP2:
  case GX_FOG_ORTHO_REVEXP2:
    return FogCurve::RevExp2;
  }
}
} // namespace

UberConfig build_uber_config(const ShaderConfig& config, const ShaderInfo& info) noexcept {
  ZoneScoped;
  CHECK(config.tevStageCount > 0 && config.tevStageCount <= MaxTevStages, "invalid tev stage count {}",
        config.tevStageCount);
  if (config.attrs[GX_VA_POS].attrType == GX_NONE) {
    UNLIKELY FATAL("unmapped vtx attr {}", underlying(GX_VA_POS));
  }
  const u32 stageCount = std::clamp(config.tevStageCount, 1u, MaxTevStages);
  const auto layout = build_uniform_layout(config, info);
  UberConfig out{};

  out[CfgVertex] = FieldWriter{}
                       .put(config.vtxStride, 8)
                       .put(config.lineMode, 2)
                       .put(info.sampledTexCoords.to_ulong(), 8)
                       .put(info.lightingEnabled, 1)
                       .put(config.attrs[GX_VA_NRM].attrType != GX_NONE, 1);
  out[CfgVertexOffsets] =
      FieldWriter{}.put(layout.proj, 8).put(layout.posTexMtxs, 8).put(layout.nrmMtxs, 8).put(layout.ptTexMtxs, 8);
  out[CfgSharedOffsets] = FieldWriter{}
                              .put(layout.lights, 8)
                              .put(layout.lightState, 8)
                              .put(layout.texCoordScales, 8)
                              .put(layout.indTexMtxs, 8);
  out[CfgTevRegOffsets] = FieldWriter{}
                              .put(layout.tevRegs[0], 8)
                              .put(layout.tevRegs[1], 8)
                              .put(layout.tevRegs[2], 8)
                              .put(layout.tevRegs[3], 8);
  out[CfgPixelOffsets] =
      FieldWriter{}.put(layout.fog, 8).put(layout.zTexture, 8).put(layout.line, 8).put(layout.depthPlane, 8);

  for (u32 i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    out[CfgAttrs + i] = pack_attr(static_cast<GXAttr>(i), config.attrs[i]);
  }
  for (u32 i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (info.sampledColorChannels.test(i)) {
      out[CfgChannels + i] = pack_channel(config, i);
      out[CfgChannelOffsets + i] = FieldWriter{}
                                       .put(layout.ambColors[i], 8)
                                       .put(layout.matColors[i], 8)
                                       .put(layout.ambColors[i + GX_ALPHA0], 8)
                                       .put(layout.matColors[i + GX_ALPHA0], 8);
    }
  }
  for (u32 i = 0; i < MaxTexCoord; ++i) {
    if (info.sampledTexCoords.test(i)) {
      out[CfgTexgens + i] = pack_texgen(config, info, i);
    }
  }
  for (u32 i = 0; i < MaxIndStages; ++i) {
    if (info.usedIndStages.test(i)) {
      out[CfgIndStages + i] = pack_ind_stage(config, layout, i);
    }
  }

  TevNormalized normalized;
  for (u32 i = 0; i < stageCount; ++i) {
    const auto& stage = config.tevStages[i];
    pack_tev_stage(&out[CfgStages + i * CfgStageWords], config, layout, normalized, i);
    normalized.color[stage.colorOp.outReg] = stage.colorOp.clamp;
    normalized.alpha[stage.alphaOp.outReg] = stage.alphaOp.clamp;
  }

  const auto& lastStage = config.tevStages[stageCount - 1];
  const auto& alphaCompare = config.alphaCompare;
  out[CfgFragment] = FieldWriter{}
                         .put(stageCount, 5)
                         .put(info.usedIndStages.to_ulong(), 4)
                         .put(lastStage.colorOp.outReg, 2)
                         .put(lastStage.alphaOp.outReg, 2)
                         .put(!normalized.color[lastStage.colorOp.outReg], 1)
                         .put(!normalized.alpha[lastStage.alphaOp.outReg], 1)
                         .put(config.forceAlphaOne, 1)
                         .put(underlying(fog_curve(config.fogType)), 3)
                         .put((config.fogType & 0x08) != 0, 1)
                         .put(config.fogRangeEnabled, 1)
                         .put(config.zTextureOp == GX_ZT_ADD, 1)
                         .put(config.zTextureFormat, 2)
                         .put(static_cast<bool>(alphaCompare), 1)
                         .put(config.zTextureForFogOnly, 1);
  out[CfgAlphaCompare] = FieldWriter{}
                             .put(alphaCompare.comp0, 3)
                             .put(alphaCompare.ref0 & 0xFF, 8)
                             .put(alphaCompare.comp1, 3)
                             .put(alphaCompare.ref1 & 0xFF, 8)
                             .put(alphaCompare.op, 2);
  return out;
}

namespace {
constexpr std::string_view UberCommonSource = R"""(
@group(1) @binding(0)
var<uniform> ubuf: array<vec4u, uniform_block_vec4s>;

fn cfg(word: u32) -> u32 {
  return abuf[imm.uber_config + word];
}

fn field(word: u32, shift: u32, width: u32) -> u32 {
  return (word >> shift) & ((1u << width) - 1u);
}

fn flag(word: u32, bit: u32) -> bool {
  return ((word >> bit) & 1u) != 0u;
}

fn uniform_vec4(offset: u32) -> vec4f {
  return bitcast<vec4f>(ubuf[offset]);
}

fn uniform_mat3x4(offset: u32) -> mat3x4f {
  return mat3x4f(uniform_vec4(offset), uniform_vec4(offset + 1u), uniform_vec4(offset + 2u));
}

fn uniform_mat4x4(offset: u32) -> mat4x4f {
  return mat4x4f(uniform_vec4(offset), uniform_vec4(offset + 1u), uniform_vec4(offset + 2u), uniform_vec4(offset + 3u));
}

fn interstage_texcoord(v: VertexOutput, idx: u32) -> vec3f {
  var coord: vec3f;
  switch (idx) {
    case 0u { coord = v.tex0; }
    case 1u { coord = v.tex1; }
    case 2u { coord = v.tex2; }
    case 3u { coord = v.tex3; }
    case 4u { coord = v.tex4; }
    case 5u { coord = v.tex5; }
    case 6u { coord = v.tex6; }
    default { coord = v.tex7; }
  }
  return coord;
}
)""";

constexpr std::string_view UberVertexSource = R"""(
fn array_start(attr: u32) -> u32 {
  let idx = attr - attr_pos;
  switch (idx >> 2u) {
    case 0u { return imm.array_start0[idx & 3u]; }
    case 1u { return imm.array_start1[idx & 3u]; }
    default { return imm.array_start2[idx & 3u]; }
  }
}

// attribute words: type 2, component type 3, components 2, little endian 1, nbt3 1, frac 5, offset 8, stride 8
fn attr_component_size(desc: u32) -> u32 {
  return 1u << (field(desc, 2u, 3u) >> 1u);
}

// `slice` picks the normal, binormal or tangent, 3 is one the vertices do not have
fn attr_address(attr: u32, desc: u32, vidx: u32, vtx_stride: u32, slice: u32) -> u32 {
  let attr_type = field(desc, 0u, 2u);
  let direct = imm.vtx_start + vidx * vtx_stride + field(desc, 14u, 8u);
  let within = slice * 3u * attr_component_size(desc);
  if (attr_type == 1u) {
    return direct + within;
  }
  let slot = slice * field(desc, 8u, 1u);
  var idx: u32;
  if (attr_type == 2u) {
    idx = raw_fetch_u8_1(&vbuf, direct + slot);
  } else {
    idx = raw_fetch_u16_1(&vbuf, direct + slot * 2u, false);
  }
  return array_start(attr) + idx * field(desc, 22u, 8u) + within;
}

fn attr_component(p: ptr<storage, array<u32>>, byte_off: u32, desc: u32) -> f32 {
  let le = flag(desc, 7u);
  let raw = load_u32_raw(p, byte_off);
  var value: f32;
  switch (field(desc, 2u, 3u)) {
    case 0u { value = f32(raw & 0xFFu); }
    case 1u { value = f32(bitcast<i32>(raw << 24u) >> 24u); }
    case 2u { value = f32(bswap16(raw & 0xFFFFu, le)); }
    case 3u { value = f32(bitcast<i32>(bswap16(raw & 0xFFFFu, le) << 16u) >> 16u); }
    default { return bitcast<f32>(bswap32(raw, le)); }
  }
  return value * fixed_scale(field(desc, 9u, 5u));
}

fn attr_components(p: ptr<storage, array<u32>>, byte_off: u32, desc: u32) -> vec3f {
  let count = field(desc, 5u, 2u);
  let size = attr_component_size(desc);
  var value = vec3f(attr_component(p, byte_off, desc), 0.0, 0.0);
  if (count > 1u) {
    value.y = attr_component(p, byte_off + size, desc);
  }
  if (count > 2u) {
    value.z = attr_component(p, byte_off + size * 2u, desc);
  }
  return value;
}

fn attr_vec3(attr: u32, vidx: u32, vtx_stride: u32, slice: u32) -> vec3f {
  let desc = cfg(cfg_attrs + attr);
  let attr_type = field(desc, 0u, 2u);
  if (slice == 3u) {
    return vec3f(0.0);
  }
  if (attr_type == 0u) {
    // default normal, or an unset texcoord
    return vec3f(select(0.0, 1.0, attr == attr_nrm), 0.0, 0.0);
  }
  let byte_off = attr_address(attr, desc, vidx, vtx_stride, slice);
  if (attr_type == 1u) {
    return attr_components(&vbuf, byte_off, desc);
  }
  return attr_components(&abuf, byte_off, desc);
}

fn fetch_color(p: ptr<storage, array<u32>>, byte_off: u32, desc: u32) -> vec4f {
  let le = flag(desc, 7u);
  switch (field(desc, 2u, 3u)) {
    case 0u { return fetch_rgb565(p, byte_off, le); }
    case 1u { return fetch_rgb8(p, byte_off, le); }
    case 2u { return fetch_rgbx8(p, byte_off, le); }
    case 3u { return fetch_rgba4(p, byte_off, le); }
    case 4u { return fetch_rgba6(p, byte_off, le); }
    default { return fetch_rgba8(p, byte_off, le); }
  }
}

fn attr_color(attr: u32, vidx: u32, vtx_stride: u32) -> vec4f {
  let desc = cfg(cfg_attrs + attr);
  let byte_off = attr_address(attr, desc, vidx, vtx_stride, 0u);
  if (field(desc, 0u, 2u) == 1u) {
    return fetch_color(&vbuf, byte_off, desc);
  }
  return fetch_color(&abuf, byte_off, desc);
}

// matrix indices are always stored in the vertex itself
fn attr_matrix(desc: u32, vidx: u32, vtx_stride: u32) -> u32 {
  return (raw_fetch_u8_1(&vbuf, imm.vtx_start + vidx * vtx_stride + field(desc, 14u, 8u)) & 0x3Fu) / 3u;
}

fn position_matrix(vidx: u32, vtx_stride: u32) -> u32 {
  let desc = cfg(cfg_attrs);
  if (field(desc, 0u, 2u) == 0u) {
    return imm.current_pnmtx;
  }
  return attr_matrix(desc, vidx, vtx_stride);
}

// sums the lights in 8-bit steps like the hardware. `fns` is attenuation 2, diffuse 2
fn light_sum(fns: u32, light_mask: u32, lights: u32, mv_pos: vec3f, mv_nrm: vec3f) -> vec4i {
  let attn_fn = field(fns, 0u, 2u);
  let diff_fn = field(fns, 2u, 2u);
  var sum = vec4i(0);
  for (var bits = light_mask & 0xFFu; bits != 0u; bits &= bits - 1u) {
    let light = lights + firstTrailingBit(bits) * 5u;
    var ldir = uniform_vec4(light).xyz - mv_pos;
    let dist2 = dot(ldir, ldir);
    let dist = sqrt(dist2);
    var attn = 1.0;
    if (attn_fn == 2u) {
      ldir = select(mv_nrm, ldir / max(dist, 1e-20), dist > 0.0);
    } else {
      ldir = ldir / dist;
      let light_dir = uniform_vec4(light + 1u).xyz;
      let cos_att = uniform_vec4(light + 3u).xyz;
      var dist_att = uniform_vec4(light + 4u).xyz;
      if (attn_fn == 1u) {
        let cosine = max(0.0, dot(ldir, light_dir));
        let cos_attn = dot(cos_att, vec3f(1.0, cosine, cosine * cosine));
        let dist_attn = dot(dist_att, vec3f(1.0, dist, dist2));
        attn = max(0.0, cos_attn / dist_attn);
      } else {
        if (diff_fn != 0u) {
          dist_att = normalize(dist_att);
        }
        attn = select(0.0, max(0.0, dot(mv_nrm, light_dir)), dot(mv_nrm, ldir) >= 0.0);
        let cos_attn = dot(cos_att, vec3f(1.0, attn, attn * attn));
        let dist_attn = dot(dist_att, vec3f(1.0, attn, attn * attn));
        // A zero distance term saturates rather than dividing by zero.
        attn = select(select(0.0, 1.0, cos_attn > 0.0), max(0.0, cos_attn / dist_attn), dist_attn != 0.0);
      }
    }
    var diff = 1.0;
    if (diff_fn != 0u) {
      diff = dot(ldir, mv_nrm);
      if (diff_fn == 2u) {
        diff = max(0.0, diff);
      }
    }
    sum = sum + vec4i(round(attn * diff * uniform_vec4(light + 2u) * 255.0));
  }
  return sum;
}

// a color without a register comes from the vertex
fn channel_source(offset: u32, vtx_color: vec4f) -> vec4f {
  if (offset == 0u) {
    return vtx_color;
  }
  return uniform_vec4(offset);
}

// channel words: live 1, color lit 1, alpha lit 1, color light functions 4, alpha light functions 4, vertex color 5
fn channel_color(idx: u32, desc: u32, vidx: u32, vtx_stride: u32, mv_pos: vec3f, mv_nrm: vec3f) -> vec4f {
  var vtx_color = vec4f(1.0);
  let color_attr = field(desc, 11u, 5u);
  if (color_attr != 0u) {
    vtx_color = attr_color(color_attr, vidx, vtx_stride);
  }
  let offsets = cfg(cfg_channel_offsets + idx);
  let mat_color = channel_source(field(offsets, 8u, 8u), vtx_color);
  let mat_alpha = channel_source(field(offsets, 24u, 8u), vtx_color);
  // The XF lighting block consumes and produces 8-bit channel values even when lighting is disabled.
  let material = vec4i(round(vec4f(mat_color.rgb, mat_alpha.a) * 255.0));
  let color_lit = flag(desc, 1u);
  let alpha_lit = flag(desc, 2u);
  if (!color_lit && !alpha_lit) {
    return vec4f(material) / 255.0;
  }

  let shared_offsets = cfg(cfg_shared_offsets);
  let lights = field(shared_offsets, 0u, 8u);
  let light_state = ubuf[field(shared_offsets, 8u, 8u)];
  let color_mask = select(light_state.x, light_state.y, idx == 1u);
  let alpha_mask = select(light_state.z, light_state.w, idx == 1u);
  let color_fns = field(desc, 3u, 4u);
  let alpha_fns = field(desc, 7u, 4u);
  var sum = vec4i(0);
  if (color_lit) {
    sum = light_sum(color_fns, color_mask, lights, mv_pos, mv_nrm);
  }
  if (alpha_lit && !(color_lit && color_fns == alpha_fns && color_mask == alpha_mask)) {
    sum.a = light_sum(alpha_fns, alpha_mask, lights, mv_pos, mv_nrm).a;
  }
  let amb_color = channel_source(field(offsets, 0u, 8u), vtx_color);
  let amb_alpha = channel_source(field(offsets, 16u, 8u), vtx_color);
  let ambient = vec4i(round(vec4f(amb_color.rgb, amb_alpha.a) * 255.0));
  let lacc = clamp(ambient + sum, vec4i(0), vec4i(255));
  let lit = (material * (lacc + (lacc >> vec4u(7u)))) >> vec4u(8u);
  return vec4f(select(material, lit, vec4<bool>(color_lit, color_lit, color_lit, alpha_lit))) / 255.0;
}

// texgen words: type 2, source 3, input 5, nbt slice 2, ab11 1, normalize 1, matrix kind 2, matrix 5, post matrix 5.
// emboss ones keep their light in input and their source texcoord in matrix. their slice is 3 without binormals.
fn texgen_source(gen: u32, vidx: u32, vtx_stride: u32, in_pos: vec3f, cc0: vec4f, cc1: vec4f) -> vec4f {
  let input = field(gen, 5u, 5u);
  var coord = vec4f(0.0, 0.0, 1.0, 1.0);
  switch (field(gen, 2u, 3u)) {
    case 1u { coord = vec4f(attr_vec3(input, vidx, vtx_stride, 0u).xy, 1.0, 1.0); }
    case 2u { coord = vec4f(in_pos, 1.0); }
    case 3u { coord = vec4f(attr_vec3(input, vidx, vtx_stride, field(gen, 10u, 2u)), 1.0); }
    case 4u { coord = select(cc0, cc1, input == 1u); }
    default {}
  }
  if (flag(gen, 12u)) {
    coord.z = 1.0;
  }
  return coord;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vidx: u32,
    @builtin(instance_index) iidx: u32
) -> VertexOutput {
  var out: VertexOutput;
  // stride 8, line mode 2, live texgens 8, lit 1, has normals 1
  let flags = cfg(cfg_vertex);
  let vtx_stride = field(flags, 0u, 8u);
  let line_mode = field(flags, 8u, 2u);
  let offsets = cfg(cfg_vertex_offsets);
  let pos_mtxs = field(offsets, 8u, 8u);
  let nrm_mtxs = field(offsets, 16u, 8u);
  let post_mtxs = field(offsets, 24u, 8u);
  let line_offset = field(cfg(cfg_pixel_offsets), 16u, 8u);
  let is_segment = line_mode == 1u || line_mode == 2u;

  var in_vidx = vidx;
  var other_vidx = vidx;
  if (is_segment) {
    // each instance = two vertices, expand to quad
    let vidx_a = iidx * select(1u, 2u, line_mode == 1u);
    let vidx_b = vidx_a + 1u;
    in_vidx = select(vidx_a, vidx_b, vidx >= 2u);
    other_vidx = select(vidx_b, vidx_a, vidx >= 2u);
  } else if (line_mode == 3u) {
    // each instance = one vertex, expand to quad
    in_vidx = iidx;
  }

  let in_pos = attr_vec3(attr_pos, in_vidx, vtx_stride, 0u);
  let in_pnmtxidx = position_matrix(in_vidx, vtx_stride);
  let mv_pos = transform_3x4(vec4f(in_pos, 1.0), uniform_mat3x4(pos_mtxs + in_pnmtxidx * 3u));
  let proj = uniform_mat4x4(field(offsets, 0u, 8u));
  let clip = project_position(mv_pos, proj);
  out.pos = clip;
  if (line_mode != 0u) {
    let viewports = uniform_vec4(0u);
    let line_width = uniform_vec4(line_offset).x;
    if (is_segment) {
      let other_pos = attr_vec3(attr_pos, other_vidx, vtx_stride, 0u);
      let other_mtx = uniform_mat3x4(pos_mtxs + position_matrix(other_vidx, vtx_stride) * 3u);
      let other_clip = project_position(transform_3x4(vec4f(other_pos, 1.0), other_mtx), proj);
      let clip_a = select(clip, other_clip, vidx >= 2u);
      let clip_b = select(other_clip, clip, vidx >= 2u);
      out.pos = expand_line(clip_a, clip_b, viewports.zw, line_width, vidx);
    } else {
      out.pos = expand_point(clip, viewports.zw, line_width, vidx);
    }
  }
  if (reversed_z) {
    out.pos = snap_near_plane(out.pos);
  }

  let has_normals = flag(flags, 19u);
  var mv_nrm = vec3f(0.0);
  if (flag(flags, 18u) || (writes_normal && has_normals)) {
    let in_nrm = attr_vec3(attr_nrm, in_vidx, vtx_stride, 0u);
    let nrm_tmp = vec4f(in_nrm, 0.0) * uniform_mat3x4(nrm_mtxs + in_pnmtxidx * 3u);
    mv_nrm = select(nrm_tmp, normalize(nrm_tmp), dot(nrm_tmp, nrm_tmp) > 1e-10);
  }

  let channel0 = cfg(cfg_channels);
  if (flag(channel0, 0u)) {
    out.cc0 = channel_color(0u, channel0, in_vidx, vtx_stride, mv_pos, mv_nrm);
  }
  let channel1 = cfg(cfg_channels + 1u);
  if (flag(channel1, 0u)) {
    out.cc1 = channel_color(1u, channel1, in_vidx, vtx_stride, mv_pos, mv_nrm);
  }

  for (var live = field(flags, 10u, 8u); live != 0u; live &= live - 1u) {
    let idx = firstTrailingBit(live);
    let gen = cfg(cfg_texgens + idx);
    let gen_type = field(gen, 0u, 2u);
    let gen_mtx = field(gen, 16u, 5u);
    var coord: vec3f;
    if (gen_type == 3u) {
      // Emboss bump: offset the source texcoord by the light projected onto tangent/binormal
      coord = vec3f(interstage_texcoord(out, gen_mtx).xy, 1.0);
      if (field(gen, 10u, 2u) == 0u) {
        let lights = field(cfg(cfg_shared_offsets), 0u, 8u);
        let light_dir = normalize(uniform_vec4(lights + field(gen, 5u, 5u) * 5u).xyz - mv_pos);
        let nrm_mtx = uniform_mat3x4(nrm_mtxs + in_pnmtxidx * 3u);
        let tangent = vec4f(attr_vec3(attr_nrm, in_vidx, vtx_stride, 2u), 0.0) * nrm_mtx;
        let binormal = vec4f(attr_vec3(attr_nrm, in_vidx, vtx_stride, 1u), 0.0) * nrm_mtx;
        coord += vec3f(dot(light_dir, tangent), dot(light_dir, binormal), 0.0);
      }
    } else {
      let source = texgen_source(gen, in_vidx, vtx_stride, in_pos, out.cc0, out.cc1);
      let mtx_kind = field(gen, 14u, 2u);
      coord = source.xyz;
      if (gen_type != 2u && mtx_kind != 0u) {
        var mtx_idx = gen_mtx;
        if (mtx_kind == 2u) {
          mtx_idx = attr_matrix(cfg(cfg_attrs + 1u + idx), in_vidx, vtx_stride);
        }
        coord = source * uniform_mat3x4(pos_mtxs + mtx_idx * 3u);
      }
      if (gen_type != 0u) {
        coord.z = 1.0;
      }
      if (flag(gen, 13u)) {
        coord = normalize(coord);
      }
      let post_mtx = field(gen, 21u, 5u);
      if (post_mtx != 0u) {
        coord = vec4f(coord, 1.0) * uniform_mat3x4(post_mtxs + (post_mtx - 1u) * 3u);
      }
      if (gen_type == 0u && coord.z == 0.0) {
        // A zero q leaves the coordinate unprojected; hardware clamps it instead of producing infinities.
        coord.x = clamp(coord.x / 2.0, -1.0, 1.0);
        coord.y = clamp(coord.y / 2.0, -1.0, 1.0);
      }
      if (line_mode != 0u && flag(ubuf[line_offset].w, idx)) {
        let tex_offset = uniform_vec4(line_offset).z;
        if (is_segment) {
          // offset one axis for perpendicular side
          if ((vidx & 1u) != 0u) { coord.y += tex_offset; }
        } else {
          // offset S for right columns, T for bottom rows
          if ((vidx & 1u) != 0u) { coord.x += tex_offset; }
          if (vidx >= 2u) { coord.y += tex_offset; }
        }
      }
    }
    switch (idx) {
      case 0u { out.tex0 = coord; }
      case 1u { out.tex1 = coord; }
      case 2u { out.tex2 = coord; }
      case 3u { out.tex3 = coord; }
      case 4u { out.tex4 = coord; }
      case 5u { out.tex5 = coord; }
      case 6u { out.tex6 = coord; }
      default { out.tex7 = coord; }
    }
  }
)""";

constexpr std::string_view UberFragmentSource = R"""(
var<private> tev_prev: vec4f;
var<private> tev_reg0: vec4f;
var<private> tev_reg1: vec4f;
var<private> tev_reg2: vec4f;

fn tev_initial(offset: u32) -> vec4f {
  if (offset == 0u) {
    return vec4f(0.0);
  }
  return uniform_vec4(offset);
}

fn tev_register(idx: u32) -> vec4f {
  var value: vec4f;
  switch (idx) {
    case 0u { value = tev_prev; }
    case 1u { value = tev_reg0; }
    case 2u { value = tev_reg1; }
    default { value = tev_reg2; }
  }
  return value;
}

fn pick(v: vec4f, idx: u32) -> f32 {
  return select(select(v.r, v.g, idx == 1u), select(v.b, v.a, idx == 3u), idx >= 2u);
}

fn swizzle(v: vec4f, swap: u32) -> vec4f {
  var value = v;
  if (swap != swap_identity) {
    value = vec4f(pick(v, field(swap, 0u, 2u)), pick(v, field(swap, 2u, 2u)), pick(v, field(swap, 4u, 2u)),
                  pick(v, field(swap, 6u, 2u)));
  }
  return value;
}

// konst fields: uniform offset 8, component 4. without an offset the component is a constant in eighths.
fn tev_konst(sel: u32) -> vec4f {
  let offset = field(sel, 0u, 8u);
  let component = field(sel, 8u, 4u);
  var value = vec4f(f32(component) * 0.125);
  if (offset != 0u) {
    value = uniform_vec4(offset);
    if (component != konst_rgb) {
      value = vec4f(pick(value, component));
    }
  }
  return value;
}

// `arg` is a GXTevColorArg: sources come in pairs of color and replicated alpha
fn tev_source(arg: u32, tex: vec4f, ras: vec4f, konst: vec4f) -> vec4f {
  let odd = (arg & 1u) != 0u;
  var value: vec4f;
  switch (arg >> 1u) {
    case 4u { value = tex; }
    case 5u { value = ras; }
    case 6u { value = vec4f(select(1.0, 0.5, odd)); }
    case 7u { value = select(konst, vec4f(0.0), odd); }
    default { value = tev_register(arg >> 1u); }
  }
  return value;
}

fn tev_input(color_arg: u32, alpha_arg: u32, tex: vec4f, ras: vec4f, konst: vec4f) -> vec4f {
  let color = tev_source(color_arg, tex, ras, konst);
  let alpha = tev_source(alpha_arg, tex, ras, konst).a;
  return vec4f(select(color.rgb, color.aaa, (color_arg & 1u) != 0u), alpha);
}

fn tev_wrap(v: vec4f, color: bool, alpha: bool) -> vec4f {
  return select(v, tev_overflow_vec4f(v), vec4<bool>(color, color, color, alpha));
}

fn tev_compare(op: u32, a: vec3f, b: vec3f) -> vec3<bool> {
  var lhs: vec3f;
  var rhs: vec3f;
  switch ((op >> 1u) & 3u) {
    case 0u {
      lhs = vec3f(round(a.r * 255.0));
      rhs = vec3f(round(b.r * 255.0));
    }
    case 1u {
      lhs = vec3f(round(dot(a.rg * 255.0, vec2f(1.0, 256.0))));
      rhs = vec3f(round(dot(b.rg * 255.0, vec2f(1.0, 256.0))));
    }
    case 2u {
      lhs = vec3f(round(dot(a * 255.0, vec3f(1.0, 256.0, 65536.0))));
      rhs = vec3f(round(dot(b * 255.0, vec3f(1.0, 256.0, 65536.0))));
    }
    default {
      lhs = round(a * 255.0);
      rhs = round(b * 255.0);
    }
  }
  return select(lhs > rhs, lhs == rhs, vec3<bool>((op & 1u) != 0u));
}

fn tev_bias(bias: u32) -> f32 {
  return select(select(0.0, 0.5, bias == 1u), -0.5, bias == 2u);
}

fn tev_scale(scale: u32) -> f32 {
  return select(select(1.0, 2.0, scale == 1u), select(4.0, 0.5, scale == 3u), scale >= 2u);
}

fn texcoord_uv(in: VertexOutput, idx: u32, projected: bool) -> vec2f {
  let uvw = interstage_texcoord(in, idx);
  var uv = uvw.xy;
  if (projected && uvw.z != 0.0) {
    uv = uvw.xy / uvw.z;
  }
  return uv;
}

// Texture coordinates in GX's S17.7 texel space.
fn texcoord_fixed(in: VertexOutput, idx: u32, projected: bool, coord_scales: u32) -> vec2i {
  return vec2i(texcoord_uv(in, idx, projected) * uniform_vec4(coord_scales + idx).xy * 128.0);
}

// indirect words: format shift 3, bias s/t/u 3, 8-bit format 1, stage 2, matrix kind 2, matrix 2, add previous 1,
// has a texcoord 1, bump component 2, bump mask 8
fn indirect_coord(desc: u32, wraps: u32, fixed_uv: vec2i, ind: vec3f, ind_mtxs: u32, previous: vec2i) -> vec2i {
  var coord = fixed_uv & vec2i(bitcast<i32>(wraps << 16u) >> 16u, bitcast<i32>(wraps) >> 16u);
  let mtx_kind = field(desc, 9u, 2u);
  if (mtx_kind != 0u) {
    let bias_sel = vec3i(vec3u(field(desc, 3u, 1u), field(desc, 4u, 1u), field(desc, 5u, 1u)));
    let c = (vec3i(ind) >> vec3u(field(desc, 0u, 3u))) + bias_sel * select(1, -128, flag(desc, 6u));
    let mtx = ind_mtxs + field(desc, 11u, 2u) * 2u;
    let c1 = bitcast<vec4i>(ubuf[mtx + 1u]);
    var offset: vec2i;
    if (mtx_kind == 1u) {
      let c0 = bitcast<vec4i>(ubuf[mtx]);
      offset = vec2i((c0.x * c.x + c0.z * c.y + c1.x * c.z) >> 3u, (c0.y * c.x + c0.w * c.y + c1.y * c.z) >> 3u);
    } else {
      offset = (fixed_uv * vec2i(select(c.x, c.y, mtx_kind == 3u))) >> vec2u(8u);
    }
    if (c1.z >= 0) {
      offset = offset >> vec2u(u32(c1.z));
    } else {
      offset = offset << vec2u(u32(-c1.z));
    }
    coord += offset;
  }
  if (flag(desc, 13u)) {
    coord += previous;
  }
  // Coordinates wrap at 24 bits
  return (coord << vec2u(8u)) >> vec2u(8u);
}

fn alpha_test(compare: u32, value: u32, reference: u32) -> bool {
  var result = true;
  switch (compare) {
    case 0u { result = false; }
    case 1u { result = value < reference; }
    case 2u { result = value == reference; }
    case 3u { result = value <= reference; }
    case 4u { result = value > reference; }
    case 5u { result = value != reference; }
    case 6u { result = value >= reference; }
    default {}
  }
  return result;
}
)""";

// everything up to the combined color in `prev`. sampling needs uniform control flow, so branches and loops here may
// only depend on the config and never on an interpolated or sampled value.
constexpr std::string_view UberFragmentMain = R"""(
  // stages 5, indirect stages 4, color register 2, alpha register 2, color wraps 1, alpha wraps 1, force alpha 1,
  // fog curve 3, orthographic 1, fog range 1, z texture adds 1, z texture format 2, alpha test 1
  let flags = cfg(cfg_fragment);
  let stage_count = field(flags, 0u, 5u);
  let ind_stages = field(flags, 5u, 4u);
  let shared_offsets = cfg(cfg_shared_offsets);
  let coord_scales = field(shared_offsets, 16u, 8u);
  let ind_mtxs = field(shared_offsets, 24u, 8u);
  let pixel_offsets = cfg(cfg_pixel_offsets);

  let reg_offsets = cfg(cfg_tev_reg_offsets);
  tev_prev = tev_initial(field(reg_offsets, 0u, 8u));
  tev_reg0 = tev_initial(field(reg_offsets, 8u, 8u));
  tev_reg1 = tev_initial(field(reg_offsets, 16u, 8u));
  tev_reg2 = tev_initial(field(reg_offsets, 24u, 8u));

  var ind0: vec3f;
  var ind1: vec3f;
  var ind2: vec3f;
  var ind3: vec3f;
  if (ind_stages != 0u) {
    for (var i = 0u; i < 4u; i++) {
      if (flag(ind_stages, i)) {
        // texcoord 3, projected 1, texture 3, texture size 8, scale s 4, scale t 4
        let desc = cfg(cfg_ind_stages + i);
        let fixed_uv = texcoord_fixed(in, field(desc, 0u, 3u), flag(desc, 3u), coord_scales) >>
                       vec2u(field(desc, 15u, 4u), field(desc, 19u, 4u));
        let size_bias = uniform_vec4(field(desc, 7u, 8u));
        let uv = gx_fixed_uv(fixed_uv, size_bias.xy);
        let value = round(255.0 * sample_texture(field(desc, 4u, 3u), uv, size_bias.z).abg);
        switch (i) {
          case 0u { ind0 = value; }
          case 1u { ind1 = value; }
          case 2u { ind2 = value; }
          default { ind3 = value; }
        }
      }
    }
  }

  var tev_coord = vec2i(0);
  var texel: vec4f;
  for (var i = 0u; i < stage_count; i++) {
    let base = cfg_stages + i * cfg_stage_words;
    let args = cfg(base);
    // color and alpha op 11 each (op 4, bias 2, scale 2, clamp 1, register 2), wrap color a/b/c and alpha a/b/c 6,
    // samples 1, uses the coordinate state 1, raster input 2
    let ops = cfg(base + 1u);
    let konsts = cfg(base + 2u);
    // texcoord 3, projected 1, texture 3, texture size 8, texture swap 8, raster swap 8
    let tex = cfg(base + 3u);
    let uses_coord = flag(ops, 29u);
    let ras_input = field(ops, 30u, 2u);

    var indirect = 0u;
    var ind: vec3f;
    if (uses_coord || ras_input >= 2u) {
      indirect = cfg(base + 4u);
      switch (field(indirect, 7u, 2u)) {
        case 0u { ind = ind0; }
        case 1u { ind = ind1; }
        case 2u { ind = ind2; }
        default { ind = ind3; }
      }
    }
    if (uses_coord) {
      var fixed_uv = vec2i(0);
      if (flag(indirect, 14u)) {
        fixed_uv = texcoord_fixed(in, field(tex, 0u, 3u), flag(tex, 3u), coord_scales);
      }
      tev_coord = indirect_coord(indirect, cfg(base + 5u), fixed_uv, ind, ind_mtxs, tev_coord);
    }
    if (flag(ops, 28u)) {
      let size_bias = uniform_vec4(field(tex, 7u, 8u));
      var uv: vec2f;
      if (uses_coord) {
        uv = gx_fixed_uv(tev_coord, size_bias.xy);
      } else {
        uv = texcoord_uv(in, field(tex, 0u, 3u), flag(tex, 3u));
      }
      texel = sample_texture(field(tex, 4u, 3u), uv, size_bias.z);
    }

    let tex_color = swizzle(texel, field(tex, 15u, 8u));
    var ras_color: vec4f;
    if (ras_input >= 2u) {
      let bump = pick(vec4f(0.0, ind), field(indirect, 15u, 2u));
      let alpha = f32(u32(bump) & field(indirect, 17u, 8u)) / 255.0;
      ras_color = vec4f(select(alpha, alpha * (255.0 / 248.0), ras_input == 3u));
    } else {
      ras_color = swizzle(select(in.cc0, in.cc1, ras_input == 1u), field(tex, 23u, 8u));
    }
    let konst = vec4f(tev_konst(field(konsts, 0u, 12u)).rgb, tev_konst(field(konsts, 12u, 12u)).a);

    var a = tev_input(field(args, 0u, 4u), field(args, 16u, 4u), tex_color, ras_color, konst);
    var b = tev_input(field(args, 4u, 4u), field(args, 20u, 4u), tex_color, ras_color, konst);
    var c = tev_input(field(args, 8u, 4u), field(args, 24u, 4u), tex_color, ras_color, konst);
    let d = tev_input(field(args, 12u, 4u), field(args, 28u, 4u), tex_color, ras_color, konst);
    if (field(ops, 22u, 6u) != 0u) {
      a = tev_wrap(a, flag(ops, 22u), flag(ops, 25u));
      b = tev_wrap(b, flag(ops, 23u), flag(ops, 26u));
      c = tev_wrap(c, flag(ops, 24u), flag(ops, 27u));
    }

    let color_op = field(ops, 0u, 4u);
    let alpha_op = field(ops, 11u, 4u);
    let direction = vec4f(vec3f(select(1.0, -1.0, color_op == 1u)), select(1.0, -1.0, alpha_op == 1u));
    let bias = vec4f(vec3f(tev_bias(field(ops, 4u, 2u))), tev_bias(field(ops, 15u, 2u)));
    let scale = vec4f(vec3f(tev_scale(field(ops, 6u, 2u))), tev_scale(field(ops, 17u, 2u)));
    var result = (direction * mix(a, b, c) + d + bias) * scale;
    if (color_op >= 8u) {
      result = vec4f(select(vec3f(0.0), c.rgb, tev_compare(color_op, a.rgb, b.rgb)) + d.rgb, result.a);
    }
    if (alpha_op >= 8u) {
      // packed alpha comparisons use color A/B, only the 8-bit alpha ones use alpha A/B.
      let alpha_inputs = alpha_op >= 14u;
      let passed = tev_compare(alpha_op, select(a.rgb, a.aaa, alpha_inputs), select(b.rgb, b.aaa, alpha_inputs)).x;
      result.a = select(0.0, c.a, passed) + d.a;
    }
    let color_clamp = flag(ops, 8u);
    let alpha_clamp = flag(ops, 19u);
    let low = vec4f(vec3f(select(-4.0, 0.0, color_clamp)), select(-4.0, 0.0, alpha_clamp));
    let high = vec4f(vec3f(select(4.0, 1.0, color_clamp)), select(4.0, 1.0, alpha_clamp));
    result = clamp(result, low, high);

    switch (field(ops, 9u, 2u)) {
      case 0u { tev_prev = vec4f(result.rgb, tev_prev.a); }
      case 1u { tev_reg0 = vec4f(result.rgb, tev_reg0.a); }
      case 2u { tev_reg1 = vec4f(result.rgb, tev_reg1.a); }
      default { tev_reg2 = vec4f(result.rgb, tev_reg2.a); }
    }
    switch (field(ops, 20u, 2u)) {
      case 0u { tev_prev.a = result.a; }
      case 1u { tev_reg0.a = result.a; }
      case 2u { tev_reg1.a = result.a; }
      default { tev_reg2.a = result.a; }
    }
  }
  var prev = vec4f(tev_register(field(flags, 9u, 2u)).rgb, tev_register(field(flags, 11u, 2u)).a);
)""";

// needs `fog_depth`
constexpr std::string_view UberFragmentEnd = R"""(
  let curve = field(flags, 16u, 3u);
  if (curve != 0u) {
    let fog_offset = field(pixel_offsets, 0u, 8u);
    let fog_color = uniform_vec4(fog_offset).rgb;
    let fog = uniform_vec4(fog_offset + 1u);
    var fog_base: f32;
    if (flag(flags, 19u)) {
      fog_base = fog.x * fog_depth;
    } else {
      fog_base = fog.x / (fog.y - fog_depth);
    }
    if (flag(flags, 20u)) {
      fog_base *= bitcast<f32>(abuf[imm.fog_range_base + u32(in.pos.x)]);
    }
    let f = clamp(fog_base - fog.z, 0.0, 1.0);
    var density = f;
    switch (curve) {
      case 2u { density = 1.0 - exp2(-8.0 * f); }
      case 3u { density = 1.0 - exp2(-8.0 * f * f); }
      case 4u { density = exp2(-8.0 * (1.0 - f)); }
      case 5u { density = exp2(-8.0 * (1.0 - f) * (1.0 - f)); }
      default {}
    }
    prev = vec4f(mix(prev.rgb, fog_color, clamp(density, 0.0, 1.0)), prev.a);
  }

  prev = tev_wrap(prev, flag(flags, 13u), flag(flags, 14u));

  if (flag(flags, 24u)) {
    // compare 3, reference 8, compare 3, reference 8, op 2
    let test = cfg(cfg_alpha_compare);
    let alpha = u32(round(clamp(prev.a, 0.0, 1.0) * 255.0));
    let test0 = alpha_test(field(test, 0u, 3u), alpha, field(test, 3u, 8u));
    let test1 = alpha_test(field(test, 11u, 3u), alpha, field(test, 14u, 8u));
    var passed: bool;
    switch (field(test, 22u, 2u)) {
      case 0u { passed = test0 && test1; }
      case 1u { passed = test0 || test1; }
      case 2u { passed = test0 != test1; }
      default { passed = test0 == test1; }
    }
    if (!passed) {
      discard;
    }
  }
)""";
} // namespace

std::string build_uber_shader_source(const UberShaderKey& key) noexcept {
  ZoneScoped;
  const bool writesNormal = key.normalAttachment != UINT32_MAX || EnableNormalVisualization;
  const auto dstAlphaMode = key.dualSource        ? DstAlphaMode::DualSource
                            : key.dstAlphaReplace ? DstAlphaMode::Replace
                                                  : DstAlphaMode::None;
  const auto output =
      build_fragment_output(dstAlphaMode, key.normalAttachment, writesNormal, key.writesDepth ? "depth" : "");

  std::string source;
  if (key.dualSource) {
    source += "enable dual_source_blending;\n";
  }
  source += SharedShaderSource;
  const auto constant = [&](std::string_view name, u32 value) {
    source += fmt::format("const {} = {}u;\n", name, value);
  };
  source += "\n";
  constant("uniform_block_vec4s", MaxUniformSize / sizeof(Vec4<float>));
  constant("cfg_vertex", CfgVertex);
  constant("cfg_vertex_offsets", CfgVertexOffsets);
  constant("cfg_fragment", CfgFragment);
  constant("cfg_shared_offsets", CfgSharedOffsets);
  constant("cfg_tev_reg_offsets", CfgTevRegOffsets);
  constant("cfg_pixel_offsets", CfgPixelOffsets);
  constant("cfg_alpha_compare", CfgAlphaCompare);
  constant("cfg_channels", CfgChannels);
  constant("cfg_channel_offsets", CfgChannelOffsets);
  constant("cfg_ind_stages", CfgIndStages);
  constant("cfg_texgens", CfgTexgens);
  constant("cfg_attrs", CfgAttrs);
  constant("cfg_stages", CfgStages);
  constant("cfg_stage_words", CfgStageWords);
  constant("attr_pos", GX_VA_POS);
  constant("attr_nrm", GX_VA_NRM);
  constant("swap_identity", SwapIdentity);
  constant("konst_rgb", KonstRgb);
  source += fmt::format("const reversed_z = {};\nconst writes_normal = {};\n", UseReversedZ, writesNormal);

  source +=
      "\nstruct VertexOutput {\n"
      "    @invariant @builtin(position) pos: vec4f,\n"
      "    @location(0) cc0: vec4f,\n"
      "    @location(1) cc1: vec4f,\n";
  for (u32 i = 0; i < MaxTexCoord; ++i) {
    source += fmt::format("    @location({}) tex{}: vec3f,\n", i + 2, i);
  }
  if (writesNormal) {
    source += fmt::format("    @location({}) mv_nrm: vec3f,\n", MaxTexCoord + 2);
  }
  source += "};\n";

  source += UberCommonSource;
  source += UberVertexSource;
  if (writesNormal) {
    source += "  if (has_normals) {\n    out.mv_nrm = mv_nrm;\n  }\n";
  }
  source += "  return out;\n}\n";

  std::string cases;
  for (u32 i = 0; i < MaxTextures; ++i) {
    source += fmt::format(
        "\n@group(2) @binding({1})\n"
        "var texmap{0}: texture_2d<f32>;\n"
        "@group(2) @binding({2})\n"
        "var texmap{0}_samp: sampler;",
        i, i * 2, i * 2 + 1);
    cases += fmt::format("    {} {{ value = textureSampleBias(texmap{}, texmap{}_samp, uv, bias); }}\n",
                         i + 1 == MaxTextures ? std::string{"default"} : fmt::format("case {}u", i), i, i);
  }
  source += "\n\nfn sample_texture(idx: u32, uv: vec2f, bias: f32) -> vec4f {\n  var value: vec4f;\n  switch (idx) {\n";
  source += cases;
  source += "  }\n  return value;\n}\n";

  source += UberFragmentSource;
  source += output.declaration;
  source += fmt::format("\n@fragment\nfn fs_main(in: VertexOutput) -> {} {{", output.type);
  source += UberFragmentMain;
  if (key.writesDepth) {
    source += fmt::format(
        "  var depth = in.pos.z;\n"
        "  let plane_offset = field(pixel_offsets, 24u, 8u);\n"
        "  if (plane_offset != 0u) {{\n"
        "    depth = {};\n"
        "  }}\n"
        "  var fog_depth = {};\n"
        "  if (field(pixel_offsets, 8u, 8u) != 0u) {{\n",
        remapped_depth("uniform_vec4(plane_offset)"), UseReversedZ ? "(1.0 - depth)" : "depth");
  } else {
    source += fmt::format("  var fog_depth = {};\n", UseReversedZ ? "(1.0 - in.pos.z)" : "in.pos.z");
    source += "  if (flag(flags, 25u)) {\n";
  }
  source +=
      "  let z_base = select(0u, u32(clamp(fog_depth, 0.0, 1.0) * 16777215.0), flag(flags, 21u));\n"
      "  let z_bias = ubuf[field(pixel_offsets, 8u, 8u)].x;\n"
      "  let zDepth = z_texture_depth(texel, field(flags, 22u, 2u), z_bias, z_base);\n"
      "  fog_depth = zDepth;\n";
  if (key.writesDepth) {
    source += fmt::format("  if (!flag(flags, 25u)) {{\n    depth = {};\n  }}\n",
                          UseReversedZ ? "1.0 - zDepth" : "zDepth");
  }
  source += "  }\n";
  source += UberFragmentEnd;
  if constexpr (EnableNormalVisualization) {
    source += "  prev = vec4f(in.mv_nrm, prev.a);\n";
  }
  source += logic_source_code(key.logicSource);
  if (key.dstAlphaReplace) {
    // GX destination alpha is set via the blend constant
    source += "  prev.a = 1.0;\n";
  } else {
    source += "  if (flag(flags, 15u)) { prev.a = 1.0; }\n";
  }
  source += output.returns;
  source += "\n}\n";
  if (EnableDebugPrints) {
    Log.info("Generated ubershader: {}", source);
  }
  return source;
}

namespace {
// more than there are kinds of render target and dst alpha use in a game, so they all stay
constexpr size_t MaxCachedUberModules = 16;
ShaderModuleCache<wgpu::ShaderModule> uberModules{MaxCachedUberModules};
} // namespace

void clear_uber_shader_cache() noexcept { uberModules.clear(); }

wgpu::ShaderModule build_uber_shader(const UberShaderKey& key) noexcept {
  ZoneScoped;
  auto name = fmt::format("GX Ubershader dual {} replace {} z {} normal {}", key.dualSource, key.dstAlphaReplace,
                          key.writesDepth, key.normalAttachment);
  if (key.logicSource != LogicSource::Color) {
    name += fmt::format(" logic {}", underlying(key.logicSource));
  }
  const auto shared = uberModules.get_or_create(name, [&] {
    const auto source = build_uber_shader_source(key);
    wgpu::ShaderSourceWGSL wgslDescriptor{};
    wgslDescriptor.code = source.c_str();
    const auto shaderDescriptor = wgpu::ShaderModuleDescriptor{
        .nextInChain = &wgslDescriptor,
        .label = name.c_str(),
    };
    return webgpu::g_device.CreateShaderModule(&shaderDescriptor);
  });
  return shared.get();
}
} // namespace aurora::gx
