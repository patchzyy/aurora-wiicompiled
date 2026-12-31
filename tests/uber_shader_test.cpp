#include <gtest/gtest.h>

#include "gfx/clear.hpp"
#include "gfx/frame.hpp"
#include "gfx/frame_packet.hpp"
#include "gfx/hash.hpp"
#include "gfx/pipeline_cache.hpp"
#include "gfx/recording.hpp"
#include "gfx/resources.hpp"
#include "gfx/texture.hpp"
#include "gx/depth_plane.hpp"
#include "gx/frame_interpolation.hpp"
#include "gx/gx.hpp"
#include "gx/pipeline.hpp"
#include "gx/shader_info.hpp"
#include "gx/uber_pipeline_states.hpp"
#include "gx/uber_shader.hpp"
#include "internal.hpp"
#include "io.hpp"
#include "webgpu/gpu.hpp"

#include <fmt/format.h>
#include <sqlite3.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

// draws the same scenes with a config's own shader and with the ubershader, and compares what comes out.
//
// UBER_TEST_DBS      pipeline caches to take real configs from, separated by ';'
// UBER_TEST_OUT      existing folder for images, sources and configs of the failures
// UBER_TEST_ONLY     hash of the one config to run, as printed with a failure
// UBER_TEST_BACKEND  d3d12, vulkan or metal instead of dawn's own choice

namespace aurora::gx {
namespace {
using Clock = std::chrono::steady_clock;

constexpr auto ColorFormat = wgpu::TextureFormat::RGBA8Unorm;
constexpr auto DepthFormat = wgpu::TextureFormat::Depth32Float;
constexpr auto NormalFormat = webgpu::NormalBufferFormat;
constexpr u32 TargetSize = 128;
constexpr u32 PixelCount = TargetSize * TargetSize;
constexpr u32 ImageBytes = PixelCount * 4;
constexpr u32 SceneVertices = 96;
constexpr u32 RandomConfigs = 512;
constexpr size_t BatchSize = 32;

// what still counts as the same picture
constexpr u32 MaxColorDifference = 1;                // of 255
constexpr u32 MaxNormalDifference = 4;               // of 1023
constexpr u32 MaxDifferingPixels = PixelCount / 200; // off by the allowed amount
constexpr size_t MaxDumpedFailures = 100;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Rng {
public:
  explicit Rng(uint64_t seed) : m_engine(seed) {}

  u32 next() { return static_cast<u32>(m_engine() >> 32); }
  u32 below(u32 count) { return next() % count; }
  bool chance(u32 percent) { return below(100) < percent; }
  float unit() { return static_cast<float>(next() >> 8) / 16777216.f; }
  float range(float low, float high) { return low + (high - low) * unit(); }
  template <typename E>
  E pick(u32 count) {
    return static_cast<E>(below(count));
  }
  template <typename Container>
  auto pick_from(const Container& values) {
    return *std::next(std::begin(values), below(static_cast<u32>(std::size(values))));
  }

private:
  std::mt19937_64 m_engine;
};

// ---------------------------------------------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------------------------------------------

struct TestCase {
  std::string source;
  u32 index = 0;
  ShaderConfig config{};
  DstAlphaMode dstAlphaMode = DstAlphaMode::None;
  bool normalAttachment = false;

  HashType hash() const { return xxh3_hash(dstAlphaMode, xxh3_hash(config, normalAttachment ? 1 : 0)); }
};

constexpr std::array TevOps{
    GX_TEV_ADD,          GX_TEV_SUB,           GX_TEV_COMP_R8_GT,    GX_TEV_COMP_R8_EQ,   GX_TEV_COMP_GR16_GT,
    GX_TEV_COMP_GR16_EQ, GX_TEV_COMP_BGR24_GT, GX_TEV_COMP_BGR24_EQ, GX_TEV_COMP_RGB8_GT, GX_TEV_COMP_RGB8_EQ,
};
constexpr std::array Channels{
    GX_COLOR0,   GX_COLOR1,     GX_ALPHA0,     GX_ALPHA1,      GX_COLOR0A0,
    GX_COLOR1A1, GX_COLOR_ZERO, GX_ALPHA_BUMP, GX_ALPHA_BUMPN, GX_COLOR_NULL,
};
constexpr std::array IndirectMatrices{
    GX_ITM_OFF, GX_ITM_0, GX_ITM_1, GX_ITM_2, GX_ITM_S0, GX_ITM_S1, GX_ITM_S2, GX_ITM_T0, GX_ITM_T1, GX_ITM_T2,
};
// 8 has no equation in the shader generator
constexpr std::array<u8, 14> FogTypes{1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};

bool is_indexed(const AttrConfig& attr) { return attr.attrType == GX_INDEX8 || attr.attrType == GX_INDEX16; }

bool reads_color_arg(const TevStage& stage, GXTevColorArg arg) {
  const auto& pass = stage.colorPass;
  return pass.a == arg || pass.b == arg || pass.c == arg || pass.d == arg;
}
bool reads_alpha_arg(const TevStage& stage, GXTevAlphaArg arg) {
  const auto& pass = stage.alphaPass;
  return pass.a == arg || pass.b == arg || pass.c == arg || pass.d == arg;
}
bool reads_raster(const TevStage& stage) {
  return reads_color_arg(stage, GX_CC_RASC) || reads_color_arg(stage, GX_CC_RASA) || reads_alpha_arg(stage, GX_CA_RASA);
}

void random_attrs(Rng& rng, ShaderConfig& config) {
  u8 offset = 0;
  const auto add = [&](int attr, u8 type, u8 count, u8 compType, bool nbt3 = false) {
    if (type == GX_NONE) {
      return;
    }
    const auto size =
        static_cast<u8>(comp_type_size(static_cast<GXAttr>(attr), static_cast<GXCompType>(compType)) * count);
    const bool indexed = type != GX_DIRECT;
    auto& mapping = config.attrs[attr];
    mapping.attrType = type;
    mapping.cnt = count;
    mapping.compType = compType;
    mapping.offset = offset;
    mapping.stride = indexed ? static_cast<u8>(size + rng.below(4)) : 0;
    mapping.frac = static_cast<u8>(rng.chance(80) ? rng.below(15) : rng.below(32));
    mapping.le = indexed && rng.chance(50);
    mapping.nbt3 = nbt3;
    offset += indexed ? static_cast<u8>((type == GX_INDEX8 ? 1 : 2) * (nbt3 ? 3 : 1)) : size;
  };
  add(GX_VA_PNMTXIDX, rng.chance(35) ? GX_DIRECT : GX_NONE, 1, GX_U8);
  for (int i = 0; i < 8; ++i) {
    add(GX_VA_TEX0MTXIDX + i, rng.chance(20) ? GX_DIRECT : GX_NONE, 1, GX_U8);
  }
  const auto type = [&] { return static_cast<u8>(rng.below(4)); };
  const auto component = [&] { return static_cast<u8>(rng.below(5)); };
  add(GX_VA_POS, static_cast<u8>(GX_DIRECT + rng.below(3)), static_cast<u8>(2 + rng.below(2)), component());
  const u32 normals = rng.below(3);
  add(GX_VA_NRM, type(), normals == 0 ? 3 : 9, component(), normals == 2);
  add(GX_VA_CLR0, type(), 1, static_cast<u8>(rng.below(6)));
  add(GX_VA_CLR1, type(), 1, static_cast<u8>(rng.below(6)));
  for (int i = 0; i < 8; ++i) {
    add(GX_VA_TEX0 + i, type(), static_cast<u8>(1 + rng.below(2)), component());
  }
  config.vtxStride = offset;
}

void random_texgens(Rng& rng, ShaderConfig& config) {
  const auto sampled = build_shader_info(config).sampledTexCoords;
  std::vector<u32> earlier; // emitted before the current one, so it can be read
  for (u32 i = 0; i < MaxTexCoord; ++i) {
    auto& tcg = config.tcgs[i];
    if (!sampled.test(i) && rng.chance(50)) {
      continue;
    }
    if (!earlier.empty() && rng.chance(25)) {
      tcg.type = static_cast<GXTexGenType>(GX_TG_BUMP0 + rng.below(8));
      tcg.embossSrc = static_cast<u8>(rng.pick_from(earlier));
    } else {
      tcg.type = rng.pick_from(std::array{GX_TG_MTX3x4, GX_TG_MTX2x4, GX_TG_SRTG});
    }
    const u32 other = earlier.empty() ? MaxTexCoord : rng.pick_from(earlier);
    if (other < 7 && rng.chance(25)) {
      tcg.src = static_cast<GXTexGenSrc>(GX_TG_TEXCOORD0 + other);
    } else {
      std::vector sources{GX_TG_POS,    GX_TG_NRM,    GX_TG_BINRM,     GX_TG_TANGENT,
                          GX_TG_COLOR0, GX_TG_COLOR1, GX_MAX_TEXGENSRC};
      for (u32 tex = 0; tex < 8; ++tex) {
        sources.push_back(static_cast<GXTexGenSrc>(GX_TG_TEX0 + tex));
      }
      tcg.src = rng.pick_from(sources);
    }
    tcg.mtx = rng.chance(35) ? GX_IDENTITY : static_cast<GXTexMtx>(GX_TEXMTX0 + 3 * rng.below(MaxTexMtx));
    tcg.postMtx = rng.chance(60) ? GX_PTIDENTITY : static_cast<GXPTTexMtx>(GX_PTTEXMTX0 + 3 * rng.below(MaxPTTexMtx));
    tcg.normalize = rng.chance(20);
    tcg.inputFormAB11 = rng.chance(40);
    if (sampled.test(i) && !is_emboss_texgen(tcg.type)) {
      earlier.push_back(i);
    }
  }
}

TevOp random_tev_op(Rng& rng, bool tame) {
  TevOp op;
  op.op = tame ? rng.pick<GXTevOp>(2) : rng.pick_from(TevOps);
  op.bias = tame && rng.chance(75) ? GX_TB_ZERO : rng.pick<GXTevBias>(GX_MAX_TEVBIAS);
  op.scale = tame && rng.chance(75) ? GX_CS_SCALE_1 : rng.pick<GXTevScale>(GX_MAX_TEVSCALE);
  op.outReg = rng.chance(tame ? 70 : 30) ? GX_TEVPREV : rng.pick<GXTevRegID>(GX_MAX_TEVREG);
  op.clamp = rng.chance(tame ? 80 : 50);
  return op;
}

// everything behind the vertex layout. keeps to what the shader generator accepts.
void random_shading(Rng& rng, ShaderConfig& config, u32 index) {
  const auto attrs = config.attrs;
  const auto vtxStride = config.vtxStride;
  const auto lineMode = config.lineMode;
  config = {};
  config.attrs = attrs;
  config.vtxStride = vtxStride;
  config.lineMode = lineMode;

  // half of them look like something a game would do, the rest is anything goes
  const bool tame = rng.chance(50);
  const bool indirect = rng.chance(50);
  config.tevStageCount = 1 + rng.below(tame ? 4 : MaxTevStages);
  config.numIndStages = indirect ? 1 + rng.below(MaxIndStages) : 0;
  for (u32 i = 0; i < config.numIndStages; ++i) {
    config.indStages[i] = {
        .texCoordId = rng.pick<GXTexCoordID>(MaxTexCoord),
        .texMapId = rng.pick<GXTexMapID>(MaxTextures),
        .scaleS = rng.pick<GXIndTexScale>(GX_MAX_ITSCALE),
        .scaleT = rng.pick<GXIndTexScale>(GX_MAX_ITSCALE),
    };
  }
  const auto colorArg = [&] { return rng.chance(25) ? GX_CC_TEXC : rng.pick<GXTevColorArg>(GX_CC_ZERO + 1); };
  const auto alphaArg = [&] { return rng.chance(20) ? GX_CA_TEXA : rng.pick<GXTevAlphaArg>(GX_CA_ZERO + 1); };
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    auto& stage = config.tevStages[i];
    stage.colorPass = {colorArg(), colorArg(), colorArg(), colorArg()};
    stage.alphaPass = {alphaArg(), alphaArg(), alphaArg(), alphaArg()};
    stage.colorOp = random_tev_op(rng, tame);
    stage.alphaOp = random_tev_op(rng, tame);
    stage.kcSel = rng.pick<GXTevKColorSel>(32);
    stage.kaSel = rng.pick<GXTevKAlphaSel>(32);
    stage.texCoordId = rng.pick<GXTexCoordID>(MaxTexCoord);
    stage.texMapId = rng.pick<GXTexMapID>(MaxTextures);
    if (rng.chance(12)) {
      stage.texMapId = GX_TEXMAP_NULL;
      if (rng.chance(50)) {
        stage.texCoordId = GX_TEXCOORD_NULL;
      }
    }
    stage.channelId = rng.pick_from(Channels);
    stage.tevSwapRas = rng.pick<GXTevSwapSel>(MaxTevSwap);
    stage.tevSwapTex = rng.pick<GXTevSwapSel>(MaxTevSwap);
    if (!indirect) {
      continue;
    }
    stage.indTexStage = rng.pick<GXIndTexStageID>(MaxIndStages);
    stage.indTexFormat = rng.pick<GXIndTexFormat>(GX_MAX_ITFORMAT);
    stage.indTexBiasSel = rng.pick<GXIndTexBiasSel>(GX_MAX_ITBIAS);
    stage.indTexAlphaSel = rng.pick<GXIndTexAlphaSel>(GX_MAX_ITBALPHA);
    stage.indTexMtxId = rng.pick_from(IndirectMatrices);
    stage.indTexWrapS = rng.chance(50) ? GX_ITW_OFF : rng.pick<GXIndTexWrap>(GX_MAX_ITWRAP);
    stage.indTexWrapT = rng.chance(50) ? GX_ITW_OFF : rng.pick<GXIndTexWrap>(GX_MAX_ITWRAP);
    stage.indTexUseOrigLOD = rng.chance(50);
    stage.indTexAddPrev = rng.chance(30);
  }
  if (rng.chance(15)) {
    config.zTextureOp = static_cast<u8>(1 + rng.below(3));
    config.zTextureFormat = static_cast<u8>(rng.below(4));
    auto& last = config.tevStages[config.tevStageCount - 1];
    if (last.texMapId == GX_TEXMAP_NULL) {
      last.texMapId = GX_TEXMAP0;
    }
    if (last.texCoordId == GX_TEXCOORD_NULL) {
      last.texCoordId = GX_TEXCOORD0;
    }
  }
  if (rng.chance(50)) {
    for (auto& swap : config.tevSwapTable) {
      swap = {rng.pick<GXTevColorChan>(4), rng.pick<GXTevColorChan>(4), rng.pick<GXTevColorChan>(4),
              rng.pick<GXTevColorChan>(4)};
    }
  }
  for (auto& channel : config.colorChannels) {
    channel.matSrc = rng.pick<GXColorSrc>(2);
    if (rng.chance(60)) {
      channel.lightingEnabled = true;
      channel.ambSrc = rng.pick<GXColorSrc>(2);
      channel.diffFn = rng.pick<GXDiffuseFn>(3);
      channel.attnFn = rng.pick<GXAttnFn>(3);
    }
  }
  if (rng.chance(50)) {
    config.fogType = rng.pick_from(FogTypes);
    config.fogRangeEnabled = rng.chance(40);
  }
  // walks through all combinations, one per two configs
  if (index % 2 == 1) {
    const auto reference = [&] { return rng.chance(20) ? rng.below(2) * 255 : rng.below(256); };
    const u32 combination = index / 2;
    config.alphaCompare.comp0 = static_cast<GXCompare>(combination % 8);
    config.alphaCompare.ref0 = reference();
    config.alphaCompare.op = static_cast<GXAlphaOp>(combination / 64 % GX_MAX_ALPHAOP);
    config.alphaCompare.comp1 = static_cast<GXCompare>(combination / 8 % 8);
    config.alphaCompare.ref1 = reference();
  }
  config.forceAlphaOne = rng.chance(10);
  random_texgens(rng, config);
}

TestCase random_case(u32 index, bool dualSource) {
  Rng rng{0x75626572u + uint64_t{index}};
  TestCase result{.source = "random", .index = index};
  result.config.lineMode = static_cast<u8>(rng.chance(60) ? 0 : 1 + rng.below(3));
  random_attrs(rng, result.config);
  random_shading(rng, result.config, index);
  if (rng.chance(40)) {
    result.dstAlphaMode = dualSource && rng.chance(50) ? DstAlphaMode::DualSource : DstAlphaMode::Replace;
  }
  // dual source blending allows a single attachment
  result.normalAttachment = result.dstAlphaMode != DstAlphaMode::DualSource && rng.chance(20);
  return result;
}

// ---------------------------------------------------------------------------------------------------------------
// Coverage
// ---------------------------------------------------------------------------------------------------------------

using Feature = std::tuple<std::string_view, u32, u32>; // name, which one, value
using Features = std::set<Feature>;

// what a config makes the shader do. state nothing reads doesn't count.
Features features_of(const TestCase& test) {
  Features seen;
  const auto hit = [&](std::string_view name, u32 which, u32 value) { seen.emplace(name, which, value); };
  const auto& config = test.config;
  const auto info = build_shader_info(config);
  hit("line mode", 0, config.lineMode);
  hit("dst alpha", 0, underlying(test.dstAlphaMode));
  hit("force alpha one", 0, config.forceAlphaOne);
  if (test.normalAttachment) {
    hit("normal attachment", info.lightingEnabled, config.attrs[GX_VA_NRM].attrType != GX_NONE);
  }
  if (config.fogType != GX_FOG_NONE) {
    hit("fog", config.fogRangeEnabled, config.fogType);
    hit("fog on z texture", 0, info.usesZTexture);
  }
  if (info.usesZTexture) {
    hit("z texture", config.zTextureOp, config.zTextureFormat);
  }

  for (u32 i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto& attr = config.attrs[i];
    hit("attribute", i, attr.attrType);
    if (attr.attrType == GX_NONE || i < GX_VA_POS) {
      continue;
    }
    if (i == GX_VA_POS) {
      hit("position format", attr.cnt, attr.compType);
    } else if (i == GX_VA_NRM) {
      hit("normal format", attr.cnt == 3 ? 0 : attr.nbt3 ? 2 : 1, attr.compType);
      hit("normal source", attr.cnt == 3 ? 0 : attr.nbt3 ? 2 : 1, attr.attrType);
    } else if (i <= GX_VA_CLR1) {
      hit("color format", i - GX_VA_CLR0, attr.compType);
    } else {
      hit("texcoord format", attr.cnt, attr.compType);
    }
    if (is_indexed(attr)) {
      hit("endian", attr.attrType, attr.le);
    }
    if (attr.frac > 15 && attr.compType != GX_F32 && i != GX_VA_CLR0 && i != GX_VA_CLR1) {
      hit("large fraction", 0, 0);
    }
  }
  if (info.sampledColorChannels.any()) {
    hit("vertex colors", config.attrs[GX_VA_CLR0].attrType != GX_NONE, config.attrs[GX_VA_CLR1].attrType != GX_NONE);
  }
  for (u32 i = 0; i < MaxColorChannels; ++i) {
    if (!info.sampledColorChannels.test(i % 2)) {
      continue;
    }
    const auto& channel = config.colorChannels[i];
    hit("lighting", i, channel.lightingEnabled);
    hit("material source", i, channel.matSrc);
    if (channel.lightingEnabled) {
      hit("ambient source", i, channel.ambSrc);
      hit("light function", i / 2, channel.diffFn * 3 + channel.attnFn);
    }
  }

  for (u32 i = 0; i < MaxTexCoord; ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    hit("texgen", 0, i);
    hit("texgen type", 0, tcg.type);
    if (is_emboss_texgen(tcg.type)) {
      continue;
    }
    hit("texgen source", 0, tcg.src);
    hit("texgen normalize", 0, tcg.normalize);
    hit("texgen ab11", 0, tcg.inputFormAB11);
    hit("post matrix", 0, tcg.postMtx == GX_PTIDENTITY ? MaxPTTexMtx : (tcg.postMtx - GX_PTTEXMTX0) / 3);
    if (tcg.type != GX_TG_SRTG) {
      const bool indexed = info.indexAttr.test(GX_VA_TEX0MTXIDX + i);
      hit("texgen matrix", indexed, indexed ? 0 : tcg.mtx / 3);
    }
  }

  hit("tev stages", 0, config.tevStageCount);
  hit("indirect stages", 0, config.numIndStages);
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    const std::array colorArgs{stage.colorPass.a, stage.colorPass.b, stage.colorPass.c, stage.colorPass.d};
    const std::array alphaArgs{stage.alphaPass.a, stage.alphaPass.b, stage.alphaPass.c, stage.alphaPass.d};
    for (u32 arg = 0; arg < 4; ++arg) {
      hit("color argument", arg, colorArgs[arg]);
      hit("alpha argument", arg, alphaArgs[arg]);
    }
    const std::array ops{&stage.colorOp, &stage.alphaOp};
    for (u32 pass = 0; pass < 2; ++pass) {
      const auto& op = *ops[pass];
      hit("tev op", pass, op.op);
      hit("tev clamp", pass, op.clamp);
      hit("tev output", pass, op.outReg);
      if (op.op <= GX_TEV_SUB) {
        hit("tev bias and scale", pass, op.bias * 4 + op.scale);
      }
    }
    if (reads_color_arg(stage, GX_CC_KONST)) {
      hit("color konst", 0, stage.kcSel);
    }
    if (reads_alpha_arg(stage, GX_CA_KONST)) {
      hit("alpha konst", 0, stage.kaSel);
    }
    const auto swap = [&](std::string_view name, GXTevSwapSel select) {
      const auto& table = config.tevSwapTable[select];
      hit(name, 0, select);
      hit("swap red", 0, table.red);
      hit("swap green", 0, table.green);
      hit("swap blue", 0, table.blue);
      hit("swap alpha", 0, table.alpha);
    };
    if (reads_raster(stage)) {
      hit("channel", 0, stage.channelId);
      if (is_alpha_bump_channel(stage.channelId)) {
        const bool active = stage.indTexStage < config.numIndStages;
        hit("bump alpha", active, stage.indTexAlphaSel);
        if (active && stage.indTexAlphaSel != GX_ITBA_OFF) {
          hit("bump format", stage.channelId, stage.indTexFormat);
        }
      } else if (stage.channelId != GX_COLOR_ZERO && stage.channelId != GX_COLOR_NULL) {
        swap("raster swap", stage.tevSwapRas);
      }
    }
    if (uses_texture_sample(stage)) {
      hit("texture", 0, stage.texMapId);
      swap("texture swap", stage.tevSwapTex);
    }
    if (tev_stage_uses_coord_state(config, i)) {
      hit("indirect wrap s", 0, stage.indTexWrapS);
      hit("indirect wrap t", 0, stage.indTexWrapT);
      hit("indirect add previous", 0, stage.indTexAddPrev);
    }
    if (stage.indTexMtxId != GX_ITM_OFF && stage.indTexStage < config.numIndStages) {
      hit("indirect matrix", 0, stage.indTexMtxId);
      hit("indirect format", stage.indTexFormat, stage.indTexBiasSel);
    }
  }
  for (u32 i = 0; i < MaxIndStages; ++i) {
    if (info.usedIndStages.test(i)) {
      hit("indirect stage", 0, i);
      hit("indirect scale s", 0, config.indStages[i].scaleS);
      hit("indirect scale t", 0, config.indStages[i].scaleT);
    }
  }
  if (config.alphaCompare) {
    hit("alpha compare", config.alphaCompare.op, config.alphaCompare.comp0 * 8 + config.alphaCompare.comp1);
  }
  return seen;
}

Features expected_features(bool dualSource) {
  Features all;
  const auto one = [&](std::string_view name, u32 which, u32 first, u32 count) {
    for (u32 i = 0; i < count; ++i) {
      all.emplace(name, which, first + i);
    }
  };
  const auto each = [&](std::string_view name, u32 whichCount, u32 count) {
    for (u32 which = 0; which < whichCount; ++which) {
      one(name, which, 0, count);
    }
  };
  each("line mode", 1, 4);
  each("dst alpha", 1, dualSource ? 3 : 2);
  each("force alpha one", 1, 2);
  each("normal attachment", 2, 2);
  each("fog on z texture", 1, 2);
  for (const u32 type : FogTypes) {
    one("fog", 0, type, 1);
    one("fog", 1, type, 1);
  }
  for (u32 op = 1; op <= 3; ++op) {
    one("z texture", op, 0, 4);
  }
  for (u32 i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
    one("attribute", i, GX_NONE, 2);
  }
  one("attribute", GX_VA_POS, GX_DIRECT, 3);
  for (u32 i = GX_VA_NRM; i <= GX_VA_TEX7; ++i) {
    one("attribute", i, GX_NONE, 4);
  }
  one("position format", 2, GX_U8, 5);
  one("position format", 3, GX_U8, 5);
  each("normal format", 3, 5);
  for (u32 layout = 0; layout < 3; ++layout) {
    one("normal source", layout, GX_DIRECT, 3);
  }
  each("color format", 2, 6);
  one("texcoord format", 1, GX_U8, 5);
  one("texcoord format", 2, GX_U8, 5);
  one("endian", GX_INDEX8, 0, 2);
  one("endian", GX_INDEX16, 0, 2);
  one("large fraction", 0, 0, 1);
  each("vertex colors", 2, 2); // 0, 1 is the lone second color
  each("lighting", 4, 2);
  each("material source", 4, 2);
  each("ambient source", 4, 2);
  each("light function", 2, 9);
  each("texgen", 1, MaxTexCoord);
  each("texgen type", 1, GX_TG_SRTG + 1);
  each("texgen source", 1, GX_MAX_TEXGENSRC + 1);
  each("texgen normalize", 1, 2);
  each("texgen ab11", 1, 2);
  each("post matrix", 1, MaxPTTexMtx + 1);
  one("texgen matrix", 0, GX_TEXMTX0 / 3, MaxTexMtx + 1); // identity comes last
  one("texgen matrix", 1, 0, 1);
  one("tev stages", 0, 1, MaxTevStages);
  each("indirect stages", 1, MaxIndStages + 1);
  each("color argument", 4, GX_CC_ZERO + 1);
  each("alpha argument", 4, GX_CA_ZERO + 1);
  for (const auto op : TevOps) {
    one("tev op", 0, op, 1);
    one("tev op", 1, op, 1);
  }
  each("tev clamp", 2, 2);
  each("tev output", 2, MaxTevRegs);
  each("tev bias and scale", 2, 12);
  each("color konst", 1, 32);
  each("alpha konst", 1, 32);
  for (const auto channel : Channels) {
    one("channel", 0, channel, 1);
  }
  each("bump alpha", 2, GX_MAX_ITBALPHA);
  one("bump format", GX_ALPHA_BUMP, 0, GX_MAX_ITFORMAT);
  one("bump format", GX_ALPHA_BUMPN, 0, GX_MAX_ITFORMAT);
  for (const std::string_view name :
       {"raster swap", "texture swap", "swap red", "swap green", "swap blue", "swap alpha"}) {
    each(name, 1, 4);
  }
  each("texture", 1, MaxTextures);
  each("indirect wrap s", 1, GX_MAX_ITWRAP);
  each("indirect wrap t", 1, GX_MAX_ITWRAP);
  each("indirect add previous", 1, 2);
  for (const auto matrix : IndirectMatrices) {
    if (matrix != GX_ITM_OFF) {
      one("indirect matrix", 0, matrix, 1);
    }
  }
  each("indirect format", GX_MAX_ITFORMAT, GX_MAX_ITBIAS);
  each("indirect stage", 1, MaxIndStages);
  each("indirect scale s", 1, GX_MAX_ITSCALE);
  each("indirect scale t", 1, GX_MAX_ITSCALE);
  each("alpha compare", GX_MAX_ALPHAOP, 64);
  for (u32 op = 0; op < GX_MAX_ALPHAOP; ++op) {
    all.erase(Feature{"alpha compare", op, GX_ALWAYS * 8 + GX_ALWAYS}); // off
  }
  return all;
}

// the first ones as they come, then only those that add something still missing
std::vector<TestCase> random_cases(bool dualSource) {
  std::vector<TestCase> cases;
  auto missing = expected_features(dualSource);
  const size_t wanted = missing.size();
  for (u32 index = 0; index < RandomConfigs || (!missing.empty() && index < 200'000); ++index) {
    auto candidate = random_case(index, dualSource);
    size_t added = 0;
    for (const auto& feature : features_of(candidate)) {
      added += missing.erase(feature);
    }
    if (index < RandomConfigs || added != 0) {
      cases.push_back(std::move(candidate));
    }
  }
  fmt::println("{} random configs cover {} of {} features", cases.size(), wanted - missing.size(), wanted);
  for (const auto& [name, which, value] : missing) {
    ADD_FAILURE() << "never covered: " << name << " " << which << " " << value;
  }
  return cases;
}

std::string describe(const TestCase& test) {
  const auto& config = test.config;
  const auto info = build_shader_info(config);
  std::string text = fmt::format("{} tev, {} textures, {} texgens", config.tevStageCount, info.sampledTextures.count(),
                                 info.sampledTexCoords.count());
  const auto add = [&](bool present, std::string_view name) {
    if (present) {
      text += ", ";
      text += name;
    }
  };
  bool comparesTev = false;
  bool addsPrevious = false;
  bool bumpAlpha = false;
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    comparesTev |= stage.colorOp.op > GX_TEV_SUB || stage.alphaOp.op > GX_TEV_SUB;
    addsPrevious |= stage.indTexAddPrev;
    bumpAlpha |= is_alpha_bump_channel(stage.channelId) && reads_raster(stage);
  }
  add(comparesTev, "tev compare");
  add(info.usedIndStages.any(), fmt::format("{} indirect", info.usedIndStages.count()));
  add(addsPrevious, "add previous");
  add(bumpAlpha, "bump alpha");
  add(info.lightingEnabled, "lighting");
  add(has_binormals(config), "nbt");
  for (u32 i = 0; i < MaxTexCoord; ++i) {
    if (info.sampledTexCoords.test(i)) {
      const auto& tcg = config.tcgs[i];
      add(true, fmt::format("texgen{} type {} src {}", i, static_cast<u32>(tcg.type), static_cast<u32>(tcg.src)));
    }
  }
  add(config.lineMode != 0, fmt::format("line mode {}", u32{config.lineMode}));
  add(config.fogType != GX_FOG_NONE, fmt::format("fog {}{}", config.fogType, config.fogRangeEnabled ? " range" : ""));
  add(info.usesZTexture, fmt::format("z texture {} format {}", u32{config.zTextureOp}, u32{config.zTextureFormat}));
  add(static_cast<bool>(config.alphaCompare),
      fmt::format("alpha compare {} {} op {} {} {}", static_cast<u32>(config.alphaCompare.comp0),
                  config.alphaCompare.ref0, static_cast<u32>(config.alphaCompare.op),
                  static_cast<u32>(config.alphaCompare.comp1), config.alphaCompare.ref1));
  add(config.forceAlphaOne, "force alpha one");
  add(test.dstAlphaMode == DstAlphaMode::Replace, "replace dst alpha");
  add(test.dstAlphaMode == DstAlphaMode::DualSource, "dual source");
  add(test.normalAttachment, "normal attachment");
  return text;
}

// ---------------------------------------------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------------------------------------------

bool comp_signed(u8 compType) { return compType != GX_U8 && compType != GX_U16; }

// how far from zero to go: `wanted`, or more if the format would have fewer than `steps` steps in it
float comp_extent(u8 compType, u8 frac, float wanted, float steps) {
  constexpr std::array Limits{255.f, 127.f, 65535.f, 32767.f};
  if (compType == GX_F32) {
    return wanted;
  }
  const float step = std::ldexp(1.f, -int{frac});
  return std::min(Limits[compType] * step, std::max(wanted, steps * step));
}

void put_u16(u8* out, u16 value, bool le) {
  out[le ? 0 : 1] = static_cast<u8>(value);
  out[le ? 1 : 0] = static_cast<u8>(value >> 8);
}

// returns the value the shader will read back
float put_component(u8* out, u8 compType, u8 frac, float value, bool le) {
  if (compType == GX_F32) {
    const auto bits = std::bit_cast<u32>(value);
    put_u16(out + (le ? 0 : 2), static_cast<u16>(bits), le);
    put_u16(out + (le ? 2 : 0), static_cast<u16>(bits >> 16), le);
    return value;
  }
  constexpr std::array<std::pair<int, int>, 4> Ranges{{{0, 255}, {-128, 127}, {0, 65535}, {-32768, 32767}}};
  const auto [low, high] = Ranges[compType];
  const int raw = std::clamp(static_cast<int>(std::lround(std::ldexp(value, frac))), low, high);
  if (compType == GX_U8 || compType == GX_S8) {
    *out = static_cast<u8>(raw);
  } else {
    put_u16(out, static_cast<u16>(raw), le);
  }
  return std::ldexp(static_cast<float>(raw), -int{frac});
}

struct Axis {
  float center;
  float half;
};

Axis position_axis(const AttrConfig& position, int axis) {
  const float extent = comp_extent(position.compType, position.frac, 4.f, 250.f);
  if (axis == 2) {
    // stays above zero, as it can end up as the divisor of a projected texture coordinate
    return position.cnt == 2 ? Axis{0.f, 1.f} : Axis{extent * 0.625f, extent * 0.375f};
  }
  return comp_signed(position.compType) ? Axis{0.f, extent} : Axis{extent * 0.5f, extent * 0.5f};
}

float normal_extent(const AttrConfig& normal) { return comp_extent(normal.compType, normal.frac, 1.f, 32.f); }
float texcoord_extent(const AttrConfig& texcoord) { return comp_extent(texcoord.compType, texcoord.frac, 2.f, 40.f); }

using Point = std::array<float, 3>;

// one value of an attribute. positions are placed in the -1..1 box, at `place` if given, and returned as read.
Point write_element(Rng& rng, GXAttr attr, const AttrConfig& mapping, u8* out, const Point* place = nullptr) {
  Point result{};
  const bool le = is_indexed(mapping) && mapping.le;
  if (attr < GX_VA_POS) {
    // the upper two bits aren't part of the index
    const u32 first = attr == GX_VA_PNMTXIDX ? u32{GX_PNMTX0} : u32{GX_TEXMTX0};
    *out = static_cast<u8>((first + 3 * rng.below(MaxPnMtx)) | (rng.below(4) << 6));
    return result;
  }
  const u32 compSize = comp_type_size(attr, static_cast<GXCompType>(mapping.compType));
  if (attr == GX_VA_CLR0 || attr == GX_VA_CLR1) {
    for (u32 i = 0; i < compSize; ++i) {
      out[i] = static_cast<u8>(rng.next());
    }
    return result;
  }
  const auto put = [&](u32 i, float value) {
    return put_component(out + i * compSize, mapping.compType, mapping.frac, value, le);
  };
  if (attr == GX_VA_POS) {
    for (u32 i = 0; i < mapping.cnt; ++i) {
      const auto axis = position_axis(mapping, static_cast<int>(i));
      const float at = place != nullptr ? (*place)[i] : rng.range(-1.f, 1.f);
      result[i] = put(i, axis.center + axis.half * at);
    }
  } else if (attr == GX_VA_NRM) {
    const float extent = normal_extent(mapping);
    const float low = comp_signed(mapping.compType) ? -1.f : 0.f;
    for (u32 vector = 0; vector < mapping.cnt / 3u; ++vector) {
      const float x = rng.range(low, 1.f);
      const float y = rng.range(low, 1.f);
      const float z = rng.range(0.2f, 1.f);
      const float scale = extent / std::sqrt(x * x + y * y + z * z);
      put(vector * 3 + 0, x * scale);
      put(vector * 3 + 1, y * scale);
      put(vector * 3 + 2, z * scale);
    }
  } else {
    const float extent = texcoord_extent(mapping);
    for (u32 i = 0; i < mapping.cnt; ++i) {
      put(i, rng.range(comp_signed(mapping.compType) ? -0.5f * extent : 0.f, extent));
    }
  }
  return result;
}

// size of what a texgen reads, to give it a matrix that lands on a sensible part of the texture
float texgen_source_extent(const ShaderConfig& config, u32 texgen) {
  auto src = config.tcgs[texgen].src;
  for (u32 i = 0; i < MaxTexCoord && src >= GX_TG_TEXCOORD0 && src <= GX_TG_TEXCOORD6; ++i) {
    src = config.tcgs[src - GX_TG_TEXCOORD0].src;
  }
  float extent = 1.f;
  if (src == GX_TG_POS) {
    const auto x = position_axis(config.attrs[GX_VA_POS], 0);
    extent = x.center + x.half;
  } else if (src >= GX_TG_NRM && src <= GX_TG_TANGENT && config.attrs[GX_VA_NRM].attrType != GX_NONE) {
    extent = normal_extent(config.attrs[GX_VA_NRM]);
  } else if (src >= GX_TG_TEX0 && src <= GX_TG_TEX7) {
    const auto& attr = config.attrs[GX_VA_TEX0 + (src - GX_TG_TEX0)];
    extent = attr.attrType != GX_NONE ? texcoord_extent(attr) : 1.f;
  }
  return std::max(extent, 1e-6f);
}

struct SceneShape {
  u32 width = TargetSize;
  u32 height = TargetSize;
  u32 fullScreenLayers = 0; // random geometry if zero, needs float positions
};

// the part of a scene that isn't in g_gxState
struct Scene {
  std::vector<u8> vertices;
  std::array<std::vector<u8>, MaxIndexAttr> arrays;
  std::vector<float> fogRange;
  u32 vertexCount = 0;
};

// a few textures with unrelated mip levels, so that a different level of detail shows
std::vector<gfx::TextureHandle> s_textures;

void create_textures() {
  Rng rng{77};
  constexpr std::array<std::pair<u32, u32>, 11> Sizes{{{64, 64},
                                                       {128, 32},
                                                       {32, 128},
                                                       {256, 256},
                                                       {8, 8},
                                                       {16, 64},
                                                       {64, 16},
                                                       {100, 60},
                                                       {4, 4},
                                                       {128, 128},
                                                       {512, 256}}};
  for (u32 index = 0; index < Sizes.size() * 2; ++index) {
    const auto [width, height] = Sizes[index % Sizes.size()];
    const u32 mips = index % 5 == 4 ? 1 : static_cast<u32>(std::bit_width(std::max(width, height)));
    const wgpu::TextureDescriptor descriptor{
        .label = "Uber test texture",
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst,
        .size = {width, height, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
        .mipLevelCount = mips,
    };
    const auto texture = webgpu::g_device.CreateTexture(&descriptor);
    for (u32 mip = 0; mip < mips; ++mip) {
      const wgpu::Extent3D size{std::max(width >> mip, 1u), std::max(height >> mip, 1u), 1};
      std::vector<u8> texels(size_t{size.width} * size.height * 4);
      const bool noise = index % 3 == 0;
      const u32 block = 1 + rng.below(4);
      std::array<u32, 4> slopeX{rng.below(8), rng.below(8), rng.below(8), rng.below(8)};
      std::array<u32, 4> slopeY{rng.below(8), rng.below(8), rng.below(8), rng.below(8)};
      std::array<u32, 4> start{rng.below(256), rng.below(256), rng.below(256), rng.below(256)};
      for (u32 y = 0; y < size.height; ++y) {
        for (u32 x = 0; x < size.width; ++x) {
          for (u32 c = 0; c < 4; ++c) {
            const u32 gradient = start[c] + x * slopeX[c] + y * slopeY[c];
            // every other gradient has hard edges in it
            const u32 step = index % 3 == 1 ? 0 : ((x / block + y / block) % 2) * 96;
            texels[(size_t{y} * size.width + x) * 4 + c] = static_cast<u8>(noise ? rng.next() : gradient + step);
          }
        }
      }
      const wgpu::TexelCopyTextureInfo destination{.texture = texture, .mipLevel = mip};
      const wgpu::TexelCopyBufferLayout layout{.bytesPerRow = size.width * 4, .rowsPerImage = size.height};
      webgpu::g_queue.WriteTexture(&destination, texels.data(), texels.size(), &layout, &size);
    }
    s_textures.push_back(std::make_shared<gfx::TextureRef>(texture, texture.CreateView(), wgpu::TextureView{},
                                                           descriptor.size, descriptor.format, mips, GX_TF_RGBA8));
  }
}

gfx::TextureBind random_texture(Rng& rng) {
  const auto handle = rng.pick_from(s_textures);
  const u32 mips = handle->mipCount;
  // near, near mip near, near mip linear, linear, linear mip near, linear mip linear
  const u32 minFilter = mips == 1 ? rng.below(2) * 4 : rng.pick_from(std::array{0u, 1u, 2u, 4u, 5u, 6u, 6u, 6u});
  const u32 aniso = mips > 1 && rng.chance(20) ? 1 + rng.below(2) : 0;
  const auto lodBias = static_cast<u8>(static_cast<s8>(static_cast<int>(rng.below(129)) - 64)); // -2..2
  const u32 wrapS = rng.below(3);
  const u32 wrapT = rng.below(3);
  const u32 magFilter = rng.below(2);
  GXTexObj_ object;
  object.mode0 = wrapS | (wrapT << 2) | (magFilter << 4) | (minFilter << 5) | (u32{lodBias} << 9) | (aniso << 19);
  const u32 minLod = mips > 1 && rng.chance(25) ? rng.pick_from(std::array{8u, 20u}) : 0;
  object.mode1 = minLod | (((mips - 1) * 16) << 8);
  object.mWidth = handle->size.width;
  object.mHeight = handle->size.height;
  object.mFormat = GX_TF_RGBA8;
  object.flags = mips > 1 ? 1 : 0;
  return {object, handle};
}

Vec4<float> random_color(Rng& rng) {
  const auto channel = [&] { return static_cast<float>(rng.below(256)) / 255.f; };
  return {channel(), channel(), channel(), channel()};
}

float transform_row(const Vec4<float>& row, const Point& p) {
  return row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
}

// fills g_gxState with everything the uniform block is made of, and returns the vertex data that goes with it
Scene make_scene(Rng& rng, const ShaderConfig& config, const SceneShape& shape = {}) {
  auto& state = g_gxState;
  const bool fullScreen = shape.fullScreenLayers != 0;
  Scene scene;
  scene.vertexCount = fullScreen ? shape.fullScreenLayers * 3 : SceneVertices;
  scene.vertices.resize(size_t{scene.vertexCount} * config.vtxStride);
  state.currentPnMtx = rng.below(MaxPnMtx);

  std::vector<Point> positions(scene.vertexCount);
  std::vector<u32> matrices(scene.vertexCount, state.currentPnMtx);
  for (u32 i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& mapping = config.attrs[i];
    if (mapping.attrType == GX_NONE) {
      continue;
    }
    const auto in_vertex = [&](u32 vertex) {
      return &scene.vertices[size_t{vertex} * config.vtxStride + mapping.offset];
    };
    if (mapping.attrType == GX_DIRECT) {
      constexpr std::array<std::array<float, 2>, 3> Corners{{{-1.f, -1.f}, {3.f, -1.f}, {-1.f, 3.f}}};
      for (u32 vertex = 0; vertex < scene.vertexCount; ++vertex) {
        const auto& corner = Corners[vertex % 3];
        const Point place{corner[0], corner[1], 0.f};
        const auto written = write_element(rng, attr, mapping, in_vertex(vertex), fullScreen ? &place : nullptr);
        if (attr == GX_VA_POS) {
          positions[vertex] = written;
        } else if (attr == GX_VA_PNMTXIDX) {
          matrices[vertex] = (*in_vertex(vertex) & 0x3fu) / 3;
        }
      }
      continue;
    }
    const u32 size = comp_type_size(attr, static_cast<GXCompType>(mapping.compType)) * mapping.cnt;
    const u32 count = mapping.stride < size ? 1 : mapping.attrType == GX_INDEX8 ? 200 : 400;
    auto& array = scene.arrays[i - GX_VA_POS];
    array.resize(size_t{mapping.stride} * (count - 1) + size);
    std::vector<Point> elements(count);
    for (u32 element = 0; element < count; ++element) {
      elements[element] = write_element(rng, attr, mapping, &array[size_t{element} * mapping.stride]);
    }
    for (u32 vertex = 0; vertex < scene.vertexCount; ++vertex) {
      for (u32 part = 0; part < (mapping.nbt3 ? 3u : 1u); ++part) {
        const u32 index = rng.below(count);
        if (mapping.attrType == GX_INDEX8) {
          in_vertex(vertex)[part] = static_cast<u8>(index);
        } else {
          put_u16(in_vertex(vertex) + part * 2, static_cast<u16>(index), false);
        }
        if (attr == GX_VA_POS) {
          positions[vertex] = elements[index];
        }
      }
    }
  }

  // every matrix maps the position box to a tilted one that fills the view
  constexpr Point BoxSize{1.3f, 1.3f, 0.5f};
  constexpr float BoxDistance = 3.f;
  for (auto& matrix : state.pnMtx) {
    const float yaw = fullScreen ? 0.f : rng.range(-0.4f, 0.4f);
    const float pitch = fullScreen ? 0.f : rng.range(-0.4f, 0.4f);
    const float roll = fullScreen ? 0.f : rng.range(-M_PIF, M_PIF);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);
    const float cr = std::cos(roll), sr = std::sin(roll);
    const std::array<Point, 3> rotation{{
        {cr * cy, cr * sy * sp - sr * cp, cr * sy * cp + sr * sp},
        {sr * cy, sr * sy * sp + cr * cp, sr * sy * cp - cr * sp},
        {-sy, cy * sp, cy * cp},
    }};
    const float normalScale = rng.range(0.5f, 2.f);
    const std::array positionRows{&matrix.pos.m0, &matrix.pos.m1, &matrix.pos.m2};
    const std::array normalRows{&matrix.nrm.m0, &matrix.nrm.m1, &matrix.nrm.m2};
    for (u32 row = 0; row < 3; ++row) {
      float offset = row == 2 ? -BoxDistance : 0.f;
      for (u32 column = 0; column < 3; ++column) {
        const auto axis = position_axis(config.attrs[GX_VA_POS], static_cast<int>(column));
        const float value = rotation[row][column] * BoxSize[column] / axis.half;
        (*positionRows[row])[column] = value;
        (*normalRows[row])[column] = rotation[row][column] * normalScale;
        offset -= value * axis.center;
      }
      (*positionRows[row])[3] = offset;
      (*normalRows[row])[3] = 0.f;
    }
  }

  std::vector<float> viewDepths(scene.vertexCount);
  for (u32 vertex = 0; vertex < scene.vertexCount; ++vertex) {
    viewDepths[vertex] = -transform_row(state.pnMtx[matrices[vertex]].pos.m2, positions[vertex]);
  }
  // sometimes the closest vertex sits right on the near plane, where rounding can push it through
  const float closest = *std::ranges::min_element(viewDepths);
  const float zNear = !fullScreen && rng.chance(25) ? std::max(closest, 0.2f) : 1.f;
  const float zFar = 6.f;
  const float aspect = 1.f / 1.15f;
  const bool perspective = rng.chance(60);
  state.projType = perspective ? GX_PERSPECTIVE : GX_ORTHOGRAPHIC;
  if (perspective) {
    state.proj.m0 = {BoxDistance * aspect, 0.f, rng.range(-0.1f, 0.1f), 0.f};
    state.proj.m1 = {0.f, BoxDistance * aspect, rng.range(-0.1f, 0.1f), 0.f};
    state.proj.m2 = {0.f, 0.f, -zNear / (zFar - zNear), -(zFar * zNear) / (zFar - zNear)};
    state.proj.m3 = {0.f, 0.f, -1.f, 0.f};
  } else {
    state.proj.m0 = {aspect, 0.f, 0.f, rng.range(-0.1f, 0.1f)};
    state.proj.m1 = {0.f, aspect, 0.f, rng.range(-0.1f, 0.1f)};
    state.proj.m2 = {0.f, 0.f, -1.f / (zFar - zNear), -zFar / (zFar - zNear)};
    state.proj.m3 = {0.f, 0.f, 0.f, 1.f};
  }
  state.renderViewport = {0.f, 0.f, static_cast<float>(shape.width), static_cast<float>(shape.height), 0.f, 1.f};
  state.logicalViewport = {0.f, 0.f, static_cast<float>(shape.width) * 0.5f, static_cast<float>(shape.height) * 0.4f,
                           0.f, 1.f};

  // fog starts and ends within the depths of the scene
  float fogFrom = 1.f;
  float fogTo = 0.f;
  for (const float distance : viewDepths) {
    const float depth =
        perspective ? zNear * (zFar - distance) / ((zFar - zNear) * distance) : (zFar - distance) / (zFar - zNear);
    const float forward = std::clamp(1.f - depth, 0.f, 1.f);
    fogFrom = std::min(fogFrom, forward);
    fogTo = std::max(fogTo, forward);
  }
  if (config.zTextureOp != GX_ZT_DISABLE || fogTo - fogFrom < 0.01f) {
    fogFrom = 0.f;
    fogTo = 1.f;
  }
  state.fog.color = random_color(rng);
  state.fog.b = rng.range(1.05f, 2.f);
  const float fogSpan = rng.range(1.f, 1.6f);
  if ((config.fogType & 8) != 0) {
    state.fog.a = fogSpan / (fogTo - fogFrom);
    state.fog.c = state.fog.a * fogFrom + rng.range(0.f, 0.2f);
  } else {
    const float first = 1.f / (state.fog.b - fogFrom);
    const float last = 1.f / (state.fog.b - fogTo);
    state.fog.a = fogSpan / (last - first);
    state.fog.c = state.fog.a * first + rng.range(0.f, 0.2f);
  }
  state.fog.rangeCenter = static_cast<s16>(rng.below(shape.width));
  for (auto& k : state.fog.rangeK) {
    k = static_cast<u16>(rng.below(1024));
  }
  for (u32 x = 0; x < shape.width; ++x) {
    const float side = (static_cast<float>(x) + 0.5f) / static_cast<float>(shape.width) - 0.5f;
    scene.fogRange.push_back(std::sqrt(1.f + side * side * 2.f));
  }

  for (auto& light : state.lights) {
    light.pos = {rng.range(-1.5f, 1.5f), rng.range(-1.5f, 1.5f), -BoxDistance + rng.range(0.8f, 2.5f)};
    light.dir = {rng.range(-1.f, 1.f), rng.range(-1.f, 1.f), rng.range(0.1f, 1.f)};
    light.color = random_color(rng);
    light.cosAtt = {rng.range(-0.2f, 1.f), rng.range(-0.5f, 1.f), rng.range(-0.5f, 1.f)};
    light.distAtt = {rng.range(0.4f, 1.f), rng.range(0.f, 0.5f), rng.range(0.f, 0.3f)};
    if (rng.chance(5)) {
      light.distAtt = {0.f, 0.f, 0.f};
    }
  }
  for (auto& channel : state.colorChannelState) {
    channel.matColor = random_color(rng);
    channel.ambColor = random_color(rng);
    channel.lightMask = rng.chance(10) ? 0 : (rng.next() & 0xFF) | (1u << rng.below(GX::MaxLights));
  }
  for (auto& reg : state.colorRegs) {
    // signed with 11 bits
    const auto wide = [&] { return static_cast<float>(static_cast<int>(rng.below(2048)) - 1024) / 255.f; };
    if (rng.chance(50)) {
      reg = random_color(rng);
    } else {
      reg = {wide(), wide(), wide(), wide()};
    }
  }
  for (auto& konst : state.kcolors) {
    konst = random_color(rng);
  }

  std::array<float, MaxTexMtx> extents{};
  float identityExtent = 1.f;
  for (u32 i = 0; i < MaxTexCoord; ++i) {
    const float extent = texgen_source_extent(config, i);
    const u32 mtx = config.tcgs[i].mtx;
    if (config.attrs[GX_VA_TEX0MTXIDX + i].attrType != GX_NONE) {
      for (auto& other : extents) {
        other = std::max(other, extent);
      }
    } else if (mtx >= GX_TEXMTX0 && mtx <= GX_TEXMTX9) {
      auto& other = extents[(mtx - GX_TEXMTX0) / 3];
      other = std::max(other, extent);
    } else {
      identityExtent = std::max(identityExtent, extent);
    }
  }
  for (u32 i = 0; i < MaxTexMtx; ++i) {
    const float scale = 1.f / (extents[i] > 0.f ? extents[i] : 1.f);
    const auto row = [&] {
      const float zoom = rng.range(0.5f, 3.f) * scale;
      return Vec4<float>{rng.range(-1.f, 1.f) * zoom, rng.range(-1.f, 1.f) * zoom, rng.range(-1.f, 1.f) * zoom,
                         rng.range(-1.f, 1.f)};
    };
    state.texMtxs[i].m0 = row();
    state.texMtxs[i].m1 = row();
    if (rng.chance(10)) {
      state.texMtxs[i].m2 = {0.f, 0.f, 0.f, 0.f}; // projects by zero
    } else {
      state.texMtxs[i].m2 = {rng.range(0.f, 0.2f) * scale, rng.range(0.f, 0.2f) * scale, rng.range(0.f, 0.1f) * scale,
                             1.f};
    }
  }
  for (auto& matrix : state.ptTexMtxs) {
    const auto row = [&] {
      return Vec4<float>{rng.range(-1.f, 1.f), rng.range(-1.f, 1.f), rng.range(-0.5f, 0.5f), rng.range(-1.f, 1.f)};
    };
    matrix.m0 = row();
    matrix.m1 = row();
    matrix.m2 = {rng.range(-0.05f, 0.05f) / identityExtent, rng.range(-0.05f, 0.05f) / identityExtent, 0.5f, 0.5f};
  }

  for (u32 i = 0; i < MaxTextures; ++i) {
    state.textures[i] = random_texture(rng);
    auto& scale = state.texCoordScales[i];
    scale.scaleS = static_cast<u16>(state.textures[i].texObj.width() - 1);
    scale.scaleT = static_cast<u16>(state.textures[i].texObj.height() - 1);
    scale.lineOffset = rng.chance(50);
    scale.pointOffset = rng.chance(50);
  }
  for (auto& matrix : state.indTexMtxs) {
    const auto mantissa = [&] { return static_cast<float>(static_cast<int>(rng.below(2048)) - 1024) / 1024.f; };
    matrix.mtx.m0 = {mantissa(), mantissa()};
    matrix.mtx.m1 = {mantissa(), mantissa()};
    matrix.mtx.m2 = {mantissa(), mantissa()};
    // mostly offsets of a few texels, now and then the whole range
    matrix.scaleExp =
        static_cast<s8>(rng.chance(75) ? -7 + static_cast<int>(rng.below(5)) : -17 + static_cast<int>(rng.below(32)));
  }
  state.lineWidth = static_cast<u8>(60 + rng.below(196));
  state.pointSize = static_cast<u8>(60 + rng.below(196));
  state.lineTexOffset = rng.pick<GXTexOffset>(GX_MAX_TEXOFFSET);
  state.pointTexOffset = rng.pick<GXTexOffset>(GX_MAX_TEXOFFSET);
  state.lineHalfAspect = rng.chance(50);
  state.zTextureBias = rng.chance(50) ? 0 : rng.next() & 0xFFFFFF;
  return scene;
}

// ---------------------------------------------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------------------------------------------

struct Draw {
  DrawImmediateData immediates;
  u32 uniformOffset = 0;
  wgpu::BindGroup textures;
  u32 vertexCount = 0;
  u8 lineMode = 0;
};

// collects what draws read, and puts it in the renderer's own buffers
class Uploads {
public:
  // uses the scene g_gxState is set up for
  Draw add(Rng& rng, const Scene& scene, const ShaderConfig& config) {
    Draw draw{.vertexCount = scene.vertexCount, .lineMode = config.lineMode};
    g_gxState.colorChannelConfig = config.colorChannels;
    const auto info = build_shader_info(config);

    // whatever comes after the block has to stay unread
    BlendedFields fields;
    build_uniform(info, config, m_scratch, fields);
    EXPECT_LE(m_scratch.size(), info.uniformSize);
    draw.uniformOffset = static_cast<u32>(m_uniforms.size());
    m_uniforms.resize(m_uniforms.size() + MaxUniformSize, 0x7F);
    std::memcpy(&m_uniforms[draw.uniformOffset], m_scratch.data(), m_scratch.size());

    m_vertices.resize(m_vertices.size() + rng.below(4)); // merged draws start anywhere
    draw.immediates.vtxStart = append(m_vertices, scene.vertices.data(), scene.vertices.size());
    draw.immediates.currentPnMtx = g_gxState.currentPnMtx;
    for (u32 i = 0; i < MaxIndexAttr; ++i) {
      draw.immediates.arrayStart[i] = append_storage(scene.arrays[i].data(), scene.arrays[i].size());
    }
    if (config.fogRangeEnabled) {
      draw.immediates.fogRangeBase =
          append_storage(scene.fogRange.data(), scene.fogRange.size() * sizeof(float)) / sizeof(u32);
    }
    const auto uberConfig = build_uber_config(config, info);
    draw.immediates.uberConfig = append_storage(uberConfig.data(), sizeof(uberConfig)) / sizeof(u32);

    const auto bindGroups = build_bind_groups(info);
    draw.textures = bindGroups.textureBindGroupHandle != nullptr ? wgpu::BindGroup{bindGroups.textureBindGroupHandle}
                                                                 : g_emptyTextureBindGroup;
    return draw;
  }

  void submit() {
    const auto& resources = gfx::detail::resources();
    write(resources.vertexBuffer, m_vertices, gfx::VertexBufferSize);
    write(resources.storageBuffer, m_storage, gfx::DeviceStorageSize);
    write(resources.uniformBuffer, m_uniforms, gfx::UniformBufferSize);
  }

private:
  static u32 append(std::vector<u8>& to, const void* data, size_t size) {
    const auto offset = static_cast<u32>(to.size());
    to.resize(to.size() + size);
    if (size != 0) {
      std::memcpy(&to[offset], data, size);
    }
    return offset;
  }

  u32 append_storage(const void* data, size_t size) {
    m_storage.resize(AURORA_ALIGN(m_storage.size(), 4));
    return append(m_storage, data, size);
  }

  static void write(const wgpu::Buffer& buffer, std::vector<u8>& data, uint64_t capacity) {
    data.resize(AURORA_ALIGN(data.size(), 4));
    ASSERT_LE(data.size(), capacity);
    if (!data.empty()) {
      webgpu::g_queue.WriteBuffer(buffer, 0, data.data(), data.size());
    }
  }

  std::vector<u8> m_vertices;
  std::vector<u8> m_storage;
  std::vector<u8> m_uniforms;
  ByteBuffer m_scratch;
};

gfx::RenderTargetLayout target_layout(bool normalAttachment, u32 width = TargetSize, u32 height = TargetSize) {
  gfx::RenderTargetLayout layout{.colorAttachmentCount = normalAttachment ? 2u : 1u, .depthStencilFormat = DepthFormat};
  layout.colorAttachments[0] = {gfx::ColorAttachmentSemantic::SceneColor, ColorFormat, width, height};
  if (normalAttachment) {
    layout.colorAttachments[1] = {gfx::ColorAttachmentSemantic::Normal, NormalFormat, width, height};
  }
  gfx::detail::finalize_render_target_layout(layout);
  return layout;
}

UberShaderKey uber_key(const ShaderConfig& config, DstAlphaMode dstAlphaMode, bool normalAttachment) {
  return {
      .dualSource = dstAlphaMode == DstAlphaMode::DualSource,
      .dstAlphaReplace = dstAlphaMode == DstAlphaMode::Replace,
      .writesDepth = config.writes_depth(),
      .logicSource = static_cast<LogicSource>(config.logicSource),
      .normalAttachment = normalAttachment ? 1u : UINT32_MAX,
  };
}

struct FixedState {
  // shows the second output of dual source blending, which only the blend unit sees
  bool sourceAlpha = false;
  GXCompare depthFunc = GX_LEQUAL;
  bool depthUpdate = true;

  auto operator<=>(const FixedState&) const = default;
};

wgpu::RenderPipeline make_pipeline(const ShaderConfig& shaderConfig, DstAlphaMode dstAlphaMode, bool normalAttachment,
                                   const FixedState& state, bool uber) {
  PipelineConfig config{};
  config.shaderConfig = shaderConfig;
  config.depthFunc = state.depthFunc;
  config.cullMode = GX_CULL_NONE;
  config.blendMode = state.sourceAlpha ? GX_BM_BLEND : GX_BM_NONE;
  config.blendFacSrc = GX_BL_SRCALPHA;
  config.blendFacDst = GX_BL_ZERO;
  config.dstAlpha = UINT32_MAX;
  config.depthCompare = true;
  config.depthUpdate = state.depthUpdate;
  config.colorUpdate = true;
  config.alphaUpdate = true;
  const PipelineOptions options{
      .dstAlphaMode = dstAlphaMode, .colorUpdate = true, .alphaUpdate = true, .depthUpdate = state.depthUpdate};
  const auto layout = target_layout(normalAttachment);
  const auto shader = uber ? build_uber_shader(uber_key(shaderConfig, dstAlphaMode, normalAttachment))
                           : build_shader(shaderConfig, layout, dstAlphaMode);
  return build_pipeline(config, layout, options, {}, shader, uber ? "Uber test" : "Exact test");
}

// what dawn complained about while this thread compiled something
thread_local std::string* t_errors = nullptr;

struct CompiledTest {
  wgpu::RenderPipeline pipeline;
  std::string errors;
};

CompiledTest compile_pipeline(const ShaderConfig& config, DstAlphaMode dstAlphaMode, bool normalAttachment,
                              const FixedState& state, bool uber) {
  CompiledTest result;
  t_errors = &result.errors;
  result.pipeline = make_pipeline(config, dstAlphaMode, normalAttachment, state, uber);
  t_errors = nullptr;
  if (!result.pipeline && result.errors.empty()) {
    result.errors = "no pipeline";
  }
  return result;
}

wgpu::Texture create_target(wgpu::TextureFormat format, u32 width, u32 height, u32 samples = 1) {
  const wgpu::TextureDescriptor descriptor{
      .label = "Uber test target",
      .usage = wgpu::TextureUsage::RenderAttachment |
               (samples > 1 ? wgpu::TextureUsage::TextureBinding : wgpu::TextureUsage::CopySrc),
      .size = {width, height, 1},
      .format = format,
      .sampleCount = samples,
  };
  return webgpu::g_device.CreateTexture(&descriptor);
}

struct Targets {
  wgpu::Texture color;
  wgpu::Texture depth;
  wgpu::Texture normal;

  static Targets create(u32 width = TargetSize, u32 height = TargetSize) {
    return {create_target(ColorFormat, width, height), create_target(DepthFormat, width, height),
            create_target(NormalFormat, width, height)};
  }
};

struct PassOptions {
  bool normalAttachment = false;
  bool keepDepth = false;
  const wgpu::PassTimestampWrites* timestamps = nullptr;
};

wgpu::Buffer s_lineIndices;

void issue_draw(const wgpu::RenderPassEncoder& pass, const wgpu::RenderPipeline& pipeline, const Draw& draw) {
  const auto& resources = gfx::detail::resources();
  pass.SetPipeline(pipeline);
  pass.SetImmediates(0, &draw.immediates, sizeof(draw.immediates));
  pass.SetBindGroup(0, resources.staticBindGroup);
  pass.SetBindGroup(1, resources.uniformBindGroup, 1, &draw.uniformOffset);
  pass.SetBindGroup(2, draw.textures);
  if (draw.lineMode == 0) {
    pass.Draw(draw.vertexCount);
  } else {
    pass.SetIndexBuffer(s_lineIndices, wgpu::IndexFormat::Uint16);
    pass.DrawIndexed(6, draw.lineMode == 1   ? draw.vertexCount / 2
                        : draw.lineMode == 2 ? draw.vertexCount - 1
                                             : draw.vertexCount);
  }
}

void encode_draw(const wgpu::CommandEncoder& encoder, const Targets& targets, const wgpu::RenderPipeline& pipeline,
                 const Draw& draw, const PassOptions& options = {}) {
  std::array<wgpu::RenderPassColorAttachment, 2> colors;
  colors[0] = {
      .view = targets.color.CreateView(),
      .loadOp = wgpu::LoadOp::Clear,
      .storeOp = wgpu::StoreOp::Store,
      .clearValue = {0.2, 0.4, 0.6, 0.0},
  };
  if (options.normalAttachment) {
    colors[1] = {
        .view = targets.normal.CreateView(),
        .loadOp = wgpu::LoadOp::Clear,
        .storeOp = wgpu::StoreOp::Store,
    };
  }
  const wgpu::RenderPassDepthStencilAttachment depth{
      .view = targets.depth.CreateView(),
      .depthLoadOp = options.keepDepth ? wgpu::LoadOp::Load : wgpu::LoadOp::Clear,
      .depthStoreOp = wgpu::StoreOp::Store,
      .depthClearValue = UseReversedZ ? 0.f : 1.f,
  };
  const wgpu::RenderPassDescriptor descriptor{
      .label = "Uber test pass",
      .colorAttachmentCount = options.normalAttachment ? 2u : 1u,
      .colorAttachments = colors.data(),
      .depthStencilAttachment = &depth,
      .timestampWrites = options.timestamps,
  };
  const auto pass = encoder.BeginRenderPass(&descriptor);
  issue_draw(pass, pipeline, draw);
  pass.End();
}

void encode_readback(const wgpu::CommandEncoder& encoder, const wgpu::Texture& texture, const wgpu::Buffer& buffer,
                     uint64_t offset) {
  const wgpu::TexelCopyTextureInfo source{.texture = texture};
  const wgpu::TexelCopyBufferInfo destination{
      .layout = {.offset = offset, .bytesPerRow = TargetSize * 4, .rowsPerImage = TargetSize},
      .buffer = buffer,
  };
  const wgpu::Extent3D size{TargetSize, TargetSize, 1};
  encoder.CopyTextureToBuffer(&source, &destination, &size);
}

wgpu::Buffer create_buffer(wgpu::BufferUsage usage, uint64_t size) {
  const wgpu::BufferDescriptor descriptor{.label = "Uber test buffer", .usage = usage, .size = size};
  return webgpu::g_device.CreateBuffer(&descriptor);
}

void submit(const wgpu::CommandEncoder& encoder) {
  const auto commands = encoder.Finish();
  webgpu::g_queue.Submit(1, &commands);
}

// calls `read` with the contents of a buffer once everything submitted so far is done
void with_mapped(const wgpu::Buffer& buffer, const std::function<void(const u8*)>& read) {
  auto status = wgpu::MapAsyncStatus::Error;
  const auto future = buffer.MapAsync(wgpu::MapMode::Read, 0, buffer.GetSize(), wgpu::CallbackMode::WaitAnyOnly,
                                      [&](wgpu::MapAsyncStatus result, wgpu::StringView) { status = result; });
  ASSERT_EQ(webgpu::g_instance.WaitAny(future, 120'000'000'000), wgpu::WaitStatus::Success);
  ASSERT_EQ(status, wgpu::MapAsyncStatus::Success);
  read(static_cast<const u8*>(buffer.GetConstMappedRange()));
  buffer.Unmap();
}

bool s_threadSafe = false;

// what dawn wants cached, as the game keeps in a file. pipelines that only differ in fixed state share their code.
std::mutex s_blobMutex;
std::map<std::string, std::vector<std::byte>, std::less<>> s_blobs;

std::string_view blob_key(std::span<const std::byte> key) {
  return {reinterpret_cast<const char*>(key.data()), key.size()};
}

void parallel_for(size_t count, const std::function<void(size_t)>& body) {
  const size_t cores = std::thread::hardware_concurrency();
  const size_t workers = std::min(count, s_threadSafe && cores > 4 ? cores - 4 : size_t{1});
  std::atomic<size_t> next = 0;
  std::vector<std::thread> threads;
  for (size_t i = 0; i < workers; ++i) {
    threads.emplace_back([&] {
      for (size_t at = next++; at < count; at = next++) {
        body(at);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------------------------------------------------

// what one shader left behind, still in the mapped buffer
struct Images {
  const u8* color;
  const u8* depth;
  const u8* normal;

  static constexpr u32 Bytes = ImageBytes * 3;
  static Images at(const u8* data) { return {data, data + ImageBytes, data + ImageBytes * 2}; }
};

u32 load_u32(const u8* data, u32 pixel) { return unaligned_load<u32>(data + size_t{pixel} * 4); }

struct Comparison {
  u32 maxColor = 0;
  u32 maxNormal = 0;
  u32 colorPixels = 0;
  u32 normalPixels = 0;
  u32 depthPixels = 0;
  u32 worstPixel = 0;
  bool filledBlock = false; // 3x3 pixels that all have another color, more than an edge covers
  std::array<u32, 256> histogram{};

  bool passed() const {
    return maxColor <= MaxColorDifference && maxNormal <= MaxNormalDifference && colorPixels <= MaxDifferingPixels &&
           normalPixels <= MaxDifferingPixels && depthPixels == 0;
  }
  bool only_edges_differ() const {
    return colorPixels <= PixelCount / 50 && !filledBlock && normalPixels == 0 && depthPixels == 0;
  }
};

Comparison compare(const Images& exact, const Images& uber, bool normalAttachment) {
  Comparison result;
  std::vector<bool> differs(PixelCount);
  u32 worst = 0;
  for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
    u32 color = 0;
    for (u32 c = 0; c < 4; ++c) {
      const int difference = int{exact.color[pixel * 4 + c]} - int{uber.color[pixel * 4 + c]};
      color = std::max(color, static_cast<u32>(std::abs(difference)));
    }
    ++result.histogram[color];
    result.maxColor = std::max(result.maxColor, color);
    result.colorPixels += color != 0;
    differs[pixel] = color != 0;
    const u32 x = pixel % TargetSize;
    if (color != 0 && x >= 2 && pixel >= TargetSize * 2) {
      bool filled = true;
      for (u32 i = 0; i < 9; ++i) {
        filled = filled && differs[pixel - i / 3 * TargetSize - i % 3];
      }
      result.filledBlock = result.filledBlock || filled;
    }
    u32 normal = 0;
    if (normalAttachment) {
      const u32 a = load_u32(exact.normal, pixel);
      const u32 b = load_u32(uber.normal, pixel);
      for (u32 shift = 0; shift < 30; shift += 10) {
        const int difference = static_cast<int>(a >> shift & 1023) - static_cast<int>(b >> shift & 1023);
        normal = std::max(normal, static_cast<u32>(std::abs(difference)));
      }
      if (a >> 30 != b >> 30) {
        normal = 1023;
      }
      result.maxNormal = std::max(result.maxNormal, normal);
      result.normalPixels += normal != 0;
    }
    const bool depth = load_u32(exact.depth, pixel) != load_u32(uber.depth, pixel);
    result.depthPixels += depth;
    // a wrong depth outranks any color
    const u32 badness = (depth ? 4096 : 0) + std::max(color * 4, normal);
    if (badness > worst) {
      worst = badness;
      result.worstPixel = pixel;
    }
  }
  return result;
}

std::string pixel_text(const Images& images, u32 pixel, bool normalAttachment) {
  const u8* color = images.color + size_t{pixel} * 4;
  const u32 depth = load_u32(images.depth, pixel);
  auto text = fmt::format("rgba {} {} {} {} depth {:08x} ({})", color[0], color[1], color[2], color[3], depth,
                          std::bit_cast<float>(depth));
  if (normalAttachment) {
    text += fmt::format(" normal {:08x}", load_u32(images.normal, pixel));
  }
  return text;
}

const char* output_folder() { return std::getenv("UBER_TEST_OUT"); }

void write_file(const std::string& name, std::string_view contents) {
  std::ofstream stream{io::fs_path_from_string(output_folder()) / name, std::ios::binary};
  stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  EXPECT_TRUE(stream) << "couldn't write " << name;
}

// color, alpha and depth next to each other
void write_images(const std::string& name, const Images& images) {
  std::string file = fmt::format("P6\n{} {}\n255\n", TargetSize * 3, TargetSize);
  for (u32 y = 0; y < TargetSize; ++y) {
    for (u32 x = 0; x < TargetSize; ++x) {
      file.append(reinterpret_cast<const char*>(images.color) + (size_t{y} * TargetSize + x) * 4, 3);
    }
    for (u32 x = 0; x < TargetSize; ++x) {
      file.append(3, static_cast<char>(images.color[(size_t{y} * TargetSize + x) * 4 + 3]));
    }
    for (u32 x = 0; x < TargetSize; ++x) {
      const float depth = std::bit_cast<float>(load_u32(images.depth, y * TargetSize + x));
      file.append(3, static_cast<char>(static_cast<u8>(std::clamp(depth, 0.f, 1.f) * 255.f)));
    }
  }
  write_file(name, file);
}

struct Summary {
  size_t configs = 0;
  size_t failures = 0;
  size_t varied = 0;
  u32 maxColor = 0;
  u32 maxNormal = 0;
  uint64_t depthPixels = 0;
  std::array<uint64_t, 256> pixels{};
  std::array<size_t, 256> worstPerConfig{};

  void print(std::string_view name) const {
    fmt::println(
        "{}: {} configs, {} failed, worst color difference {}/255, worst normal difference {}/1023, "
        "{} pixels with another depth, {} pictures with some variety in them",
        name, configs, failures, maxColor, maxNormal, depthPixels, varied);
    fmt::println("  {:>10} {:>12} {:>10}", "difference", "pixels", "configs");
    for (const auto [first, last] : std::initializer_list<std::pair<u32, u32>>{
             {0, 0}, {1, 1}, {2, 2}, {3, 4}, {5, 8}, {9, 16}, {17, 32}, {33, 64}, {65, 128}, {129, 255}}) {
      uint64_t pixelCount = 0;
      size_t configCount = 0;
      for (u32 i = first; i <= last; ++i) {
        pixelCount += pixels[i];
        configCount += worstPerConfig[i];
      }
      fmt::println("  {:>10} {:>12} {:>10}",
                   first == last ? fmt::format("{}", first) : fmt::format("{}-{}", first, last), pixelCount,
                   configCount);
    }
    std::fflush(stdout);
  }
};

// uber pipelines are shared by most configs, so they are kept for the whole run
using UberPipelineKey = std::tuple<bool, bool, bool, LogicSource, bool, FixedState>;
class UberPipelines {
public:
  static UberPipelineKey key(const ShaderConfig& config, DstAlphaMode dstAlphaMode, bool normalAttachment,
                             const FixedState& state) {
    const auto shader = uber_key(config, dstAlphaMode, normalAttachment);
    return {shader.dualSource, shader.dstAlphaReplace, shader.writesDepth, shader.logicSource, normalAttachment, state};
  }

  std::map<UberPipelineKey, CompiledTest> compiled;
};

void report_failure(const TestCase& test, std::string_view what) {
  fmt::println("FAILED {} #{} hash {:x}: {}", test.source, test.index, test.hash(), describe(test));
  fmt::println("  {}", what);
}

void dump_config(const TestCase& test) {
  const auto name = fmt::format("{:x}", test.hash());
  write_file(name + ".wgsl",
             build_shader_source(test.config, test.dstAlphaMode, test.normalAttachment ? 1 : UINT32_MAX));
  write_file(name + ".bin", {reinterpret_cast<const char*>(&test.config), sizeof(test.config)});
}

Summary run_cases(std::vector<TestCase> cases, std::string_view name) {
  Summary summary;
  if (const char* only = std::getenv("UBER_TEST_ONLY")) {
    const auto wanted = static_cast<HashType>(std::strtoull(only, nullptr, 16));
    std::erase_if(cases, [&](const auto& test) { return test.hash() != wanted; });
  }

  // one picture drawn by both shaders
  struct Job {
    size_t test;
    FixedState state;
    CompiledTest exact;
    const CompiledTest* uber = nullptr;
  };
  UberPipelines uberPipelines;
  std::vector<std::array<Targets, 2>> targets;
  wgpu::Buffer readback;
  const auto start = Clock::now();
  for (size_t first = 0; first < cases.size(); first += BatchSize) {
    const std::span batch{&cases[first], std::min(BatchSize, cases.size() - first)};
    Uploads uploads;
    std::vector<Draw> draws;
    std::vector<Job> jobs;
    for (size_t i = 0; i < batch.size(); ++i) {
      const auto& test = batch[i];
      Rng rng{test.hash()};
      const auto scene = make_scene(rng, test.config);
      draws.push_back(uploads.add(rng, scene, test.config));
      jobs.push_back({.test = i});
      if (test.dstAlphaMode == DstAlphaMode::DualSource) {
        jobs.push_back({.test = i, .state = {.sourceAlpha = true}});
      }
    }
    uploads.submit();

    std::vector<std::function<void()>> compiles;
    for (auto& job : jobs) {
      const auto& test = batch[job.test];
      compiles.push_back([&job, &test] {
        job.exact = compile_pipeline(test.config, test.dstAlphaMode, test.normalAttachment, job.state, false);
      });
      const auto key = UberPipelines::key(test.config, test.dstAlphaMode, test.normalAttachment, job.state);
      const auto [it, isNew] = uberPipelines.compiled.try_emplace(key);
      job.uber = &it->second;
      if (isNew) {
        compiles.push_back([&job, &test, &compiled = it->second] {
          compiled = compile_pipeline(test.config, test.dstAlphaMode, test.normalAttachment, job.state, true);
        });
      }
    }
    parallel_for(compiles.size(), [&](size_t i) { compiles[i](); });
    for (const auto& [key, compiled] : uberPipelines.compiled) {
      if (!compiled.errors.empty()) {
        ADD_FAILURE() << "the ubershader doesn't compile: " << compiled.errors;
        return summary;
      }
    }

    if (targets.size() < jobs.size()) {
      while (targets.size() < jobs.size()) {
        targets.push_back({Targets::create(), Targets::create()});
      }
      readback = create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
                               targets.size() * 2 * uint64_t{Images::Bytes});
    }
    const auto encoder = webgpu::g_device.CreateCommandEncoder();
    for (size_t i = 0; i < jobs.size(); ++i) {
      const auto& job = jobs[i];
      const auto& test = batch[job.test];
      if (!job.exact.errors.empty()) {
        continue;
      }
      for (size_t uber = 0; uber < 2; ++uber) {
        const auto& target = targets[i][uber];
        encode_draw(encoder, target, uber != 0 ? job.uber->pipeline : job.exact.pipeline, draws[job.test],
                    {.normalAttachment = test.normalAttachment});
        const uint64_t offset = (i * 2 + uber) * Images::Bytes;
        encode_readback(encoder, target.color, readback, offset);
        encode_readback(encoder, target.depth, readback, offset + ImageBytes);
        if (test.normalAttachment) {
          encode_readback(encoder, target.normal, readback, offset + ImageBytes * 2);
        }
      }
    }
    submit(encoder);

    summary.configs += batch.size();
    std::vector<bool> failed(batch.size());
    std::vector<u32> worst(batch.size());
    with_mapped(readback, [&](const u8* data) {
      for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& job = jobs[i];
        const auto& test = batch[job.test];
        const bool dump = output_folder() != nullptr && summary.failures < MaxDumpedFailures;
        if (!job.exact.errors.empty()) {
          if (!failed[job.test]) {
            report_failure(test, "its own shader doesn't compile: " + job.exact.errors);
            failed[job.test] = true;
            ++summary.failures;
            if (dump) {
              dump_config(test);
            }
          }
          continue;
        }
        const auto exact = Images::at(data + i * 2 * Images::Bytes);
        const auto uber = Images::at(data + (i * 2 + 1) * Images::Bytes);
        const auto result = compare(exact, uber, test.normalAttachment);
        summary.maxColor = std::max(summary.maxColor, result.maxColor);
        summary.maxNormal = std::max(summary.maxNormal, result.maxNormal);
        summary.depthPixels += result.depthPixels;
        for (size_t difference = 0; difference < result.histogram.size(); ++difference) {
          summary.pixels[difference] += result.histogram[difference];
        }
        worst[job.test] = std::max(worst[job.test], result.maxColor);
        if (!job.state.sourceAlpha) {
          std::unordered_set<u32> colors;
          for (u32 pixel = 0; pixel < PixelCount && colors.size() <= 16; ++pixel) {
            colors.insert(load_u32(exact.color, pixel));
          }
          summary.varied += colors.size() > 16;
        }
        if (result.passed()) {
          continue;
        }
        const u32 x = result.worstPixel % TargetSize;
        const u32 y = result.worstPixel / TargetSize;
        report_failure(test,
                       fmt::format("{}color differs in {} pixels by up to {}, normal in {} by up to {}, depth in {}",
                                   job.state.sourceAlpha ? "times the blend alpha: " : "", result.colorPixels,
                                   result.maxColor, result.normalPixels, result.maxNormal, result.depthPixels));
        fmt::println("  worst at {},{}\n    exact {}\n    uber  {}", x, y,
                     pixel_text(exact, result.worstPixel, test.normalAttachment),
                     pixel_text(uber, result.worstPixel, test.normalAttachment));
        if (dump) {
          const auto file = fmt::format("{:x}{}", test.hash(), job.state.sourceAlpha ? "_blend" : "");
          write_images(file + "_exact.ppm", exact);
          write_images(file + "_uber.ppm", uber);
          dump_config(test);
        }
        if (!failed[job.test]) {
          failed[job.test] = true;
          ++summary.failures;
        }
      }
    });
    for (size_t i = 0; i < batch.size(); ++i) {
      ++summary.worstPerConfig[worst[i]];
    }
    if (first / BatchSize % 8 == 7) {
      fmt::println("  {} of {} after {:.0f} s", first + batch.size(), cases.size(), ms_since(start) / 1000);
      std::fflush(stdout);
    }
    if (::testing::Test::HasFatalFailure()) {
      break;
    }
  }
  summary.print(name);
  return summary;
}

// ---------------------------------------------------------------------------------------------------------------
// Configs from pipeline caches
// ---------------------------------------------------------------------------------------------------------------

// the shaders create_pipeline builds for a config
std::vector<DstAlphaMode> dst_alpha_modes(const PipelineConfig& config, bool dualSource) {
  if (!config.alphaUpdate || config.dstAlpha == UINT32_MAX || config.dstAlpha == 0) {
    return {DstAlphaMode::None};
  }
  const auto usesSourceAlpha = [](GXBlendFactor factor) {
    return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
  };
  if (!config.colorUpdate || config.blendMode != GX_BM_BLEND ||
      (!usesSourceAlpha(config.blendFacSrc) && !usesSourceAlpha(config.blendFacDst))) {
    return {DstAlphaMode::Replace};
  }
  if (dualSource) {
    return {DstAlphaMode::DualSource};
  }
  return {DstAlphaMode::Replace, DstAlphaMode::None};
}

void read_pipeline_cache(const std::string& path, const std::function<void(u32, const PipelineConfig&)>& use) {
  // immutable, so a cache in wal mode opens without its other files
  auto uri = "file:" + path + "?mode=ro&immutable=1";
  std::ranges::replace(uri, '\\', '/');
  sqlite3* db = nullptr;
  sqlite3_stmt* statement = nullptr;
  if (sqlite3_open_v2(uri.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr) != SQLITE_OK ||
      sqlite3_prepare_v2(db, "SELECT config_version, config FROM pipeline_cache WHERE type = 1 ORDER BY rowid", -1,
                         &statement, nullptr) != SQLITE_OK) {
    ADD_FAILURE() << path << ": " << sqlite3_errmsg(db);
    sqlite3_close(db);
    return;
  }
  u32 rows = 0;
  u32 otherVersion = 0;
  int status;
  while ((status = sqlite3_step(statement)) == SQLITE_ROW) {
    const u32 row = rows++;
    PipelineConfig config;
    if (sqlite3_column_int(statement, 0) != static_cast<int>(GXPipelineConfigVersion) ||
        sqlite3_column_bytes(statement, 1) != static_cast<int>(sizeof(config))) {
      ++otherVersion;
      continue;
    }
    std::memcpy(&config, sqlite3_column_blob(statement, 1), sizeof(config));
    use(row, config);
  }
  EXPECT_EQ(status, SQLITE_DONE) << path << ": " << sqlite3_errmsg(db);
  EXPECT_LT(otherVersion, rows) << path << " has no configs of version " << GXPipelineConfigVersion;
  fmt::println("{}: {} configs, {} of another version", path, rows, otherVersion);
  sqlite3_finalize(statement);
  sqlite3_close(db);
}

// every config of the caches in UBER_TEST_DBS. false if there are none to read.
bool read_pipeline_caches(const std::function<void(const std::string& source, u32, const PipelineConfig&)>& use) {
  const char* paths = std::getenv("UBER_TEST_DBS");
  if (paths == nullptr || *paths == '\0') {
    return false;
  }
  std::string_view rest{paths};
  while (!rest.empty()) {
    const size_t end = std::min(rest.find(';'), rest.size());
    if (end != 0) {
      const std::string path{rest.substr(0, end)};
      const auto source = io::fs_path_to_string(io::fs_path_from_string(path).filename());
      read_pipeline_cache(path, [&](u32 row, const PipelineConfig& config) { use(source, row, config); });
    }
    rest.remove_prefix(std::min(end + 1, rest.size()));
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Configs made by hand
// ---------------------------------------------------------------------------------------------------------------

void add_float_attr(ShaderConfig& config, GXAttr attr, u8 count) {
  auto& mapping = config.attrs[attr];
  mapping.attrType = GX_DIRECT;
  mapping.cnt = count;
  mapping.compType = GX_F32;
  mapping.offset = config.vtxStride;
  mapping.le = false;
  config.vtxStride += count * sizeof(float);
}

TevStage& add_stage(ShaderConfig& config, GXTevColorArg a, GXTevColorArg b, GXTevColorArg c, GXTevColorArg d,
                    u32 texture) {
  auto& stage = config.tevStages[config.tevStageCount++];
  stage.colorPass = {a, b, c, d};
  stage.alphaPass = {GX_CA_ZERO, GX_CA_TEXA, GX_CA_RASA, GX_CA_ZERO};
  stage.texCoordId = static_cast<GXTexCoordID>(texture);
  stage.texMapId = static_cast<GXTexMapID>(texture);
  stage.channelId = GX_COLOR0A0;
  return stage;
}

ShaderConfig benchmark_config(u32 textures) {
  ShaderConfig config{};
  add_float_attr(config, GX_VA_POS, 3);
  add_float_attr(config, GX_VA_NRM, 3);
  add_float_attr(config, GX_VA_TEX0, 2);
  for (u32 i = 0; i < textures; ++i) {
    config.tcgs[i].src = GX_TG_TEX0;
    config.tcgs[i].mtx = static_cast<GXTexMtx>(GX_TEXMTX0 + 3 * i);
  }
  return config;
}

ShaderConfig light_config() {
  auto config = benchmark_config(1);
  add_stage(config, GX_CC_ZERO, GX_CC_TEXC, GX_CC_RASC, GX_CC_ZERO, 0);
  return config;
}

ShaderConfig typical_config() {
  auto config = benchmark_config(2);
  add_stage(config, GX_CC_ZERO, GX_CC_TEXC, GX_CC_RASC, GX_CC_ZERO, 0);
  add_stage(config, GX_CC_CPREV, GX_CC_TEXC, GX_CC_TEXA, GX_CC_ZERO, 1);
  add_stage(config, GX_CC_ZERO, GX_CC_CPREV, GX_CC_KONST, GX_CC_C0, 1).kcSel = GX_TEV_KCSEL_K0;
  return config;
}

ShaderConfig heavy_config() {
  auto config = benchmark_config(8);
  config.numIndStages = 2;
  config.indStages[0] = {GX_TEXCOORD0, GX_TEXMAP0, GX_ITS_1, GX_ITS_1};
  config.indStages[1] = {GX_TEXCOORD1, GX_TEXMAP1, GX_ITS_2, GX_ITS_2};
  for (u32 i = 0; i < 14; ++i) {
    auto& stage = add_stage(config, GX_CC_CPREV, GX_CC_TEXC, i % 2 == 0 ? GX_CC_RASC : GX_CC_KONST, GX_CC_C0, i % 8);
    stage.kcSel = GX_TEV_KCSEL_K1;
    if (i % 3 == 0) {
      stage.indTexStage = static_cast<GXIndTexStageID>(i / 3 % 2);
      stage.indTexMtxId = GX_ITM_0;
      stage.indTexBiasSel = GX_ITB_STU;
    }
  }
  for (auto& channel : config.colorChannels) {
    channel.lightingEnabled = true;
    channel.diffFn = GX_DF_CLAMP;
    channel.attnFn = GX_AF_SPOT;
  }
  config.fogType = GX_FOG_PERSP_EXP2;
  return config;
}

// ---------------------------------------------------------------------------------------------------------------
// Production pipelines
// ---------------------------------------------------------------------------------------------------------------

// create_pipeline's own fixed state and passes, for a config and for the ubershader standing in for it
struct PipelineCase {
  std::string source;
  u32 index = 0;
  PipelineConfig config{};

  HashType hash() const { return xxh3_hash(config); }
};

struct CompiledCase {
  gfx::CompiledPipeline pipeline;
  std::string errors;
};

template <typename Config>
CompiledCase compile_case(const Config& config, const gfx::RenderTargetLayout& layout) {
  CompiledCase result;
  t_errors = &result.errors;
  result.pipeline = create_pipeline(config, layout);
  t_errors = nullptr;
  if (!result.pipeline.main && result.errors.empty()) {
    result.errors = "no pipeline";
  }
  return result;
}

PipelineConfig pipeline_config(const ShaderConfig& shader) {
  PipelineConfig config{};
  config.shaderConfig = shader;
  config.depthFunc = GX_LEQUAL;
  config.blendFacSrc = GX_BL_ONE;
  config.dstAlpha = UINT32_MAX;
  config.depthCompare = config.depthUpdate = config.colorUpdate = config.alphaUpdate = true;
  return config;
}

// color and alpha come from textures, so there is something of everything to blend
ShaderConfig varied_config() {
  auto config = benchmark_config(2);
  add_stage(config, GX_CC_ZERO, GX_CC_TEXC, GX_CC_RASC, GX_CC_ZERO, 0);
  add_stage(config, GX_CC_CPREV, GX_CC_TEXC, GX_CC_TEXA, GX_CC_ZERO, 1).alphaPass = {GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO,
                                                                                     GX_CA_TEXA};
  return config;
}

ShaderConfig alpha_compare_config() {
  auto config = varied_config();
  config.alphaCompare = {.comp0 = GX_GREATER, .ref0 = 96, .op = GX_AOP_AND, .comp1 = GX_ALWAYS, .ref1 = 0};
  return config;
}

ShaderConfig z_texture_config(GXZTexOp op) {
  auto config = varied_config();
  config.zTextureOp = static_cast<u8>(op);
  config.zTextureFormat = 2; // 24 bits
  return config;
}

// the first one from `index` that draws triangles. even ones have no alpha compare that could discard them all.
ShaderConfig random_triangle_config(u32 index) {
  auto config = random_case(index, false).config;
  while (config.lineMode != 0) {
    index += 2;
    config = random_case(index, false).config;
  }
  config.zTextureOp = GX_ZT_DISABLE;
  config.zTextureFormat = 0;
  return config;
}

std::vector<PipelineConfig> blend_states() {
  std::vector<PipelineConfig> states;
  auto state = pipeline_config({});
  states.push_back(state);
  state.blendMode = GX_BM_SUBTRACT;
  states.push_back(state);
  state.blendMode = GX_BM_BLEND;
  for (u32 src = GX_BL_ZERO; src <= GX_BL_INVDSTALPHA; ++src) {
    for (u32 dst = GX_BL_ZERO; dst <= GX_BL_INVDSTALPHA; ++dst) {
      state.blendFacSrc = static_cast<GXBlendFactor>(src);
      state.blendFacDst = static_cast<GXBlendFactor>(dst);
      states.push_back(state);
    }
  }
  state.blendMode = GX_BM_LOGIC;
  for (u32 op = GX_LO_CLEAR; op <= GX_LO_SET; ++op) {
    state.blendOp = static_cast<GXLogicOp>(op);
    states.push_back(state);
  }
  return states;
}

std::vector<PipelineConfig> depth_states() {
  std::vector<PipelineConfig> states;
  auto state = pipeline_config({});
  for (u32 func = GX_NEVER; func <= GX_ALWAYS; ++func) {
    state.depthFunc = static_cast<GXCompare>(func);
    for (u32 flags = 0; flags < 4; ++flags) {
      state.depthCompare = (flags & 1) != 0;
      state.depthUpdate = (flags & 2) != 0;
      states.push_back(state);
    }
  }
  // units, slope scale, clamp
  constexpr std::array<std::array<float, 3>, 11> Offsets{{{0.f, 0.f, 0.f},
                                                         {1.f, 0.f, 0.f},
                                                         {-1.f, 0.f, 0.f},
                                                         {200000.f, 0.f, 0.f},
                                                         {-200000.f, 0.f, 0.f},
                                                         {0.f, 1.f, 0.f},
                                                         {0.f, -1.f, 0.f},
                                                         {200000.f, 2.5f, 0.001f},
                                                         {-200000.f, -2.5f, -0.001f},
                                                         {200000.f, 2.5f, -0.001f},
                                                         {-200000.f, -2.5f, 0.001f}}};
  state = pipeline_config({});
  for (const auto cullMode : {GX_CULL_NONE, GX_CULL_FRONT, GX_CULL_BACK}) {
    state.cullMode = cullMode;
    for (const auto& [units, scale, clamp] : Offsets) {
      state.polygonOffsetBits = std::bit_cast<u32>(units);
      state.polygonOffsetScaleBits = std::bit_cast<u32>(scale);
      state.polygonOffsetClampBits = std::bit_cast<u32>(clamp);
      states.push_back(state);
    }
  }
  return states;
}

// write masks and a fixed destination alpha, which decide on the shader's outputs and the number of passes
std::vector<PipelineConfig> alpha_states() {
  constexpr std::array<std::tuple<GXBlendMode, GXBlendFactor, GXBlendFactor>, 7> Blends{{
      {GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO},
      {GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA},
      {GX_BM_BLEND, GX_BL_ONE, GX_BL_INVSRCALPHA},
      {GX_BM_BLEND, GX_BL_SRCALPHA, GX_BL_DSTALPHA},
      {GX_BM_BLEND, GX_BL_DSTALPHA, GX_BL_INVDSTALPHA},
      {GX_BM_SUBTRACT, GX_BL_ONE, GX_BL_ZERO},
      {GX_BM_LOGIC, GX_BL_ONE, GX_BL_ZERO},
  }};
  std::vector<PipelineConfig> states;
  auto state = pipeline_config({});
  state.blendOp = GX_LO_OR;
  for (const auto& [mode, src, dst] : Blends) {
    state.blendMode = mode;
    state.blendFacSrc = src;
    state.blendFacDst = dst;
    for (const u32 dstAlpha : {UINT32_MAX, 0u, 100u, 255u}) {
      state.dstAlpha = dstAlpha;
      for (u32 flags = 0; flags < 8; ++flags) {
        state.colorUpdate = (flags & 1) != 0;
        state.alphaUpdate = (flags & 2) != 0;
        state.depthUpdate = (flags & 4) != 0;
        states.push_back(state);
      }
    }
  }
  return states;
}

std::vector<PipelineCase> with_shaders(const std::vector<PipelineConfig>& states,
                                       const std::vector<ShaderConfig>& shaders) {
  std::vector<PipelineCase> cases;
  for (const auto& shader : shaders) {
    for (auto config : states) {
      config.shaderConfig = shader;
      // as populate_pipeline_config has it
      config.shaderConfig.forceAlphaOne =
          !config.colorUpdate && config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0;
      config.shaderConfig.logicSource = underlying(logic_source(config.blendMode, config.blendOp));
      cases.push_back({.source = "state", .index = static_cast<u32>(cases.size()), .config = config});
    }
  }
  return cases;
}

std::vector<PipelineCase> blend_cases() {
  return with_shaders(blend_states(), {varied_config(), alpha_compare_config(), random_triangle_config(0),
                                       random_triangle_config(100)});
}

std::vector<PipelineCase> depth_cases() {
  auto fogOnly = z_texture_config(GX_ZT_REPLACE);
  fogOnly.fogType = GX_FOG_PERSP_LIN;
  fogOnly.zTextureForFogOnly = true;
  const auto remapped = [](ShaderConfig config) {
    config.remapsDepth = true;
    return config;
  };
  return with_shaders(depth_states(),
                      {varied_config(), alpha_compare_config(), z_texture_config(GX_ZT_ADD),
                       z_texture_config(GX_ZT_REPLACE), fogOnly, random_triangle_config(200),
                       remapped(varied_config()), remapped(z_texture_config(GX_ZT_ADD)), remapped(fogOnly)});
}

std::vector<PipelineCase> alpha_cases() {
  return with_shaders(alpha_states(), {alpha_compare_config(), random_triangle_config(300)});
}

std::string describe(const PipelineConfig& config) {
  return fmt::format(
      "depth {} compare {} update {}, cull {}, blend {} src {} dst {} op {}, dst alpha {}, color {} "
      "alpha {}, offset {} {} {}",
      static_cast<u32>(config.depthFunc), config.depthCompare, config.depthUpdate, static_cast<u32>(config.cullMode),
      static_cast<u32>(config.blendMode), static_cast<u32>(config.blendFacSrc), static_cast<u32>(config.blendFacDst),
      static_cast<u32>(config.blendOp), static_cast<int>(config.dstAlpha), config.colorUpdate, config.alphaUpdate,
      std::bit_cast<float>(config.polygonOffsetBits), std::bit_cast<float>(config.polygonOffsetScaleBits),
      std::bit_cast<float>(config.polygonOffsetClampBits));
}

// folds the four depths of a pixel into one number, as multisampled depth can't be copied to a buffer
wgpu::RenderPipeline create_depth_reader() {
  wgpu::ShaderSourceWGSL source{};
  source.code = R"(
@group(0) @binding(0) var depths: texture_depth_multisampled_2d;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) u32 {
    var folded = 2166136261u;
    for (var i = 0; i < 4; i++) {
        folded = (folded ^ bitcast<u32>(textureLoad(depths, vec2i(position.xy), i))) * 16777619u;
    }
    return folded >> 3u; // small as a float, for the dumps
}
)";
  const wgpu::ShaderModuleDescriptor moduleDescriptor{.nextInChain = &source};
  const auto shader = webgpu::g_device.CreateShaderModule(&moduleDescriptor);
  const wgpu::ColorTargetState target{.format = wgpu::TextureFormat::R32Uint};
  const wgpu::FragmentState fragment{
      .module = shader,
      .entryPoint = "fs_main",
      .targetCount = 1,
      .targets = &target,
  };
  const wgpu::RenderPipelineDescriptor descriptor{
      .label = "Uber test depth reader",
      .vertex = {.module = shader, .entryPoint = "vs_main"},
      .fragment = &fragment,
  };
  return webgpu::g_device.CreateRenderPipeline(&descriptor);
}

class SceneTargets {
public:
  explicit SceneTargets(const gfx::RenderTargetLayout& layout) : m_layout(layout), m_result(Targets::create()) {
    if (layout.sampleCount == 1) {
      m_drawn = m_result;
      return;
    }
    m_drawn.color = create_target(ColorFormat, TargetSize, TargetSize, layout.sampleCount);
    m_drawn.depth = create_target(DepthFormat, TargetSize, TargetSize, layout.sampleCount);
    m_result.depth = create_target(wgpu::TextureFormat::R32Uint, TargetSize, TargetSize);
    m_depthReader = create_depth_reader();
    const wgpu::BindGroupEntry entry{.binding = 0, .textureView = m_drawn.depth.CreateView()};
    const wgpu::BindGroupDescriptor descriptor{
        .layout = m_depthReader.GetBindGroupLayout(0),
        .entryCount = 1,
        .entries = &entry,
    };
    m_depths = webgpu::g_device.CreateBindGroup(&descriptor);
  }

  wgpu::RenderPassEncoder begin(const wgpu::CommandEncoder& encoder) const {
    std::array<wgpu::RenderPassColorAttachment, 2> colors;
    colors[0] = {
        .view = m_drawn.color.CreateView(),
        .resolveTarget = m_layout.sampleCount > 1 ? m_result.color.CreateView() : wgpu::TextureView{},
        .loadOp = wgpu::LoadOp::Clear,
        .storeOp = wgpu::StoreOp::Store,
        .clearValue = {0.2, 0.4, 0.6, 0.5},
    };
    if (m_layout.colorAttachmentCount > 1) {
      colors[1] = {
          .view = m_drawn.normal.CreateView(),
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      };
    }
    const wgpu::RenderPassDepthStencilAttachment depth{
        .view = m_drawn.depth.CreateView(),
        .depthLoadOp = wgpu::LoadOp::Clear,
        .depthStoreOp = wgpu::StoreOp::Store,
        .depthClearValue = UseReversedZ ? 0.f : 1.f,
    };
    const wgpu::RenderPassDescriptor descriptor{
        .label = "Uber test scene",
        .colorAttachmentCount = m_layout.colorAttachmentCount,
        .colorAttachments = colors.data(),
        .depthStencilAttachment = &depth,
    };
    return encoder.BeginRenderPass(&descriptor);
  }

  void read(const wgpu::CommandEncoder& encoder, const wgpu::Buffer& buffer, uint64_t offset) const {
    if (m_depthReader) {
      const wgpu::RenderPassColorAttachment color{
          .view = m_result.depth.CreateView(),
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      };
      const wgpu::RenderPassDescriptor descriptor{.colorAttachmentCount = 1, .colorAttachments = &color};
      const auto pass = encoder.BeginRenderPass(&descriptor);
      pass.SetPipeline(m_depthReader);
      pass.SetBindGroup(0, m_depths);
      pass.Draw(3);
      pass.End();
    }
    encode_readback(encoder, m_result.color, buffer, offset);
    encode_readback(encoder, m_result.depth, buffer, offset + ImageBytes);
    if (m_layout.colorAttachmentCount > 1) {
      encode_readback(encoder, m_result.normal, buffer, offset + ImageBytes * 2);
    }
  }

private:
  gfx::RenderTargetLayout m_layout;
  Targets m_result;
  Targets m_drawn;
  wgpu::RenderPipeline m_depthReader;
  wgpu::BindGroup m_depths;
};

// compare the shaders on identical geometry in each pass. the ordering test below goes through gx::render.
void render_case(const wgpu::RenderPassEncoder& pass, const gfx::CompiledPipeline& pipeline, const Draw& draw,
                 u32 dstAlpha) {
  if (dstAlpha != UINT32_MAX) {
    const wgpu::Color color{0.f, 0.f, 0.f, dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
  }
  if (pipeline.prepass) {
    issue_draw(pass, pipeline.prepass, draw);
  }
  issue_draw(pass, pipeline.main, draw);
}

void expect_same_pictures(std::vector<PipelineCase> cases, const gfx::RenderTargetLayout& layout) {
  if (const char* only = std::getenv("UBER_TEST_ONLY")) {
    const auto wanted = static_cast<HashType>(std::strtoull(only, nullptr, 16));
    std::erase_if(cases, [&](const auto& test) { return test.hash() != wanted; });
  }
  const bool normals = layout.colorAttachmentCount > 1;
  // an edge pixel interpolates outside of its triangle there, which blows up the last bit of a texcoord
  const bool edgesMayDiffer = layout.sampleCount > 1;
  const auto background = compile_case(pipeline_config(varied_config()), layout);
  ASSERT_TRUE(background.errors.empty()) << background.errors;

  // the scene of a shader: something else to draw on, and what the case itself draws
  struct Scenery {
    Draw background;
    Draw draw;
  };
  const SceneTargets targets{layout};
  const auto readback =
      create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, BatchSize * 2 * uint64_t{Images::Bytes});
  std::map<HashType, CompiledCase> uberPipelines;
  std::map<HashType, CompiledCase> firstLayers; // by shader
  std::set<HashType> states;
  std::set<HashType> pictures;
  size_t failures = 0;
  size_t edgesDiffer = 0;
  size_t alphaPasses = 0;
  const auto start = Clock::now();
  for (size_t first = 0; first < cases.size(); first += BatchSize) {
    const std::span batch{&cases[first], std::min(BatchSize, cases.size() - first)};
    Uploads uploads;
    std::map<HashType, Scenery> scenery;
    std::vector<CompiledCase> exact(batch.size());
    std::vector<const CompiledCase*> uber(batch.size());
    std::vector<std::function<void()>> compiles;
    for (size_t i = 0; i < batch.size(); ++i) {
      const auto& config = batch[i].config;
      const auto shader = xxh3_hash(config.shaderConfig);
      if (const auto [it, isNew] = scenery.try_emplace(shader); isNew) {
        Rng rng{shader};
        const auto behind = make_scene(rng, varied_config());
        it->second.background = uploads.add(rng, behind, varied_config());
        const auto scene = make_scene(rng, config.shaderConfig);
        if (config.shaderConfig.remapsDepth) {
          g_gxState.renderViewport.znear = 0.9f; // backwards, which only the shader can do
          g_gxState.renderViewport.zfar = 0.2f;
        }
        it->second.draw = uploads.add(rng, scene, config.shaderConfig);
      }
      if (const auto [it, isNew] = firstLayers.try_emplace(shader); isNew) {
        auto firstLayer = pipeline_config(config.shaderConfig);
        firstLayer.depthFunc = GX_ALWAYS;
        compiles.push_back(
            [&compiled = it->second, &layout, firstLayer] { compiled = compile_case(firstLayer, layout); });
      }
      compiles.push_back([&compiled = exact[i], &config, &layout] { compiled = compile_case(config, layout); });
      const auto uberConfig = uber_pipeline_config(config);
      const auto [it, isNew] = uberPipelines.try_emplace(xxh3_hash(uberConfig));
      uber[i] = &it->second;
      if (isNew) {
        compiles.push_back(
            [&compiled = it->second, &layout, uberConfig] { compiled = compile_case(uberConfig, layout); });
      }
      states.insert(xxh3_hash(uberConfig, shader));
    }
    uploads.submit();
    parallel_for(compiles.size(), [&](size_t i) { compiles[i](); });
    for (size_t i = 0; i < batch.size(); ++i) {
      const auto& config = batch[i].config;
      ASSERT_TRUE(exact[i].errors.empty()) << describe(config) << "\n" << exact[i].errors;
      ASSERT_TRUE(uber[i]->errors.empty()) << describe(config) << "\n" << uber[i]->errors;
      const auto& firstLayer = firstLayers.at(xxh3_hash(config.shaderConfig));
      ASSERT_TRUE(firstLayer.errors.empty()) << firstLayer.errors;
      EXPECT_EQ(!exact[i].pipeline.prepass, !uber[i]->pipeline.prepass) << describe(config);
      alphaPasses += static_cast<bool>(exact[i].pipeline.prepass);
    }

    const auto encoder = webgpu::g_device.CreateCommandEncoder();
    for (size_t i = 0; i < batch.size(); ++i) {
      const auto shader = xxh3_hash(batch[i].config.shaderConfig);
      const auto& scene = scenery.at(shader);
      // half of the draw is there already, so an equal depth passes too
      auto half = scene.draw;
      half.vertexCount /= 2;
      for (size_t which = 0; which < 2; ++which) {
        const auto pass = targets.begin(encoder);
        issue_draw(pass, background.pipeline.main, scene.background);
        issue_draw(pass, firstLayers.at(shader).pipeline.main, half);
        render_case(pass, which != 0 ? uber[i]->pipeline : exact[i].pipeline, scene.draw, batch[i].config.dstAlpha);
        pass.End();
        targets.read(encoder, readback, (i * 2 + which) * Images::Bytes);
      }
    }
    submit(encoder);

    with_mapped(readback, [&](const u8* data) {
      for (size_t i = 0; i < batch.size(); ++i) {
        const auto& test = batch[i];
        const auto exactImages = Images::at(data + i * 2 * Images::Bytes);
        const auto uberImages = Images::at(data + (i * 2 + 1) * Images::Bytes);
        // color and depth
        pictures.insert(xxh3_hash_s(exactImages.color, ImageBytes * 2, xxh3_hash(test.config.shaderConfig)));
        const auto result = compare(exactImages, uberImages, normals);
        if (result.passed()) {
          continue;
        }
        if (edgesMayDiffer && result.only_edges_differ()) {
          ++edgesDiffer;
          continue;
        }
        if (++failures > MaxDumpedFailures) {
          continue;
        }
        const TestCase shader{.source = test.source, .index = test.index, .config = test.config.shaderConfig};
        fmt::println("FAILED {} #{} hash {:x}: {}\n  {}", test.source, test.index, test.hash(), describe(test.config),
                     describe(shader));
        fmt::println("  color differs in {} pixels by up to {}, normal in {} by up to {}, depth in {}",
                     result.colorPixels, result.maxColor, result.normalPixels, result.maxNormal, result.depthPixels);
        fmt::println("  worst at {},{}\n    exact {}\n    uber  {}", result.worstPixel % TargetSize,
                     result.worstPixel / TargetSize, pixel_text(exactImages, result.worstPixel, normals),
                     pixel_text(uberImages, result.worstPixel, normals));
        if (output_folder() != nullptr) {
          write_images(fmt::format("{:x}_exact.ppm", test.hash()), exactImages);
          write_images(fmt::format("{:x}_uber.ppm", test.hash()), uberImages);
        }
      }
    });
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
  fmt::println(
      "{} configs, {} differ, {} only at edges, {} with an alpha pass, {} ubershader pipelines, {} states made {} pictures, "
      "{:.1f} s",
      cases.size(), failures, edgesDiffer, alphaPasses, uberPipelines.size(), states.size(), pictures.size(),
      ms_since(start) / 1000);
  std::fflush(stdout);
  EXPECT_EQ(failures, 0u);
  // a state that doesn't show in the picture isn't tested
  EXPECT_GE(pictures.size() * 3, states.size());
}

gfx::RenderTargetLayout multisampled_layout() {
  auto layout = target_layout(false);
  layout.sampleCount = 4;
  gfx::detail::finalize_render_target_layout(layout);
  return layout;
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

class UberShaderTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    // the same toggles the game runs with, except that validation stays on
    constexpr std::array instanceToggles{"allow_unsafe_apis"};
    const wgpu::DawnTogglesDescriptor instanceTogglesDescriptor{wgpu::DawnTogglesDescriptor::Init{
        .enabledToggleCount = instanceToggles.size(),
        .enabledToggles = instanceToggles.data(),
    }};
    constexpr std::array instanceFeatures{wgpu::InstanceFeatureName::TimedWaitAny};
    const wgpu::InstanceDescriptor instanceDescriptor{
        .nextInChain = &instanceTogglesDescriptor,
        .requiredFeatureCount = instanceFeatures.size(),
        .requiredFeatures = instanceFeatures.data(),
    };
    webgpu::g_instance = wgpu::CreateInstance(&instanceDescriptor);
    if (!webgpu::g_instance) {
      return;
    }
    wgpu::RequestAdapterOptions options{
        .featureLevel = wgpu::FeatureLevel::Core,
        .powerPreference = wgpu::PowerPreference::HighPerformance,
    };
    if (const char* backend = std::getenv("UBER_TEST_BACKEND")) {
      const std::string_view name{backend};
      options.backendType = name == "vulkan"  ? wgpu::BackendType::Vulkan
                            : name == "d3d12" ? wgpu::BackendType::D3D12
                            : name == "metal" ? wgpu::BackendType::Metal
                                              : wgpu::BackendType::Undefined;
    }
    wgpu::Adapter adapter;
    const auto adapterFuture = webgpu::g_instance.RequestAdapter(
        &options, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestAdapterStatus status, wgpu::Adapter result, wgpu::StringView) {
          if (status == wgpu::RequestAdapterStatus::Success) {
            adapter = std::move(result);
          }
        });
    webgpu::g_instance.WaitAny(adapterFuture, 5'000'000'000);
    wgpu::AdapterInfo info;
    if (!adapter || adapter.GetInfo(&info) != wgpu::Status::Success || info.backendType == wgpu::BackendType::Null) {
      return;
    }
    fmt::println("backend {}, {}", static_cast<u32>(info.backendType), std::string_view{info.device});

    std::vector<wgpu::FeatureName> features;
    const auto want = [&](wgpu::FeatureName feature) {
      const bool supported = adapter.HasFeature(feature);
      if (supported) {
        features.push_back(feature);
      }
      return supported;
    };
    want(wgpu::FeatureName::CoreFeaturesAndLimits);
    s_threadSafe = want(wgpu::FeatureName::ImplicitDeviceSynchronization);
    s_timestamps = want(wgpu::FeatureName::TimestampQuery);
    webgpu::g_dualSourceBlendingSupported = want(wgpu::FeatureName::DualSourceBlending);
    constexpr std::array enabledToggles{
#if _WIN32
        "use_dxc",
#endif
        "disable_robustness",
        "disable_symbol_renaming",
        "enable_immediate_error_handling",
    };
    constexpr std::array disabledToggles{"timestamp_quantization", "use_spirv_reconvergence_mode"};
    wgpu::DawnCacheDeviceDescriptor cacheDescriptor({.nextInChain = nullptr});
    cacheDescriptor.SetDawnLoadCacheDataCallback(
        [](std::span<const std::byte> key, std::span<std::byte> value) noexcept -> size_t {
          std::lock_guard lock{s_blobMutex};
          const auto it = s_blobs.find(blob_key(key));
          if (it == s_blobs.end()) {
            return 0;
          }
          if (value.size() == it->second.size()) {
            std::ranges::copy(it->second, value.begin());
          }
          return it->second.size();
        });
    cacheDescriptor.SetDawnStoreCacheDataCallback(
        [](std::span<const std::byte> key, std::span<const std::byte> value) noexcept {
          std::lock_guard lock{s_blobMutex};
          s_blobs.insert_or_assign(std::string{blob_key(key)}, std::vector<std::byte>{value.begin(), value.end()});
        });
    const wgpu::DawnTogglesDescriptor togglesDescriptor{wgpu::DawnTogglesDescriptor::Init{
        .nextInChain = &cacheDescriptor,
        .enabledToggleCount = enabledToggles.size(),
        .enabledToggles = enabledToggles.data(),
        .disabledToggleCount = disabledToggles.size(),
        .disabledToggles = disabledToggles.data(),
    }};
    const wgpu::Limits limits{.maxImmediateSize = sizeof(DrawImmediateData)};
    wgpu::DeviceDescriptor deviceDescriptor{};
    deviceDescriptor.nextInChain = &togglesDescriptor;
    deviceDescriptor.requiredFeatureCount = features.size();
    deviceDescriptor.requiredFeatures = features.data();
    deviceDescriptor.requiredLimits = &limits;
    deviceDescriptor.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView message) {
          if (t_errors != nullptr) {
            t_errors->append(std::string_view{message}.substr(0, 4000));
          } else {
            ADD_FAILURE() << "WebGPU error " << static_cast<int>(type) << ": " << std::string_view{message};
          }
        });
    const auto deviceFuture =
        adapter.RequestDevice(&deviceDescriptor, wgpu::CallbackMode::WaitAnyOnly,
                              [](wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
                                if (status == wgpu::RequestDeviceStatus::Success) {
                                  webgpu::g_device = std::move(device);
                                } else {
                                  fmt::println("no device: {}", std::string_view{message});
                                }
                              });
    webgpu::g_instance.WaitAny(deviceFuture, 5'000'000'000);
    if (!webgpu::g_device) {
      return;
    }
    webgpu::g_queue = webgpu::g_device.GetQueue();
    webgpu::g_hasCoreFeatures = true;
    webgpu::g_graphicsConfig.surfaceConfiguration.format = ColorFormat;
    webgpu::g_graphicsConfig.depthFormat = DepthFormat;
    webgpu::g_graphicsConfig.msaaSamples = 1;
    webgpu::g_graphicsConfig.textureAnisotropy = 16;

    // the pipeline cache prepares ubershaders for the scene's targets
    webgpu::g_frameBuffer.format = ColorFormat;
    webgpu::g_frameBuffer.size = {TargetSize, TargetSize, 1};

    // a cache of its own, so nothing left over gets compiled next to the tests
    s_cacheFolder =
        std::filesystem::temp_directory_path() / fmt::format("aurora-uber-{}", Clock::now().time_since_epoch().count());
    std::filesystem::create_directory(s_cacheFolder);
    s_cachePath = io::fs_path_to_string(s_cacheFolder);
    g_config.cachePath = s_cachePath.c_str();
    g_config.userPath = s_cachePath.c_str();
    // build_uniform also tries to stage its block, and warns that no frame is being recorded
    g_config.logLevel = LOG_ERROR;
    s_backendType = info.backendType;
    webgpu::g_backendType = wgpu::BackendType::WebGPU; // see restart_pipeline_cache
    gfx::initialize();
    webgpu::g_backendType = s_backendType;
    create_textures();
    constexpr std::array<u16, 6> LineIndices{0, 1, 3, 3, 2, 0};
    s_lineIndices = create_buffer(wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, sizeof(LineIndices));
    webgpu::g_queue.WriteBuffer(s_lineIndices, 0, LineIndices.data(), sizeof(LineIndices));
    s_ready = true;
  }

  static void TearDownTestSuite() {
    if (s_ready) {
      clear_uber_shader_cache();
      g_gxState.textures = {};
      s_textures.clear();
      s_lineIndices = {};
      gfx::shutdown();
      std::error_code error;
      std::filesystem::remove_all(s_cacheFolder, error);
    }
    g_config.cachePath = nullptr;
    g_config.userPath = nullptr;
    webgpu::g_dualSourceBlendingSupported = false;
    webgpu::g_frameBuffer = {};
    webgpu::g_queue = {};
    webgpu::g_device = {};
    webgpu::g_instance = {};
    s_ready = false;
  }

  void SetUp() override {
    if (!s_ready) {
      GTEST_SKIP() << "No WebGPU device available";
    }
  }

  void TearDown() override { g_gxState.coplanar = {}; }

  // the cache only starts its workers on native backends. apart from its own test they stay off, as they would
  // compile every common ubershader state next to the tests and the timings.
  static void restart_pipeline_cache(bool workers) {
    gfx::shutdown_pipeline_cache();
    webgpu::g_backendType = workers ? s_backendType : wgpu::BackendType::WebGPU;
    gfx::initialize_pipeline_cache();
    webgpu::g_backendType = s_backendType;
  }

  static inline bool s_ready = false;
  static inline bool s_timestamps = false;
  static inline wgpu::BackendType s_backendType = wgpu::BackendType::Undefined;
  static inline std::filesystem::path s_cacheFolder;
  static inline std::string s_cachePath;
};

TEST_F(UberShaderTest, MatchesExactShadersOfRandomConfigs) {
  const auto cases = random_cases(webgpu::g_dualSourceBlendingSupported);
  const auto summary = run_cases(cases, "random");
  EXPECT_EQ(summary.failures, 0u);
  if (summary.configs == cases.size()) {
    // black pictures are easy to match
    EXPECT_GE(summary.varied * 3, summary.configs);
  }
}

TEST_F(UberShaderTest, EmbossWithoutBinormalsKeepsTheSource) {
  auto config = benchmark_config(3);
  add_stage(config, GX_CC_ZERO, GX_CC_TEXC, GX_CC_RASC, GX_CC_ZERO, 2);
  config.tcgs[1].type = GX_TG_BUMP0;
  config.tcgs[2].type = GX_TG_BUMP1;
  config.tcgs[2].embossSrc = 1;
  const auto info = build_shader_info(config);
  EXPECT_EQ(info.sampledTexCoords.to_ulong(), 7u);
  EXPECT_FALSE(info.lightingEnabled);
  EXPECT_EQ(run_cases({TestCase{.source = "emboss", .config = config}}, "emboss").failures, 0u);
}

TEST_F(UberShaderTest, ForcedAlphaSurvivesLogicInversion) {
  auto config = varied_config();
  config.forceAlphaOne = true;
  config.logicSource = underlying(LogicSource::Inverse);
  EXPECT_EQ(run_cases({TestCase{.source = "inverse", .config = config}}, "inverse").failures, 0u);
}

TEST_F(UberShaderTest, MatchesExactShadersOfPipelineCaches) {
  std::vector<TestCase> cases;
  std::set<HashType> known;
  if (!read_pipeline_caches([&](const std::string& source, u32 row, const PipelineConfig& config) {
        for (const auto mode : dst_alpha_modes(config, webgpu::g_dualSourceBlendingSupported)) {
          TestCase test{.source = source, .index = row, .config = config.shaderConfig, .dstAlphaMode = mode};
          // many rows only differ in blending or depth, which the shader never sees
          if (known.insert(test.hash()).second) {
            cases.push_back(std::move(test));
          }
        }
      })) {
    GTEST_SKIP() << "UBER_TEST_DBS isn't set";
  }
  ASSERT_FALSE(cases.empty());
  EXPECT_EQ(run_cases(std::move(cases), "pipeline caches").failures, 0u);
}

// the ubershader finds everything in a draw's uniform block through this layout
TEST_F(UberShaderTest, UniformLayoutMatchesWhatIsWritten) {
  ByteBuffer block;
  ByteBuffer otherBlock;
  struct Change {
    std::string_view name;
    void (*apply)(ShaderInfo&);
    bool compared = true;
    u32 count = 0; // blocks shared, or for compared fields the different blocks that only they keep apart
  };
  // lights and post matrices are missing, as they always change the size too
  std::array changes{
      Change{"ignored fields",
             [](ShaderInfo& info) {
               info.sampledTexCoords.flip();
               info.writesTevReg.flip();
               info.indexAttr.flip();
               info.usedIndStages.flip();
               info.sampledIndTextures.flip();
               if (info.usesPTTexMtx.any()) {
                 info.usesPTTexMtx.set();
               }
               if (info.usedIndTexMtxs.any()) {
                 info.usedIndTexMtxs.set();
               }
             },
             false},
      Change{"lineMode", [](ShaderInfo& info) { info.lineMode = info.lineMode == 3 ? 1 : 3; }},
      Change{"loadsTevReg", [](ShaderInfo& info) { info.loadsTevReg.flip(0); }},
      Change{"sampledColorChannels", [](ShaderInfo& info) { info.sampledColorChannels.flip(0); }},
      Change{"sampledKColors", [](ShaderInfo& info) { info.sampledKColors.flip(0); }},
      Change{"usesFog", [](ShaderInfo& info) { info.usesFog = !info.usesFog; }},
      Change{"usesZTexture", [](ShaderInfo& info) { info.usesZTexture = !info.usesZTexture; }},
      Change{"remapsDepth", [](ShaderInfo& info) { info.remapsDepth = !info.remapsDepth; }},
      Change{"usedIndTexMtxs", [](ShaderInfo& info) { info.usedIndTexMtxs = info.usedIndTexMtxs.any() ? 0 : 1; }},
      Change{"sampledTextures", [](ShaderInfo& info) { info.sampledTextures.flip(0); }},
  };
  for (u32 index = 0; index < RandomConfigs; ++index) {
    const auto test = random_case(index, false);
    auto config = test.config;
    config.remapsDepth = index % 2 != 0;
    SCOPED_TRACE(fmt::format("random #{}: {}", index, describe(test)));
    Rng rng{test.hash()};
    make_scene(rng, config);
    auto& state = g_gxState;
    state.renderViewport.znear = 0.8f;
    state.renderViewport.zfar = 0.1f;
    state.colorChannelConfig = config.colorChannels;
    const auto info = build_shader_info(config);
    const auto layout = build_uniform_layout(config, info);
    BlendedFields fields;
    build_uniform(info, config, block, fields);
    ASSERT_EQ(block.size(), layout.size * sizeof(Vec4<float>));

    // whatever same_uniform_block lets share a block has to write the same one
    for (auto& change : changes) {
      auto other = info;
      change.apply(other);
      other.uniformSize = gfx::align_uniform(build_uniform_layout(config, other).size * sizeof(Vec4<float>));
      build_uniform(other, config, otherBlock, fields);
      const bool identical =
          otherBlock.size() == block.size() && std::memcmp(otherBlock.data(), block.data(), block.size()) == 0;
      const bool shared = same_uniform_block(info, other);
      EXPECT_TRUE(identical || !shared) << change.name;
      EXPECT_TRUE(shared || change.compared) << change.name;
      if (change.compared ? !identical && other.uniformSize == info.uniformSize : shared) {
        ++change.count;
      }
    }

    const auto expect_at = [&](std::string_view name, u32 offset, bool present, const auto& value) {
      ASSERT_EQ(offset != 0, present) << name;
      if (present) {
        ASSERT_LE(offset * sizeof(Vec4<float>) + sizeof(value), block.size()) << name;
        EXPECT_EQ(std::memcmp(block.data() + offset * sizeof(Vec4<float>), &value, sizeof(value)), 0) << name;
      }
    };
    const bool points = config.lineMode == 3;
    ASSERT_EQ(layout.line != 0, config.lineMode != 0);
    if (layout.line != 0) {
      float width;
      std::memcpy(&width, block.data() + layout.line * sizeof(Vec4<float>), sizeof(width));
      EXPECT_FLOAT_EQ(width, static_cast<float>(points ? state.pointSize : state.lineWidth) / 6.f);
    }
    expect_at("projection", layout.proj, true, state.proj.m0);
    for (u32 i = 0; i < MaxPnMtx; ++i) {
      expect_at("position matrix", layout.posTexMtxs + i * 3, true, state.pnMtx[i].pos);
      expect_at("normal matrix", layout.nrmMtxs + i * 3, true, state.pnMtx[i].nrm);
    }
    expect_at("texture matrices", layout.posTexMtxs + MaxPnMtx * 3, true, state.texMtxs);
    for (u32 i = 0; i < MaxTevRegs; ++i) {
      expect_at("tev register", layout.tevRegs[i], info.loadsTevReg.test(i), state.colorRegs[i]);
    }
    expect_at("depth plane", layout.depthPlane, info.remapsDepth, depth_plane(state));
    for (u32 i = 0; i < GX::MaxLights; ++i) {
      expect_at("light", info.lightingEnabled ? layout.lights + i * 5 : 0, info.lightingEnabled, state.lights[i].pos);
    }
    std::array<u32, MaxColorChannels> masks;
    for (u32 i = 0; i < MaxColorChannels; ++i) {
      const auto& channel = config.colorChannels[i];
      const bool sampled = info.sampledColorChannels.test(i % 2);
      masks[i] = static_cast<u32>(state.colorChannelState[i].lightMask.to_ulong());
      expect_at("ambient color", layout.ambColors[i],
                sampled && channel.lightingEnabled && channel.ambSrc == GX_SRC_REG,
                state.colorChannelState[i].ambColor);
      expect_at("material color", layout.matColors[i], sampled && channel.matSrc == GX_SRC_REG,
                state.colorChannelState[i].matColor);
    }
    expect_at("light masks", layout.lightState, info.lightingEnabled, masks);
    for (u32 i = 0; i < MaxKColors; ++i) {
      expect_at("konst color", layout.kcolors[i], info.sampledKColors.test(i), state.kcolors[i]);
    }
    expect_at("post matrices", layout.ptTexMtxs, info.usesPTTexMtx.any(), state.ptTexMtxs);
    expect_at("fog", layout.fog, info.usesFog, state.fog.color);
    expect_at("z texture", layout.zTexture, info.usesZTexture, state.zTextureBias);
    expect_at("texcoord scale", layout.texCoordScales, true, static_cast<float>(state.texCoordScales[0].scaleS) + 1.f);
    expect_at("indirect matrices", layout.indTexMtxs, info.usedIndTexMtxs.any(),
              static_cast<s32>(std::lround(state.indTexMtxs[0].mtx.m0.x * 1024.f)));
    for (u32 i = 0; i < MaxTextures; ++i) {
      const auto& object = state.textures[i].texObj;
      expect_at("texture size", layout.textures[i], info.sampledTextures.test(i),
                std::array{static_cast<float>(object.width()), static_cast<float>(object.height()), object.lod_bias()});
    }
  }
  for (const auto& change : changes) {
    EXPECT_GT(change.count, 0u) << change.name;
  }
}

TEST_F(UberShaderTest, StandsInUntilTheOwnPipelineIsReady) {
  if (!s_threadSafe) {
    GTEST_SKIP() << "The device can't be used from several threads";
  }
  constexpr gfx::PipelineRef Unknown = 0x1234;
  restart_pipeline_cache(true);
  const auto layout = target_layout(false);
  PipelineConfig config{};
  config.shaderConfig = random_case(0, false).config;
  config.depthFunc = GX_LEQUAL;
  config.dstAlpha = UINT32_MAX;
  config.depthCompare = config.depthUpdate = config.colorUpdate = config.alphaUpdate = true;
  auto other = config;
  other.shaderConfig = random_case(1, false).config;
  config.shaderConfig.zTextureOp = other.shaderConfig.zTextureOp = GX_ZT_DISABLE;

  gfx::CompiledPipeline compiled;
  const auto uber = gfx::find_uber_pipeline(config, layout);
  EXPECT_EQ(gfx::find_uber_pipeline(other, layout), uber);
  // nothing will ever compile the unknown one, so this has to settle for the ubershader
  EXPECT_EQ(gfx::get_pipeline(Unknown, uber, compiled), uber);
  EXPECT_TRUE(compiled.main);
  EXPECT_TRUE(gfx::is_pipeline_ready(uber));
  EXPECT_FALSE(gfx::is_pipeline_ready(Unknown));

  const auto exact = gfx::find_pipeline(config, layout);
  EXPECT_NE(exact, uber);
  compiled = {};
  const auto early = gfx::get_pipeline(exact, uber, compiled);
  EXPECT_TRUE(early == exact || early == uber);
  EXPECT_TRUE(compiled.main);
  EXPECT_TRUE(gfx::get_pipeline(exact, compiled));
  EXPECT_TRUE(gfx::is_pipeline_ready(exact));
  EXPECT_EQ(gfx::get_pipeline(exact, uber, compiled), exact);

  EXPECT_EQ(gfx::get_pipeline(Unknown, 0, compiled), 0u);
  restart_pipeline_cache(false);
}

// the picture can be stretched, and one point or line per game pixel still has to leave no gaps
TEST_F(UberShaderTest, PointsAndLinesFillAStretchedViewport) {
  constexpr u32 Width = 32;
  constexpr u32 Height = 16;
  const auto readback = create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, ImageBytes);
  const auto targets = Targets::create();
  for (const u8 lineMode : {u8{1}, u8{3}}) {
    ShaderConfig config{};
    config.lineMode = lineMode;
    config.forceAlphaOne = true; // marks the pixels that were drawn
    add_float_attr(config, GX_VA_POS, 3);
    add_stage(config, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ONE, 0);

    Rng rng{1};
    auto scene = make_scene(rng, config);
    std::vector<Point> positions;
    for (u32 y = 0; y < Height; ++y) {
      const float rowY = (static_cast<float>(y) + 0.5f) * 2.f / Height - 1.f;
      if (lineMode == 1) {
        positions.push_back({-1.f, rowY, -2.f});
        positions.push_back({1.f, rowY, -2.f});
        continue;
      }
      for (u32 x = 0; x < Width; ++x) {
        positions.push_back({(static_cast<float>(x) + 0.5f) * 2.f / Width - 1.f, rowY, -2.f});
      }
    }
    scene.vertexCount = static_cast<u32>(positions.size());
    scene.vertices.resize(size_t{scene.vertexCount} * config.vtxStride);
    for (u32 i = 0; i < scene.vertexCount * 3; ++i) {
      put_component(&scene.vertices[i * sizeof(float)], GX_F32, 0, positions[i / 3][i % 3], false);
    }
    auto& state = g_gxState;
    state.pnMtx[state.currentPnMtx].pos = {{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
    state.projType = GX_ORTHOGRAPHIC;
    state.proj.m0 = {1.f, 0.f, 0.f, 0.f};
    state.proj.m1 = {0.f, 1.f, 0.f, 0.f};
    state.proj.m2 = {0.f, 0.f, -0.2f, -1.2f};
    state.proj.m3 = {0.f, 0.f, 0.f, 1.f};
    state.logicalViewport = {0.f, 0.f, Width, Height, 0.f, 1.f};
    state.lineWidth = state.pointSize = 6; // one pixel

    Uploads uploads;
    const auto draw = uploads.add(rng, scene, config);
    uploads.submit();
    for (const bool uber : {false, true}) {
      const auto compiled = compile_pipeline(config, DstAlphaMode::None, false, {}, uber);
      ASSERT_TRUE(compiled.errors.empty()) << compiled.errors;
      const auto encoder = webgpu::g_device.CreateCommandEncoder();
      encode_draw(encoder, targets, compiled.pipeline, draw);
      encode_readback(encoder, targets.color, readback, 0);
      submit(encoder);
      u32 missing = 0;
      with_mapped(readback, [&](const u8* data) {
        for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
          missing += data[pixel * 4 + 3] == 0;
        }
      });
      EXPECT_EQ(missing, 0u) << "line mode " << u32{lineMode} << (uber ? ", uber" : ", exact");
    }
  }
}

// games draw geometry again with an equal depth test, and the two passes can come from different shaders
TEST_F(UberShaderTest, SecondPassWithEqualDepthDrawsEveryPixel) {
  constexpr u32 Pairs = 64;
  constexpr FixedState First{};
  constexpr FixedState Second{.depthFunc = GX_EQUAL, .depthUpdate = false};
  struct Pass {
    u32 config;
    bool uber;
  };
  struct Order {
    const char* name;
    Pass first;
    Pass second;
  };
  constexpr std::array Orders{
      Order{"exact, other exact", {0, false}, {1, false}}, Order{"exact, uber", {0, false}, {0, true}},
      Order{"exact, other uber", {0, false}, {1, true}},   Order{"uber, exact", {0, true}, {0, false}},
      Order{"uber, other exact", {0, true}, {1, false}},   Order{"uber, other uber", {0, true}, {1, true}},
  };

  struct Pair {
    std::array<TestCase, 2> tests;
    std::array<Draw, 2> draws;
    // [config][uber][second pass]
    std::array<std::array<std::array<CompiledTest, 2>, 2>, 2> pipelines;
  };
  std::vector<Pair> pairs(Pairs);
  Uploads uploads;
  for (u32 i = 0; i < Pairs; ++i) {
    auto& pair = pairs[i];
    Rng rng{9000 + uint64_t{i}};
    ShaderConfig config{};
    config.lineMode = static_cast<u8>(i % 8 < 5 ? 0 : i % 8 - 4);
    random_attrs(rng, config);
    for (u32 which = 0; which < 2; ++which) {
      random_shading(rng, config, 0);
      config.zTextureOp = GX_ZT_DISABLE;
      config.zTextureFormat = 0;
      config.forceAlphaOne = true; // marks the pixels that were drawn
      pair.tests[which] = {.source = "pair", .index = i, .config = config};
    }
    const auto scene = make_scene(rng, pair.tests[0].config);
    for (u32 which = 0; which < 2; ++which) {
      pair.draws[which] = uploads.add(rng, scene, pair.tests[which].config);
    }
  }
  uploads.submit();
  parallel_for(Pairs * 8, [&](size_t i) {
    auto& pair = pairs[i / 8];
    const size_t config = i & 1;
    const size_t uber = i >> 1 & 1;
    const size_t second = i >> 2 & 1;
    pair.pipelines[config][uber][second] =
        compile_pipeline(pair.tests[config].config, DstAlphaMode::None, false, second != 0 ? Second : First, uber != 0);
  });
  for (const auto& pair : pairs) {
    for (size_t i = 0; i < 8; ++i) {
      const auto& compiled = pair.pipelines[i & 1][i >> 1 & 1][i >> 2 & 1];
      ASSERT_TRUE(compiled.errors.empty()) << describe(pair.tests[i & 1]) << "\n" << compiled.errors;
    }
  }

  const auto depthPass = Targets::create();
  auto equalPass = Targets::create();
  equalPass.depth = depthPass.depth;
  const auto readback =
      create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, uint64_t{ImageBytes} * 2 * Orders.size());
  std::array<uint64_t, Orders.size()> drawn{};
  std::array<uint64_t, Orders.size()> lost{};
  for (const auto& pair : pairs) {
    const auto encoder = webgpu::g_device.CreateCommandEncoder();
    for (size_t i = 0; i < Orders.size(); ++i) {
      const auto& [name, first, second] = Orders[i];
      encode_draw(encoder, depthPass, pair.pipelines[first.config][first.uber][0].pipeline, pair.draws[first.config]);
      encode_draw(encoder, equalPass, pair.pipelines[second.config][second.uber][1].pipeline, pair.draws[second.config],
                  {.keepDepth = true});
      encode_readback(encoder, depthPass.color, readback, i * 2 * ImageBytes);
      encode_readback(encoder, equalPass.color, readback, (i * 2 + 1) * ImageBytes);
    }
    submit(encoder);
    with_mapped(readback, [&](const u8* data) {
      for (size_t i = 0; i < Orders.size(); ++i) {
        const u8* first = data + i * 2 * ImageBytes;
        const u8* second = first + ImageBytes;
        u32 missing = 0;
        for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
          const bool wasDrawn = first[pixel * 4 + 3] != 0;
          drawn[i] += wasDrawn;
          missing += wasDrawn && second[pixel * 4 + 3] == 0;
        }
        lost[i] += missing;
        if (missing != 0) {
          report_failure(pair.tests[1], fmt::format("{}: {} pixels lost", Orders[i].name, missing));
        }
      }
    });
    ASSERT_FALSE(HasFatalFailure());
  }
  for (size_t i = 0; i < Orders.size(); ++i) {
    fmt::println("{:<20} {} pixels drawn, {} lost in the second pass", Orders[i].name, drawn[i], lost[i]);
    EXPECT_GT(drawn[i], uint64_t{PixelCount} * Pairs / 4);
    EXPECT_EQ(lost[i], 0u) << Orders[i].name;
  }
}

// one color, from the first tev register
ShaderConfig solid_config() {
  ShaderConfig config{};
  add_float_attr(config, GX_VA_POS, 3);
  add_stage(config, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_C0, 0).alphaPass = {GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO,
                                                                                  GX_CA_A0};
  return config;
}

// a triangle over the whole target. its clip space z is plane[0] * x + plane[1] * y + plane[2], from -1 to 0.
constexpr std::array<std::array<float, 2>, 3> FlatCorners{{{-1.f, -1.f}, {3.f, -1.f}, {-1.f, 3.f}}};
float flat_z(const Point& plane, float x, float y) { return plane[0] * x + plane[1] * y + plane[2]; }

struct Layer {
  PipelineConfig config;
  Draw draw;
};

Layer flat_layer(Uploads& uploads, const PipelineConfig& config, const Point& plane, const Vec4<float>& color,
                 const std::function<void(GXState&)>& change = {}) {
  Rng rng{1};
  auto scene = make_scene(rng, config.shaderConfig);
  scene.vertexCount = FlatCorners.size();
  scene.vertices.resize(size_t{scene.vertexCount} * config.shaderConfig.vtxStride);
  for (size_t i = 0; i < FlatCorners.size(); ++i) {
    const auto [x, y] = FlatCorners[i];
    const Point position{x, y, flat_z(plane, x, y)};
    for (size_t axis = 0; axis < position.size(); ++axis) {
      put_component(&scene.vertices[(i * 3 + axis) * sizeof(float)], GX_F32, 0, position[axis], false);
    }
  }
  auto& state = g_gxState;
  state.pnMtx[state.currentPnMtx].pos = {{1.f, 0.f, 0.f, 0.f}, {0.f, 1.f, 0.f, 0.f}, {0.f, 0.f, 1.f, 0.f}};
  state.projType = GX_ORTHOGRAPHIC;
  state.proj.m0 = {1.f, 0.f, 0.f, 0.f};
  state.proj.m1 = {0.f, 1.f, 0.f, 0.f};
  state.proj.m2 = {0.f, 0.f, 1.f, 0.f};
  state.proj.m3 = {0.f, 0.f, 0.f, 1.f};
  state.colorRegs[1] = color;
  state.coplanar = {};
  state.depthFunc = config.depthFunc;
  if (change) {
    change(state);
  }
  return {config, uploads.add(rng, scene, config.shaderConfig)};
}

void draw_layers(std::span<const Layer> layers, const gfx::RenderTargetLayout& layout, bool uber,
                 const std::function<void(const Images&)>& check) {
  const SceneTargets targets{layout};
  const auto readback = create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, Images::Bytes);
  std::vector<CompiledCase> compiled;
  for (const auto& layer : layers) {
    compiled.push_back(uber ? compile_case(uber_pipeline_config(layer.config), layout)
                            : compile_case(layer.config, layout));
    ASSERT_TRUE(compiled.back().errors.empty()) << describe(layer.config) << "\n" << compiled.back().errors;
  }
  const auto encoder = webgpu::g_device.CreateCommandEncoder();
  const auto pass = targets.begin(encoder);
  for (size_t i = 0; i < layers.size(); ++i) {
    render_case(pass, compiled[i].pipeline, layers[i].draw, layers[i].config.dstAlpha);
  }
  pass.End();
  targets.read(encoder, readback, 0);
  submit(encoder);
  with_mapped(readback, [&](const u8* data) { check(Images::at(data)); });
}

void expect_tev_pixel(const ShaderConfig& shader, std::array<u8, 4> expected,
                      const std::function<void(GXState&)>& setup = {}) {
  Uploads uploads;
  const std::array layers{flat_layer(uploads, pipeline_config(shader), {0.f, 0.f, -0.5f}, {}, setup)};
  uploads.submit();
  for (const bool uber : {false, true}) {
    SCOPED_TRACE(uber ? "uber" : "exact");
    draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
      const auto* center = images.color + (PixelCount / 2 + TargetSize / 2) * 4;
      for (u32 channel = 0; channel < 4; ++channel) {
        EXPECT_EQ(center[channel], expected[channel]) << "channel " << channel;
      }
    });
  }
}

// fixed examples of the combiner arithmetic in dolphin hwtests f28077b1, gxtest/tev.cpp
TEST_F(UberShaderTest, HwtestsTevRoundsAfterScalingAndSubtractsWithOppositeTies) {
  auto shader = solid_config();
  auto& stage = shader.tevStages[0];
  stage.colorPass = {GX_CC_C0, GX_CC_C1, GX_CC_C2, GX_CC_ZERO};
  stage.alphaPass = {GX_CA_A0, GX_CA_A1, GX_CA_A2, GX_CA_ZERO};
  stage.alphaOp.op = GX_TEV_SUB;
  stage.alphaOp.bias = GX_TB_ADDHALF;
  const auto inputs = [](GXState& state) {
    state.colorRegs[1] = {-256.f / 255, 0.f, -1.f / 255, 0.f};
    state.colorRegs[2] = {258.f / 255, 128.f / 255, 0.f, 2.f / 255};
    state.colorRegs[3] = {320.f / 255, -128.f / 255, -1.f / 255, 64.f / 255};
  };
  // red and alpha both mix to 0.5. green uses the expanded weight of 129.
  expect_tev_pixel(shader, {1, 65, 0, 128}, inputs);
  stage.colorOp.scale = stage.alphaOp.scale = GX_CS_SCALE_2;
  expect_tev_pixel(shader, {1, 129, 0, 255}, inputs);
  stage.colorOp.scale = stage.alphaOp.scale = GX_CS_DIVIDE_2;
  expect_tev_pixel(shader, {0, 32, 0, 64}, inputs);
}

TEST_F(UberShaderTest, TevPreservesSignedElevenBitResultsUntilOutput) {
  auto shader = solid_config();
  auto& first = shader.tevStages[0];
  first.colorOp.scale = first.alphaOp.scale = GX_CS_SCALE_4;
  const auto inputs = [](GXState& state) {
    state.colorRegs[1] = {-300.f / 255, 300.f / 255, -1.f / 255, 127.f / 255};
  };
  expect_tev_pixel(shader, {0, 255, 0, 255}, inputs);
  first.colorOp.clamp = first.alphaOp.clamp = false;
  expect_tev_pixel(shader, {0, 255, 252, 252}, inputs);
  for (int i = 0; i < 3; ++i) {
    auto& shift = shader.tevStages[shader.tevStageCount++];
    shift.colorPass.d = GX_CC_CPREV;
    shift.alphaPass.d = GX_CA_APREV;
    shift.colorOp.scale = shift.alphaOp.scale = GX_CS_DIVIDE_2;
    shift.colorOp.clamp = shift.alphaOp.clamp = false;
  }
  expect_tev_pixel(shader, {128, 127, 255, 63}, inputs);
}

// r8 alpha comparison from dolphin hwtests f28077b1, gxtest/tev.cpp
TEST_F(UberShaderTest, HwtestsTevR8AlphaCompareUsesColorInputs) {
  auto shader = solid_config();
  auto& stage = shader.tevStages[0];
  stage.colorPass = {GX_CC_C2, GX_CC_C1, GX_CC_ZERO, GX_CC_ZERO};
  stage.alphaPass = {GX_CA_A0, GX_CA_A1, GX_CA_A2, GX_CA_ZERO};
  stage.alphaOp.op = GX_TEV_COMP_R8_GT;
  const auto check = [&](u8 red, u8 alpha) {
    expect_tev_pixel(shader, {red, 0, 0, alpha}, [red](GXState& state) {
      state.colorRegs[1] = state.colorRegs[2] = {127.f / 255, 0.f, 0.f, 0.f};
      state.colorRegs[3] = {red / 255.f, 0.f, 0.f, 1.f};
    });
  };
  check(127, 0);
  check(128, 255);
}

TEST_F(UberShaderTest, TevPackedAlphaCompareReadsColorBeforeTheWrite) {
  auto shader = solid_config();
  auto& stage = shader.tevStages[0];
  stage.colorPass = {GX_CC_C0, GX_CC_C1, GX_CC_ONE, GX_CC_ZERO};
  stage.alphaPass = {GX_CA_A0, GX_CA_A1, GX_CA_KONST, GX_CA_ZERO};
  stage.colorOp.outReg = GX_TEVREG0;
  stage.colorOp.op = GX_TEV_COMP_GR16_GT;
  stage.alphaOp.op = GX_TEV_COMP_R8_GT;
  const auto inputs = [](GXState& state) {
    state.colorRegs[1] = {128.f / 255, 1.f / 255, 1.f / 255, 0.f};
    state.colorRegs[2] = {127.f / 255, 2.f / 255, 0.f, 1.f};
  };
  expect_tev_pixel(shader, {0, 0, 0, 255}, inputs);
  stage.colorOp.op = GX_TEV_COMP_BGR24_GT;
  stage.alphaOp.op = GX_TEV_COMP_A8_GT;
  expect_tev_pixel(shader, {255, 255, 255, 0}, inputs);
  stage.colorOp.op = GX_TEV_COMP_RGB8_GT;
  stage.alphaOp.op = GX_TEV_COMP_GR16_EQ;
  expect_tev_pixel(shader, {255, 0, 255, 0}, inputs);
}

// half, fixed fractions and reserved selectors from dolphin hwtests f28077b1, gxtest/tev.cpp
TEST_F(UberShaderTest, HwtestsTevKonstAndHalfAreByteValues) {
  auto shader = solid_config();
  auto& stage = shader.tevStages[0];
  stage.colorPass.d = GX_CC_HALF;
  stage.alphaPass.d = GX_CA_KONST;
  stage.kaSel = GX_TEV_KASEL_4_8;
  expect_tev_pixel(shader, {128, 128, 128, 128});
  stage.colorPass.d = GX_CC_KONST;
  stage.kcSel = GX_TEV_KCSEL_4_8;
  stage.kaSel = GX_TEV_KASEL_7_8;
  expect_tev_pixel(shader, {128, 128, 128, 223});
  stage.kcSel = GX_TEV_KCSEL_3_8;
  stage.kaSel = GX_TEV_KASEL_5_8;
  expect_tev_pixel(shader, {96, 96, 96, 159});
  stage.kcSel = GX_TEV_KCSEL_K2;
  stage.kaSel = GX_TEV_KASEL_K2_B;
  expect_tev_pixel(shader, {10, 20, 30, 30}, [](GXState& state) {
    state.kcolors[2] = {10.f / 255, 20.f / 255, 30.f / 255, 40.f / 255};
  });
  stage.kcSel = static_cast<GXTevKColorSel>(8);
  stage.kaSel = static_cast<GXTevKAlphaSel>(12);
  expect_tev_pixel(shader, {0, 0, 0, 0});
}

// the largest distance between the depth buffer and what `expected` has for the clip space x and y of a pixel
float worst_depth(const Images& images, const std::function<float(float, float)>& expected) {
  float worst = 0.f;
  for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
    const float x = (static_cast<float>(pixel % TargetSize) + 0.5f) * 2.f / TargetSize - 1.f;
    const float y = 1.f - (static_cast<float>(pixel / TargetSize) + 0.5f) * 2.f / TargetSize;
    worst = std::max(worst, std::abs(std::bit_cast<float>(load_u32(images.depth, pixel)) - expected(x, y)));
  }
  return worst;
}

// GXSetCoPlanar: a layer that is somewhere else still lies on the triangle before it
TEST_F(UberShaderTest, FrozenDepthLiesOnTheReferenceTriangle) {
  constexpr Point Base{0.3f, 0.15f, -0.5f};
  constexpr Vec4<float> Red{1.f, 0.f, 0.f, 1.f};
  constexpr Vec4<float> Green{0.f, 1.f, 0.f, 1.f};
  std::array<Vec4<float>, 3> corners;
  for (size_t i = 0; i < corners.size(); ++i) {
    const auto [x, y] = FlatCorners[i];
    corners[i] = {x, y, flat_z(Base, x, y), 1.f};
  }
  // each layer is on the side where its own depth would lose
  for (const auto& [func, z] : {std::pair{GX_LEQUAL, -0.01f}, std::pair{GX_GEQUAL, -0.99f}, std::pair{GX_ALWAYS, -0.99f}}) {
    Uploads uploads;
    const auto base = pipeline_config(solid_config());
    auto frozen = base;
    frozen.depthFunc = func;
    frozen.shaderConfig.remapsDepth = true;
    const std::array layers{
        flat_layer(uploads, base, Base, Red),
        flat_layer(uploads, frozen, {0.f, 0.f, z}, Green,
                   [&](GXState& state) {
                     const auto plane = triangle_depth_plane(corners, state.renderViewport);
                     ASSERT_TRUE(plane);
                     state.coplanar.plane = *plane;
                     state.coplanar.enabled = state.coplanar.known = true;
                   }),
    };
    uploads.submit();
    for (const bool uber : {false, true}) {
      for (const bool multisampled : {false, true}) {
        SCOPED_TRACE(fmt::format("function {}{}{}", static_cast<u32>(func), uber ? ", uber" : ", exact",
                                 multisampled ? ", multisampled" : ""));
        draw_layers(layers, multisampled ? multisampled_layout() : target_layout(false), uber, [&](const Images& images) {
          u32 missing = 0;
          for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
            missing += images.color[pixel * 4] != 0 || images.color[pixel * 4 + 1] != 255;
          }
          EXPECT_EQ(missing, 0u);
          if (!multisampled) {
            // half a pixel of slope, which depth_plane adds to win or lose for sure
            const float slack = func == GX_ALWAYS ? 0.f : (Base[0] + Base[1]) / TargetSize;
            EXPECT_LE(worst_depth(images, [&](float x, float y) { return -flat_z(Base, x, y); }), slack + 1e-5f);
          }
        });
      }
    }
  }
}

// dolphin hwtests f28077b1, gxtest/clipping.cpp cases 7-10. their projection negates the input depth.
TEST_F(UberShaderTest, HwtestsBothClipModesRejectTrianglesBeyondEitherDepthPlane) {
  auto config = pipeline_config(solid_config());
  config.depthFunc = GX_ALWAYS;
  constexpr Vec4<float> Red{1.f, 0.f, 0.f, 1.f};
  constexpr Vec4<float> Green{0.f, 1.f, 0.f, 1.f};
  for (const bool disabled : {false, true}) {
    config.shaderConfig.clipDisabled = disabled;
    config.shaderConfig.remapsDepth = disabled;
    Uploads uploads;
    const std::array layers{
        flat_layer(uploads, config, {0.f, 0.f, -0.5f}, Green),
        flat_layer(uploads, config, {0.f, 0.f, -1.1f}, Red),
        flat_layer(uploads, config, {0.f, 0.f, 0.00001f}, Red),
    };
    uploads.submit();
    for (const bool uber : {false, true}) {
      SCOPED_TRACE(fmt::format("clip disabled {}, uber {}", disabled, uber));
      draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
        const auto* center = images.color + (PixelCount / 2 + TargetSize / 2) * 4;
        EXPECT_EQ(center[1], 255);
      });
    }
  }
}

TEST_F(UberShaderTest, DisabledClippingKeepsCrossingsAndRejectsOutsideTriangles) {
  auto base = pipeline_config(solid_config());
  base.depthFunc = GX_ALWAYS;
  auto unclipped = base;
  unclipped.shaderConfig.clipDisabled = true;
  unclipped.shaderConfig.remapsDepth = true;
  constexpr Vec4<float> Red{1.f, 0.f, 0.f, 1.f};
  constexpr Vec4<float> Green{0.f, 1.f, 0.f, 1.f};
  for (const Point plane : {Point{-0.375f, 0.f, -0.875f}, Point{0.375f, 0.f, -0.125f}}) {
    Uploads uploads;
    const std::array layers{
        flat_layer(uploads, base, {0.f, 0.f, -0.5f}, Red),
        flat_layer(uploads, unclipped, plane, Green),
        flat_layer(uploads, unclipped, {0.f, 0.f, -1.25f}, Red),
        flat_layer(uploads, unclipped, {0.f, 0.f, 0.25f}, Red),
    };
    uploads.submit();
    for (const bool uber : {false, true}) {
      SCOPED_TRACE(fmt::format("slope {}, uber {}", plane[0], uber));
      draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
        for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
          ASSERT_EQ(images.color[pixel * 4 + 1], 255) << pixel;
        }
        EXPECT_LE(worst_depth(images, [&](float x, float y) {
                    return std::clamp(-flat_z(plane, x, y), 0.f, 1.f);
                  }), 1e-5f);
      });
    }
  }
}

TEST_F(UberShaderTest, DisabledClippingRejectsOutsideTrianglesWithoutWritingDepth) {
  auto base = pipeline_config(solid_config());
  base.depthFunc = GX_ALWAYS;
  auto color = base;
  color.depthCompare = color.depthUpdate = false;
  color.shaderConfig.clipDisabled = true;
  constexpr Vec4<float> Red{1.f, 0.f, 0.f, 1.f};
  constexpr Vec4<float> Green{0.f, 1.f, 0.f, 1.f};
  Uploads uploads;
  const std::array layers{
      flat_layer(uploads, base, {0.f, 0.f, -0.25f}, Red),
      flat_layer(uploads, color, {-0.375f, 0.f, -0.875f}, Green),
      flat_layer(uploads, color, {0.f, 0.f, -1.25f}, Red),
      flat_layer(uploads, color, {0.f, 0.f, 0.25f}, Red),
  };
  uploads.submit();
  for (const bool uber : {false, true}) {
    for (const bool msaa : {false, true}) {
      SCOPED_TRACE(fmt::format("uber {}, msaa {}", uber, msaa));
      draw_layers(layers, msaa ? multisampled_layout() : target_layout(false), uber, [&](const Images& images) {
        for (u32 pixel = 0; pixel < PixelCount; ++pixel) {
          ASSERT_EQ(images.color[pixel * 4 + 1], 255) << pixel;
        }
        if (!msaa) {
          EXPECT_EQ(worst_depth(images, [](float, float) { return 0.25f; }), 0.f);
        }
      });
    }
  }
}

TEST_F(UberShaderTest, DisabledClippingProjectsDepthAcrossTheEyePlane) {
  auto config = pipeline_config(solid_config());
  config.depthFunc = GX_ALWAYS;
  config.shaderConfig.clipDisabled = true;
  config.shaderConfig.remapsDepth = true;
  Uploads uploads;
  // w = (1 + x) / 2 is zero at both left vertices. after projection, 1/w = 2 - ndc_x.
  const std::array layers{flat_layer(uploads, config, {-0.5f, 0.f, -0.5f}, {1.f, 1.f, 1.f, 1.f}, [](GXState& state) {
    state.projType = GX_PERSPECTIVE;
    state.proj.m2 = {0.f, 0.f, -1.f, -1.f};
    state.proj.m3 = {0.f, 0.f, -1.f, 0.f};
    state.renderViewport.znear = 0.25f;
    state.renderViewport.zfar = 0.75f;
  })};
  uploads.submit();
  for (const bool uber : {false, true}) {
    SCOPED_TRACE(uber);
    draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
      EXPECT_LE(worst_depth(images, [](float x, float) { return std::min(1.f, 0.75f - 0.5f * x); }), 1e-5f);
    });
  }
}

// the hardware takes any depth range, and clamps the result to 24 bits
TEST_F(UberShaderTest, DepthRangesOutsideOfWebGPU) {
  constexpr Point Plane{0.3f, 0.15f, -0.5f};
  auto config = pipeline_config(solid_config());
  config.depthFunc = GX_ALWAYS;
  config.shaderConfig.remapsDepth = true;
  for (const auto& [zNear, zFar] : {std::pair{0.75f, 0.25f}, std::pair{-0.5f, 1.5f}, std::pair{1.f, 0.f},
                                    std::pair{0.f, 2.f}, std::pair{1.5f, 0.5f}}) {
    Uploads uploads;
    const std::array layers{flat_layer(uploads, config, Plane, {1.f, 1.f, 1.f, 1.f}, [&](GXState& state) {
      state.renderViewport.znear = zNear;
      state.renderViewport.zfar = zFar;
      EXPECT_TRUE(remaps_depth(state));
    })};
    uploads.submit();
    for (const bool uber : {false, true}) {
      SCOPED_TRACE(fmt::format("{} to {}{}", zNear, zFar, uber ? ", uber" : ", exact"));
      draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
        EXPECT_LE(worst_depth(images,
                              [&](float x, float y) {
                                return 1.f - std::clamp(zFar + flat_z(Plane, x, y) * (zFar - zNear), 0.f, 1.f);
                              }),
                  1e-5f);
      });
    }
  }
}

// blending can't do logic ops, but has to get bits that are all 0 or all 1 right
TEST_F(UberShaderTest, LogicOpsMatchTheirTruthTable) {
  constexpr Vec4<float> Destination{0.f, 1.f, 0.f, 1.f};
  auto below = pipeline_config(solid_config());
  below.depthFunc = GX_ALWAYS;
  for (u32 op = GX_LO_CLEAR; op <= GX_LO_SET; ++op) {
    auto config = below;
    config.blendMode = GX_BM_LOGIC;
    config.blendOp = static_cast<GXLogicOp>(op);
    config.shaderConfig.logicSource = underlying(logic_source(config.blendMode, config.blendOp));
    for (const u32 source : {0u, 1u}) {
      const auto value = static_cast<float>(source);
      Uploads uploads;
      const std::array layers{
          flat_layer(uploads, below, {0.f, 0.f, -0.5f}, Destination),
          flat_layer(uploads, config, {0.f, 0.f, -0.5f}, {value, value, value, value}),
      };
      uploads.submit();
      for (const bool uber : {false, true}) {
        SCOPED_TRACE(fmt::format("op {} source {}{}", op, source, uber ? ", uber" : ", exact"));
        draw_layers(layers, target_layout(false), uber, [&](const Images& images) {
          for (u32 c = 0; c < 4; ++c) {
            // the number of an op holds its results, for 1 and 1 first and for 0 and 0 last
            const u32 bit = (source != 0 ? 0 : 2) + (Destination[c] != 0.f ? 0 : 1);
            EXPECT_EQ(u32{images.color[(PixelCount / 2 + TargetSize / 2) * 4 + c]}, (op >> bit & 1) * 255)
                << "channel " << c;
          }
        });
      }
    }
  }
}

TEST_F(UberShaderTest, LogicOpsInvertTheResultOfThePreviousPrimitive) {
  take_uber_draw_count();
  const auto layout = target_layout(false);
  const SceneTargets targets{layout};
  const auto readback = create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, Images::Bytes);
  const auto& resources = gfx::detail::resources();
  // a nonzero first index, then the triangles in reverse order and the point expansion quad
  constexpr std::array<u16, 14> Indices{0, 0, 3, 4, 5, 0, 1, 2, 0, 1, 3, 3, 2, 0};
  webgpu::g_queue.WriteBuffer(resources.indexBuffer, 0, Indices.data(), sizeof(Indices));
  for (const auto op : {GX_LO_REVOR, GX_LO_NAND}) {
    for (const bool points : {false, true}) {
      auto config = pipeline_config({});
      config.depthFunc = GX_ALWAYS;
      config.blendMode = GX_BM_LOGIC;
      config.blendOp = op;
      auto& shader = config.shaderConfig;
      shader.logicSource = underlying(logic_source(config.blendMode, op));
      shader.lineMode = points ? 3 : 0;
      add_float_attr(shader, GX_VA_POS, 3);
      shader.attrs[GX_VA_CLR0] = {
          .attrType = GX_DIRECT, .cnt = 1, .compType = GX_RGBA8, .offset = shader.vtxStride, .le = false};
      shader.vtxStride += 4;
      shader.colorChannels[GX_COLOR0].matSrc = shader.colorChannels[GX_ALPHA0].matSrc = GX_SRC_VTX;
      add_stage(shader, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_RASC, 0).alphaPass = {
          GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_RASA};

      Uploads uploads;
      Rng rng{1};
      auto scene = make_scene(rng, shader, {.fullScreenLayers = 2});
      if (points) {
        scene.vertexCount = 2;
        const Point center{};
        for (u32 i = 0; i < 2; ++i) {
          write_element(rng, GX_VA_POS, shader.attrs[GX_VA_POS], &scene.vertices[i * shader.vtxStride], &center);
        }
        g_gxState.pointSize = 192;
      }
      const auto layer = [&](bool reverse) {
        for (u32 i = 0; i < scene.vertexCount; ++i) {
          const bool first = (i < scene.vertexCount / 2) != reverse;
          auto* color = &scene.vertices[i * shader.vtxStride + shader.attrs[GX_VA_CLR0].offset];
          color[0] = color[2] = first ? 255 : 0;
          color[1] = color[3] = first ? 0 : 255;
        }
        return uploads.add(rng, scene, shader);
      };
      const auto native = layer(false);
      const auto replay = layer(true);
      ASSERT_EQ(native.uniformOffset, 0u);
      uploads.submit();
      for (const bool uber : {false, true}) {
        const auto ref = uber ? gfx::find_uber_pipeline(config, layout) : gfx::find_pipeline(config, layout);
        for (const bool indexed : {false, true}) {
          if (points && !indexed) continue;
          for (const bool blended : {false, true}) {
            SCOPED_TRACE(fmt::format("op {} points {} uber {} indexed {} replay {}", static_cast<u32>(op), points,
                                     uber, indexed, blended));
            const auto encoder = webgpu::g_device.CreateCommandEncoder();
            const auto pass = targets.begin(encoder);
            pass.SetBindGroup(0, resources.staticBindGroup);
            const std::array vertices{replay.immediates.vtxStart};
            const std::array blocks{replay.uniformOffset};
            if (blended) {
              g_blendedVertices = vertices;
              g_blendedBlocks = blocks;
            }
            reset_encode_state();
            render(DrawData{
                .pipeline = ref,
                .uberPipeline = uber ? ref : 0,
                .textureBindGroup = native.textures.Get(),
                .idxRange = {.offset = points ? 16u : 4u},
                .blendedDraw = 0,
                .immediateData = native.immediates,
                .vtxCount = static_cast<u16>(native.vertexCount),
                .instanceCount = static_cast<u16>(points ? 2 : 1),
                .indexCount = indexed ? 6u : 0u,
                .dstAlpha = UINT32_MAX,
            }, pass);
            reset_encode_state();
            g_blendedVertices = {};
            g_blendedBlocks = {};
            pass.End();
            targets.read(encoder, readback, 0);
            submit(encoder);
            with_mapped(readback, [&](const u8* data) {
              const auto* center = Images::at(data).color + (PixelCount / 2 + TargetSize / 2) * 4;
              // REVOR with 1 then 0, or NAND with 0 then 1, gives 0 regardless of the initial pixel.
              const bool reversed = blended != (indexed && !points);
              const bool red = reversed != (op == GX_LO_NAND);
              EXPECT_EQ(center[0], red ? 255 : 0);
              EXPECT_EQ(center[1], red ? 0 : 255);
              EXPECT_EQ(center[2], center[0]);
              EXPECT_EQ(center[3], center[1]);
            });
          }
        }
      }
    }
  }
  EXPECT_EQ(take_uber_draw_count(), 6u); // two ops, three native draws each
}

TEST_F(UberShaderTest, RealPipelinesMatchBlending) { expect_same_pictures(blend_cases(), target_layout(false)); }

TEST_F(UberShaderTest, RealPipelinesMatchDepth) { expect_same_pictures(depth_cases(), target_layout(false)); }

TEST_F(UberShaderTest, RealPipelinesMatchAlpha) { expect_same_pictures(alpha_cases(), target_layout(false)); }

TEST_F(UberShaderTest, RealPipelinesMatchAlphaWithoutDualSource) {
  const bool supported = std::exchange(webgpu::g_dualSourceBlendingSupported, false);
  expect_same_pictures(alpha_cases(), target_layout(false));
  webgpu::g_dualSourceBlendingSupported = supported;
}

TEST_F(UberShaderTest, RealPipelinesMatchBlendingMultisampled) {
  expect_same_pictures(blend_cases(), multisampled_layout());
}

TEST_F(UberShaderTest, RealPipelinesMatchDepthMultisampled) {
  expect_same_pictures(depth_cases(), multisampled_layout());
}

TEST_F(UberShaderTest, RealPipelinesMatchAlphaMultisampled) {
  expect_same_pictures(alpha_cases(), multisampled_layout());
}

TEST_F(UberShaderTest, RealPipelinesMatchBlendingWithNormals) {
  expect_same_pictures(blend_cases(), target_layout(true));
}

TEST_F(UberShaderTest, RealPipelinesMatchDepthWithNormals) { expect_same_pictures(depth_cases(), target_layout(true)); }

TEST_F(UberShaderTest, RealPipelinesMatchAlphaWithNormals) { expect_same_pictures(alpha_cases(), target_layout(true)); }

TEST_F(UberShaderTest, RealPipelinesMatchPipelineCaches) {
  std::vector<PipelineCase> cases;
  std::set<HashType> known;
  if (!read_pipeline_caches([&](const std::string& source, u32 row, const PipelineConfig& config) {
        if (known.insert(xxh3_hash(uber_pipeline_config(config), xxh3_hash(config.shaderConfig))).second) {
          cases.push_back({.source = source, .index = row, .config = config});
        }
      })) {
    GTEST_SKIP() << "UBER_TEST_DBS isn't set";
  }
  ASSERT_FALSE(cases.empty());
  expect_same_pictures(std::move(cases), target_layout(false));
}

TEST_F(UberShaderTest, WarmUpDropsTheOldLayout) {
  if (!s_threadSafe) {
    GTEST_SKIP() << "The device can't be used from several threads";
  }
  const auto uber_ref = [](const UberPipelineConfig& config, const gfx::RenderTargetLayout& layout) {
    return xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GXUber)));
  };
  restart_pipeline_cache(true);
  const auto oldLayout = gfx::scene_render_target_layout();
  // more than there are workers, so some are still queued when the layout changes
  std::vector<gfx::PipelineRef> asked;
  auto config = pipeline_config(varied_config());
  config.cullMode = GX_CULL_FRONT;
  config.blendMode = GX_BM_SUBTRACT;
  for (u32 func = GX_NEVER; func <= GX_ALWAYS; ++func) {
    config.depthFunc = static_cast<GXCompare>(func);
    asked.push_back(gfx::find_pipeline(config, oldLayout));
    asked.push_back(gfx::find_uber_pipeline(config, oldLayout));
  }
  for (const bool depth : {false, true}) {
    asked.push_back(gfx::find_pipeline(gfx::clear::PipelineConfig{.clearDepth = depth}, oldLayout));
  }
  const auto lastOne = uber_ref(CommonUberPipelines.back(), oldLayout);
  const u32 before = aurora_get_queued_pipeline_count();
  EXPECT_GT(before, CommonUberPipelines.size() / 2);

  webgpu::g_frameBuffer.format = wgpu::TextureFormat::BGRA8Unorm;
  const auto newLayout = gfx::scene_render_target_layout();
  EXPECT_NE(newLayout.key, oldLayout.key);
  EXPECT_FALSE(gfx::is_pipeline_ready(lastOne));
  const auto start = Clock::now();
  gfx::begin_pipeline_frame();
  // the new layout's warmup takes the place of the old one
  const u32 after = aurora_get_queued_pipeline_count();
  EXPECT_LT(after, before + CommonUberPipelines.size() * 2 / 3);

  for (const auto ref : asked) {
    gfx::CompiledPipeline compiled;
    EXPECT_TRUE(gfx::get_pipeline(ref, compiled));
    EXPECT_TRUE(compiled.main);
  }
  while ((aurora_get_queued_pipeline_count() != 0 || aurora_get_queued_uber_pipeline_count() != 0) &&
         ms_since(start) < 300'000) {
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
  }
  EXPECT_EQ(aurora_get_queued_pipeline_count(), 0u);
  EXPECT_EQ(aurora_get_queued_uber_pipeline_count(), 0u);
  EXPECT_FALSE(gfx::is_pipeline_ready(lastOne));
  for (const auto& common : CommonUberPipelines) {
    EXPECT_TRUE(gfx::is_pipeline_ready(uber_ref(common, newLayout)));
  }
  fmt::println("{} queued before the change, {} after, all done in {:.1f} s", before, after, ms_since(start) / 1000);
  webgpu::g_frameBuffer.format = ColorFormat;
  restart_pipeline_cache(false);
}

TEST_F(UberShaderTest, ShutdownDropsWhatIsQueued) {
  if (!s_threadSafe) {
    GTEST_SKIP() << "The device can't be used from several threads";
  }
  restart_pipeline_cache(true);
  EXPECT_GT(aurora_get_queued_pipeline_count(), 0u);
  EXPECT_GT(aurora_get_queued_uber_pipeline_count(), 0u);
  const auto start = Clock::now();
  gfx::shutdown_pipeline_cache();
  fmt::println("shut down in {:.1f} s", ms_since(start) / 1000);
  EXPECT_EQ(aurora_get_queued_pipeline_count(), 0u);
  EXPECT_EQ(aurora_get_queued_uber_pipeline_count(), 0u);
  restart_pipeline_cache(false);
}

// ---------------------------------------------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------------------------------------------

TEST_F(UberShaderTest, DISABLED_Benchmark) {
  constexpr u32 Width = 1920;
  constexpr u32 Height = 1080;
  constexpr u32 Layers = 32;
  constexpr u32 Runs = 15;
  constexpr double Megapixels = double{Width} * Height * Layers / 1e6;

  // first, while nothing has been compiled yet. a driver with a disk cache is only cold on its very first run.
  clear_uber_shader_cache();
  auto at = Clock::now();
  const auto shader = build_uber_shader({});
  const double moduleMs = ms_since(at);
  at = Clock::now();
  const auto uberPipeline = make_pipeline(light_config(), DstAlphaMode::None, false, {}, true);
  const double pipelineMs = ms_since(at);
  at = Clock::now();
  const auto blendPipeline = make_pipeline(light_config(), DstAlphaMode::None, false, {.sourceAlpha = true}, true);
  fmt::println("ubershader: module {:.1f} ms, first pipeline {:.1f} ms, one with other blending {:.1f} ms", moduleMs,
               pipelineMs, ms_since(at));

  const auto targets = Targets::create(Width, Height);
  wgpu::QuerySet queries;
  wgpu::Buffer resolved;
  wgpu::Buffer readback;
  if (s_timestamps) {
    const wgpu::QuerySetDescriptor descriptor{.type = wgpu::QueryType::Timestamp, .count = 2};
    queries = webgpu::g_device.CreateQuerySet(&descriptor);
    resolved = create_buffer(wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc, 16);
    readback = create_buffer(wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, 16);
  }
  const auto time_draw = [&](const wgpu::RenderPipeline& pipeline, const Draw& draw) {
    std::vector<double> times;
    for (u32 run = 0; run < Runs; ++run) {
      const wgpu::PassTimestampWrites timestamps{
          .querySet = queries, .beginningOfPassWriteIndex = 0, .endOfPassWriteIndex = 1};
      const auto encoder = webgpu::g_device.CreateCommandEncoder();
      encode_draw(encoder, targets, pipeline, draw, {.timestamps = s_timestamps ? &timestamps : nullptr});
      if (s_timestamps) {
        encoder.ResolveQuerySet(queries, 0, 2, resolved, 0);
        encoder.CopyBufferToBuffer(resolved, 0, readback, 0, 16);
      }
      const auto start = Clock::now();
      submit(encoder);
      if (s_timestamps) {
        with_mapped(readback, [&](const u8* data) {
          times.push_back(static_cast<double>(unaligned_load<uint64_t>(data + 8) - unaligned_load<uint64_t>(data)));
        });
      } else {
        const auto future = webgpu::g_queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                                                [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {});
        webgpu::g_instance.WaitAny(future, 60'000'000'000);
        times.push_back(ms_since(start) * 1e6);
      }
    }
    if (times.empty()) {
      return 0.0; // with_mapped has reported why
    }
    std::ranges::sort(times);
    return times[times.size() / 2] / Megapixels;
  };

  fmt::println("{} layers of {}x{}, {}", Layers, Width, Height, s_timestamps ? "gpu timestamps" : "submit to done");
  const std::array<std::pair<const char*, ShaderConfig>, 3> configs{{
      {"light", light_config()},
      {"typical", typical_config()},
      {"heavy", heavy_config()},
  }};
  for (const auto& [name, config] : configs) {
    Rng rng{42};
    Uploads uploads;
    const auto scene = make_scene(rng, config, {.width = Width, .height = Height, .fullScreenLayers = Layers});
    const auto draw = uploads.add(rng, scene, config);
    uploads.submit();
    at = Clock::now();
    const auto exactPipeline = make_pipeline(config, DstAlphaMode::None, false, {}, false);
    const double compileMs = ms_since(at);
    const double exact = time_draw(exactPipeline, draw);
    const double uber = time_draw(uberPipeline, draw);
    fmt::println("{:<8} exact {:8.0f} ns/Mpixel, uber {:8.0f} ns/Mpixel, {:.2f}x (own shader compiled in {:.1f} ms)",
                 name, exact, uber, uber / exact, compileMs);
  }
}

} // namespace
} // namespace aurora::gx
