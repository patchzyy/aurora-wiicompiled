#include "gx/shader_info.hpp"
#include "gx/uber_pipeline_states.hpp"

#include <gtest/gtest.h>

#include <cstring>

namespace aurora::gx {
TEST(ShaderInfoTest, TexgenUsesColorEvenWithoutRasterInput) {
  ShaderConfig config{};
  config.tevStageCount = 1;
  auto& stage = config.tevStages[0];
  stage.texCoordId = GX_TEXCOORD0;
  stage.texMapId = GX_TEXMAP0;
  stage.colorPass.d = GX_CC_TEXC;
  config.tcgs[1].src = GX_TG_COLOR1;
  EXPECT_TRUE(build_shader_info(config).sampledColorChannels.none());
  config.tcgs[0].src = GX_TG_COLOR0;
  EXPECT_EQ(build_shader_info(config).sampledColorChannels.to_ulong(), 1u);
  config.tcgs[0].src = GX_TG_COLOR1;
  EXPECT_EQ(build_shader_info(config).sampledColorChannels.to_ulong(), 2u);
}

TEST(ShaderInfoTest, ManyPlacesInOneTextureMakeABlur) {
  ShaderConfig config{};
  config.tevStageCount = 4;
  for (int i = 0; i < 4; ++i) {
    auto& stage = config.tevStages[i];
    stage.texCoordId = static_cast<GXTexCoordID>(i);
    stage.texMapId = GX_TEXMAP2;
    stage.colorPass.d = GX_CC_TEXC;
    config.tcgs[i].src = GX_TG_TEX0;
  }
  EXPECT_TRUE(build_shader_info(config).blurredTextures.none());
  for (int i = 0; i < 4; ++i) {
    config.tcgs[i].mtx = static_cast<GXTexMtx>(GX_TEXMTX0 + 3 * i);
  }
  EXPECT_EQ(build_shader_info(config).blurredTextures.to_ulong(), 1u << GX_TEXMAP2);
  config.tevStages[3].texCoordId = GX_TEXCOORD0;
  EXPECT_TRUE(build_shader_info(config).blurredTextures.none());
  config.tevStages[3].texCoordId = GX_TEXCOORD3;
  config.tevStages[3].texMapId = GX_TEXMAP0;
  EXPECT_TRUE(build_shader_info(config).blurredTextures.none());
}

TEST(PipelineConfigTest, ReusedConfigMatchesAFreshOne) {
  auto& state = g_gxState;
  state = GXState{};
  state.vtxDesc[GX_VA_POS] = GX_DIRECT;
  state.vtxDesc[GX_VA_TEX0] = GX_INDEX8;
  state.numTevStages = MaxTevStages;
  state.numIndStages = MaxIndStages;
  state.numTexGens = MaxTexCoord;
  state.dualTex = true;
  state.zTextureOp = GX_ZT_ADD;
  state.zTextureFormat = 2;
  state.fog.type = GX_FOG_PERSP_LIN;
  state.fog.rangeEnabled = true;
  state.alphaCompare = {GX_GREATER, 10, GX_AOP_OR, GX_LESS, 20};
  for (auto& stage : state.tevStages) {
    stage.colorPass.a = GX_CC_KONST;
    stage.kcSel = GX_TEV_KCSEL_K0;
    stage.texCoordId = GX_TEXCOORD3;
    stage.texMapId = GX_TEXMAP2;
    stage.indTexMtxId = GX_ITM_0;
  }
  state.indStages.fill({GX_TEXCOORD1, GX_TEXMAP2, GX_ITS_2, GX_ITS_2});
  for (auto& channel : state.colorChannelConfig) {
    channel.lightingEnabled = true;
    channel.attnFn = GX_AF_SPOT;
  }
  for (auto& tcg : state.tcgs) {
    tcg = {.type = GX_TG_MTX3x4, .src = GX_TG_POS, .postMtx = GX_PTTEXMTX1, .normalize = true};
  }
  PipelineConfig reused{};
  populate_pipeline_config(reused, GX_LINES, GX_VTXFMT0);
  EXPECT_EQ(reused.shaderConfig.tevStages.back().kcSel, GX_TEV_KCSEL_K0);

  for (const u8 stages : {3, 1, 2}) {
    state = GXState{};
    state.numTevStages = stages;
    populate_pipeline_config(reused, GX_TRIANGLES, GX_VTXFMT0);
    PipelineConfig fresh{};
    populate_pipeline_config(fresh, GX_TRIANGLES, GX_VTXFMT0);
    EXPECT_EQ(std::memcmp(&reused, &fresh, sizeof(fresh)), 0) << int{stages} << " stages";
  }
  state = GXState{};
}

PipelineConfig pipeline_state(const UberPipelineConfig& state) {
  PipelineConfig config{
      .depthFunc = state.depthFunc,
      .cullMode = state.cullMode,
      .blendMode = state.blendMode,
      .blendFacSrc = state.blendFacSrc,
      .blendFacDst = state.blendFacDst,
      .blendOp = GX_LO_OR,
      .dstAlpha = state.dstAlpha,
      .depthCompare = true,
      .depthUpdate = (state.flags & UberDepth) != 0,
      .alphaUpdate = (state.flags & UberAlpha) != 0,
      .colorUpdate = (state.flags & UberColor) != 0,
  };
  config.shaderConfig.zTextureOp = (state.flags & UberZTexture) != 0 ? GX_ZT_REPLACE : GX_ZT_DISABLE;
  return config;
}

TEST(UberPipelineTest, CommonStatesAreDistinctAndCanonical) {
  for (size_t i = 0; i < CommonUberPipelines.size(); ++i) {
    const auto& state = CommonUberPipelines[i];
    EXPECT_EQ(uber_pipeline_config(pipeline_state(state)), state) << "row " << i;
    for (size_t j = 0; j < i; ++j) {
      EXPECT_NE(CommonUberPipelines[j], state) << "rows " << j << " and " << i;
    }
  }
}

TEST(UberPipelineTest, IgnoredStateDoesNotMakeAnotherPipeline) {
  const auto base = pipeline_state({.flags = UberColor | UberAlpha});
  const auto expected = uber_pipeline_config(base);

  auto config = base;
  config.depthCompare = false;
  config.depthFunc = GX_LESS;
  config.depthUpdate = true;
  EXPECT_EQ(uber_pipeline_config(config), expected);

  config = base;
  config.blendFacSrc = GX_BL_SRCALPHA;
  config.blendOp = GX_LO_CLEAR;
  EXPECT_EQ(uber_pipeline_config(config), expected);

  config = base;
  config.blendMode = GX_BM_LOGIC;
  config.blendOp = GX_LO_COPY;
  EXPECT_EQ(uber_pipeline_config(config), expected);
  config.blendOp = GX_LO_OR;
  EXPECT_NE(uber_pipeline_config(config), expected);

  // the value of a fixed destination alpha is set per draw, but 0 needs no shader help
  config = base;
  config.dstAlpha = 1;
  const auto fixedAlpha = uber_pipeline_config(config);
  EXPECT_NE(fixedAlpha, expected);
  config.dstAlpha = 200;
  EXPECT_EQ(uber_pipeline_config(config), fixedAlpha);
  config.dstAlpha = 0;
  EXPECT_NE(uber_pipeline_config(config), fixedAlpha);
  config.alphaUpdate = false;
  config.dstAlpha = 200;
  EXPECT_EQ(uber_pipeline_config(config).dstAlpha, UINT32_MAX);
}
} // namespace aurora::gx
