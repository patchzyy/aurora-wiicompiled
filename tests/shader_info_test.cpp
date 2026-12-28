#include "gx/shader_info.hpp"
#include "gx/uber_pipeline_states.hpp"

#include <gtest/gtest.h>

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
