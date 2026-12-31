#include "gx/depth_plane.hpp"
#include "gx/shader_info.hpp"
#include "gx/uber_pipeline_states.hpp"

#include <gtest/gtest.h>

#include <cstring>

namespace aurora::gx {
TEST(ShaderInfoTest, TevReadsAlphaBeforeWritingSameRegister) {
  ShaderConfig config{};
  config.tevStageCount = 1;
  auto& stage = config.tevStages[0];
  stage.alphaPass.d = GX_CA_APREV;
  const auto info = build_shader_info(config);
  EXPECT_TRUE(info.loadsTevReg.test(GX_TEVPREV));
  EXPECT_NE(build_uniform_layout(config, info).tevRegs[GX_TEVPREV], 0u);
}

TEST(ShaderInfoTest, TevSplitDestinationsPreserveUnwrittenComponents) {
  ShaderConfig config{};
  config.tevStageCount = 2;
  config.tevStages[0].colorOp.outReg = GX_TEVREG0;
  config.tevStages[0].alphaOp.outReg = GX_TEVREG1;
  auto& next = config.tevStages[1];
  next.colorPass.a = GX_CC_A0;
  next.colorPass.b = GX_CC_C1;
  const auto info = build_shader_info(config);
  EXPECT_EQ(info.loadsTevReg.to_ulong(), (1u << GX_TEVREG0) | (1u << GX_TEVREG1));
  EXPECT_EQ(info.writesTevReg.to_ulong(), (1u << GX_TEVREG0) | (1u << GX_TEVREG1) | (1u << GX_TEVPREV));

  next.colorPass.a = GX_CC_C0;
  next.colorPass.b = GX_CC_A1;
  next.alphaPass.d = GX_CA_A1;
  EXPECT_TRUE(build_shader_info(config).loadsTevReg.none());
  next.alphaPass.d = GX_CA_A0;
  EXPECT_EQ(build_shader_info(config).loadsTevReg.to_ulong(), 1u << GX_TEVREG0);
}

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

TEST(ShaderInfoTest, ABlockWithEverythingHasRoom) {
  ShaderConfig config{};
  for (auto& channel : config.colorChannels) {
    channel.lightingEnabled = true;
    channel.ambSrc = channel.matSrc = GX_SRC_REG;
  }
  ShaderInfo info{};
  info.sampledTextures.set();
  info.sampledKColors.set();
  info.sampledColorChannels.set();
  info.loadsTevReg.set();
  info.usesPTTexMtx.set();
  info.usedIndTexMtxs.set();
  info.usesFog = info.usesZTexture = info.remapsDepth = info.lightingEnabled = true;
  info.lineMode = 1;
  const auto layout = build_uniform_layout(config, info);
  EXPECT_LE(layout.size * sizeof(Vec4<float>), size_t{MaxUniformSize});
  EXPECT_LE(layout.size, 256u); // offsets have a byte
  EXPECT_EQ(MaxUniformSize % 256, 0u); // the largest alignment of a block
}

TEST(DepthPlaneTest, RoundingIsNoArea) {
  const gfx::Viewport viewport{0.f, 0.f, 640.f, 480.f, 0.f, 1.f};
  // in a line, apart from the last bits, and with depths that aren't
  EXPECT_FALSE(triangle_depth_plane(
      {Vec4<float>{0.1f, 0.3f, -0.2f, 1.f}, {0.2f, 0.6f, -0.9f, 1.f}, {0.3f, 0.9f, -0.4f, 1.f}}, viewport));
  EXPECT_FALSE(triangle_depth_plane(
      {Vec4<float>{-0.7f, -0.1f, -0.2f, 1.f}, {0.1f, 0.3f, -0.9f, 1.f}, {0.5f, 0.5f, -0.4f, 1.f}}, viewport));
  // one ulp off the line, with the shortest edge opposite the first vertex
  constexpr float end = 0.5f + 0x1p-10f;
  const Vec4<float> a{0.f, 0.f, -0.5f, 1.f}, b{0.5f, 0.5f, -0.9f, 1.f}, c{end, end + 0x1p-24f, -0.4f, 1.f};
  EXPECT_FALSE(triangle_depth_plane({a, b, c}, viewport));
  EXPECT_FALSE(triangle_depth_plane({b, c, a}, viewport));
  EXPECT_FALSE(triangle_depth_plane({c, a, b}, viewport));
  // half a pixel, up close and far away
  for (const float w : {1.f, 10000.f}) {
    const auto plane = triangle_depth_plane({Vec4<float>{0.f, 0.f, -0.5f * w, w},
                                             {w / 320.f, 0.f, -0.5f * w, w},
                                             {0.f, w / 240.f, -0.5f * w, w}},
                                            viewport);
    ASSERT_TRUE(plane);
    EXPECT_NEAR((*plane)[2], 0.5f, 1e-3f);
  }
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

TEST(PipelineConfigTest, OnlyOddDepthNeedsTheShader) {
  auto& state = g_gxState;
  state = GXState{};
  state.depthCompare = true;
  state.depthFunc = GX_EQUAL;
  const auto config = [] {
    PipelineConfig config{};
    populate_pipeline_config(config, GX_TRIANGLES, GX_VTXFMT0);
    return config;
  };
  const auto plain = config();
  EXPECT_FALSE(plain.shaderConfig.remapsDepth);
  EXPECT_EQ(plain.shaderConfig.logicSource, 0u);

  state.clipDisabled = true;
  state.depthCompare = false;
  const auto unclipped = config();
  EXPECT_TRUE(unclipped.shaderConfig.clipDisabled);
  EXPECT_FALSE(unclipped.shaderConfig.remapsDepth);
  EXPECT_FALSE(unclipped.shaderConfig.writes_depth());
  EXPECT_EQ(uber_pipeline_config(unclipped).flags & (UberZTexture | UberDepth), 0u);
  state.fog.type = GX_FOG_ORTHO_LIN;
  EXPECT_TRUE(config().shaderConfig.remapsDepth);
  state.fog.type = GX_FOG_NONE;
  state.depthCompare = true;
  EXPECT_TRUE(config().shaderConfig.remapsDepth);
  state.dirty = 0;
  set_render_viewport({0.f, 0.f, 640.f, 480.f, 0.25f, 0.75f});
  EXPECT_EQ(state.dirty, DirtyUniform);
  state.clipDisabled = false;

  // rounding of a register is no odd range
  state.renderViewport.znear = -1.f / 16777215.f;
  state.renderViewport.zfar = 1.f + 1.f / 16777215.f;
  EXPECT_FALSE(config().shaderConfig.remapsDepth);
  for (const auto& [zNear, zFar] : {std::pair{1.f, 0.f}, std::pair{-0.5f, 1.f}, std::pair{0.f, 2.f}}) {
    state.renderViewport.znear = zNear;
    state.renderViewport.zfar = zFar;
    EXPECT_TRUE(config().shaderConfig.remapsDepth) << zNear << " to " << zFar;
  }
  state.depthCompare = false;
  EXPECT_FALSE(config().shaderConfig.remapsDepth); // nothing reads or writes the depth
  state.depthCompare = true;
  state.renderViewport.znear = 0.f;
  state.renderViewport.zfar = 1.f;

  // nothing to lie on yet
  state.coplanar.enabled = true;
  EXPECT_FALSE(config().shaderConfig.remapsDepth);
  EXPECT_EQ(config().depthFunc, GX_EQUAL);
  state.coplanar.known = true;
  EXPECT_TRUE(config().shaderConfig.remapsDepth);
  EXPECT_EQ(config().depthFunc, GX_LEQUAL);
  state.coplanar = {};
  const auto after = config();
  EXPECT_EQ(std::memcmp(&plain, &after, sizeof(plain)), 0);
  state = GXState{};
}

TEST(UberPipelineTest, LogicOpsThatDifferInTheShaderDontShareAPipeline) {
  auto config = pipeline_state({.flags = UberColor | UberAlpha});
  const auto copy = uber_pipeline_config(config);
  config.blendMode = GX_BM_LOGIC;
  config.blendOp = GX_LO_INVCOPY;
  EXPECT_EQ(uber_pipeline_config(config).flags, copy.flags | UberInverse);
  config.blendOp = GX_LO_SET;
  EXPECT_EQ(uber_pipeline_config(config).flags, copy.flags | UberOnes);
  config.blendOp = GX_LO_NAND;
  EXPECT_EQ(uber_pipeline_config(config).flags, copy.flags | UberInverse | UberInvertsDestination);
  config.colorUpdate = config.alphaUpdate = false;
  EXPECT_EQ(uber_pipeline_config(config).flags, 0u);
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
