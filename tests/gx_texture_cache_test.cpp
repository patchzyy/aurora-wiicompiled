#include "gx/texture.hpp"
#include "gfx/lru_cache.hpp"

#include <aurora/texture.hpp>
#include <aurora/gfx.h>
#include <gtest/gtest.h>
#include <xxhash.h>
#ifdef AURORA_XXHASH_DISPATCH
#define XXH_DISPATCH_DISABLE_REPLACE
#include <xxh_x86dispatch.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace aurora::gx::testing {
void reset_texture_stubs();
uint64_t texture_allocations();
uint64_t texture_writes();
const std::vector<const gfx::TextureRef*>& written_textures();
std::optional<uint64_t> uploaded_content(const gfx::TextureHandle& handle);
uint64_t palette_conversions();
uint64_t copy_allocations();
uint64_t texture_blits();
const std::vector<gfx::ClipRect>& blit_rects();
const std::vector<bool>& linear_blits();
void set_scaled_area(gfx::ClipRect area);
void set_guest_write_generation(uint64_t generation);
gfx::TextureHandle make_texture_handle(uint32_t width, uint32_t height, u32 format = GX_TF_RGBA8_PC);
void set_replacement(gfx::TextureHandle handle, uint64_t id = 1);
void set_source_replacement(aurora::texture::TextureSourceKey key, gfx::TextureHandle handle);
} // namespace aurora::gx::testing

namespace aurora::gx {
namespace {
GXTexObj_ make_texture(const void* data, u32 id, u32 format = GX_TF_RGBA8_PC, u32 width = 2, u32 height = 2) {
  GXTexObj_ obj{};
  obj.data = data;
  obj.mWidth = width;
  obj.mHeight = height;
  obj.mFormat = format;
  obj.texObjId = id;
  obj.texDataVersion = 1;
  return obj;
}

GXTlutObj_ make_tlut(const void* data, u32 id, u16 entries = 16) {
  GXTlutObj_ tlut{};
  tlut.data = data;
  tlut.format = GX_TL_RGB5A3;
  tlut.numEntries = entries;
  tlut.tlutObjId = id;
  tlut.tlutDataVersion = 1;
  return tlut;
}

GXState::CopyTextureRef copy_texture(const void* dest, u32 width, u32 height = 1, GXTexFmt format = GX_TF_RGBA8) {
  return texture::resolve_copy_texture({.dest = dest, .width = width, .height = height, .format = format});
}

class GxTextureCacheTest : public ::testing::Test {
protected:
  void SetUp() override {
    texture::shutdown();
    g_gxState = {};
    testing::reset_texture_stubs();
    texture::end_frame();
  }

  void TearDown() override { texture::shutdown(); }
};

TEST_F(GxTextureCacheTest, DynamicCopyBoundsKeepDestinationHistory) {
  int dest = 0;
  const auto first = copy_texture(&dest, 128, 136);
  EXPECT_EQ(first.consecutiveFrames, 0u);
  texture::end_frame();
  EXPECT_EQ(copy_texture(&dest, 120, 132).consecutiveFrames, 1u);
  EXPECT_EQ(copy_texture(&dest, 144, 132).consecutiveFrames, 1u);
  texture::end_frame();
  const auto again = copy_texture(&dest, 128, 136);
  EXPECT_EQ(again.consecutiveFrames, 2u);
  EXPECT_EQ(again.handle, first.handle);
  EXPECT_EQ(again.revision, first.revision + 1);
  texture::end_frame();
  EXPECT_EQ(copy_texture(&dest, 128, 136, GX_TF_I8).consecutiveFrames, 0u);
  for (int i = 0; i < 4; ++i) {
    texture::end_frame();
  }
  EXPECT_EQ(copy_texture(&dest, 120, 132, GX_TF_I8).consecutiveFrames, 0u);
}

TEST_F(GxTextureCacheTest, SharedDestinationsKeepFormatAndStrideHistory) {
  int dest = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(copy_texture(&dest, 64, 64, GX_TF_I8).consecutiveFrames, i);
    EXPECT_EQ(copy_texture(&dest, 64, 64, GX_TF_RGB565).consecutiveFrames, i);
    const auto partial = texture::resolve_copy_texture(
        {.dest = &dest, .width = 64, .height = 64, .format = GX_TF_RGB565, .stridePixels = 128});
    EXPECT_EQ(partial.consecutiveFrames, i);
    texture::end_frame();
  }
}

TEST_F(GxTextureCacheTest, TemporaryPatchesDoNotAgeAFuturePersistentCopy) {
  int dest = 0;
  const auto patch = [&](u32 width, u32 height, u32 stride) {
    return texture::resolve_copy_texture(
        {.dest = &dest, .width = width, .height = height, .format = GX_TF_RGBA8, .stridePixels = stride});
  };
  for (u32 frame = 0; frame < 8; ++frame) {
    const auto copy = patch(frame % 2 ? 326 : 324, 76 + 4 * frame, 328);
    EXPECT_EQ(copy.consecutiveFrames, 0u);
    EXPECT_EQ(copy_texture(&dest, 640, 480).consecutiveFrames, frame);
    EXPECT_EQ(copy_texture(&dest, 640, 480).consecutiveFrames, frame);
    texture::forget_patch_history(&dest, GX_TF_RGBA8, 328);
    if (frame == 4) evict_copy_texture(&dest);
    texture::end_frame();
  }
  EXPECT_EQ(patch(326, 100, 336).consecutiveFrames, 0u);
  EXPECT_EQ(patch(326, 100, 328).consecutiveFrames, 0u);
  texture::end_frame();
  EXPECT_EQ(patch(324, 76, 328).consecutiveFrames, 1u);
  clear_copy_texture_cache();
  EXPECT_EQ(patch(326, 100, 328).consecutiveFrames, 0u);
}

TEST_F(GxTextureCacheTest, ARecurringCopyCanLeaveTheViewBriefly) {
  int dest = 0;
  for (int i = 0; i < 16; ++i) {
    copy_texture(&dest, 72, 128 - 8 * i);
    texture::end_frame();
  }
  for (int i = 0; i < 10; ++i) {
    texture::end_frame();
  }
  EXPECT_EQ(copy_texture(&dest, 72, 8).consecutiveFrames, 16u);
  for (int i = 0; i < 10; ++i) {
    texture::end_frame();
  }
  EXPECT_EQ(copy_texture(&dest, 72, 4).consecutiveFrames, 17u);
  for (int i = 0; i < 60; ++i) {
    texture::end_frame();
  }
  EXPECT_EQ(copy_texture(&dest, 72, 16).consecutiveFrames, 0u);
}

TEST_F(GxTextureCacheTest, FixedSizeCopiesKeepTheShortHistoryWindow) {
  int dest = 0;
  for (int i = 0; i < 16; ++i) {
    copy_texture(&dest, 128, 128);
    texture::end_frame();
  }
  for (int i = 0; i < 3; ++i) {
    texture::end_frame();
  }
  EXPECT_EQ(copy_texture(&dest, 128, 128).consecutiveFrames, 0u);
}

TEST_F(GxTextureCacheTest, CalculatesTiledAndLinearMipSourceSizes) {
  EXPECT_EQ(texture::texture_source_size(GX_TF_I4, 8, 8, 1), 32);
  EXPECT_EQ(texture::texture_source_size(GX_TF_I4, 9, 9, 3), 192);
  EXPECT_EQ(texture::texture_source_size(GX_TF_RGBA8, 5, 5, 1), 256);
  EXPECT_EQ(texture::texture_source_size(GX_TF_RGBA8_PC, 5, 3, 3), 72);
  EXPECT_EQ(texture::texture_source_size(GX_TF_BC1_PC, 5, 5, 2), 40);
  EXPECT_EQ(texture::tlut_source_size(256), 512);
}

TEST_F(GxTextureCacheTest, ReusesIdenticalContentAtDifferentAddresses) {
  std::array<uint8_t, 16> first{};
  std::array<uint8_t, 16> second{};
  const auto firstHandle = texture::resolve_static_texture(make_texture(first.data(), 1));
  const auto secondHandle = texture::resolve_static_texture(make_texture(second.data(), 2));

  EXPECT_EQ(firstHandle, secondHandle);
  EXPECT_EQ(testing::texture_allocations(), 1);
  EXPECT_EQ(texture_stats().contentHits, 1);
}

TEST_F(GxTextureCacheTest, ObjectHitDoesNotHashAgain) {
  testing::set_guest_write_generation(0);
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  texture::resolve_static_texture(obj);
  const uint64_t hashedBytes = texture_stats().hashedBytes;

  texture::invalidate_sources();
  texture::resolve_static_texture(obj);

  EXPECT_EQ(texture_stats().hashedBytes, hashedBytes);
  EXPECT_EQ(texture_stats().objectHits, 1);
  EXPECT_EQ(testing::texture_allocations(), 1);
}

TEST_F(GxTextureCacheTest, UntrackedObjectDetectsChangedBytes) {
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto first = texture::resolve_static_texture(obj);

  pixels[7] = 1;
  texture::invalidate_sources();

  EXPECT_NE(texture::resolve_static_texture(obj), first);
  EXPECT_EQ(testing::texture_allocations(), 2);
}

TEST_F(GxTextureCacheTest, NewGenerationWithUnchangedPixelsReusesObject) {
  testing::set_guest_write_generation(0);
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto first = texture::resolve_static_texture(obj);
  const auto hashed = texture_stats().hashedBytes;
  const auto hits = texture_stats().objectHits;

  testing::set_guest_write_generation(1);
  texture::invalidate_sources();

  EXPECT_EQ(texture::resolve_static_texture(obj), first);
  EXPECT_GT(texture_stats().hashedBytes, hashed);
  EXPECT_EQ(texture_stats().objectHits, hits + 1);
  EXPECT_EQ(testing::texture_allocations(), 1);
}

TEST_F(GxTextureCacheTest, TrackedObjectDetectsChangedGeneration) {
  testing::set_guest_write_generation(0);
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto first = texture::resolve_static_texture(obj);

  pixels[7] = 1;
  testing::set_guest_write_generation(1);
  texture::invalidate_sources();

  EXPECT_NE(texture::resolve_static_texture(obj), first);
  EXPECT_EQ(testing::texture_allocations(), 2);
}

TEST_F(GxTextureCacheTest, ChangedContentAndMetadataMiss) {
  std::array<uint8_t, 16> first{};
  std::array<uint8_t, 16> second{};
  second[7] = 1;
  texture::resolve_static_texture(make_texture(first.data(), 1));
  texture::resolve_static_texture(make_texture(second.data(), 2));

  std::array<uint8_t, 32> wider{};
  texture::resolve_static_texture(make_texture(wider.data(), 3, GX_TF_RGBA8_PC, 4, 2));

  EXPECT_EQ(testing::texture_allocations(), 3);
  EXPECT_EQ(texture_stats().misses, 3);
}

TEST_F(GxTextureCacheTest, DestroyedObjectStillReusesContent) {
  std::array<uint8_t, 16> pixels{};
  auto obj = make_texture(pixels.data(), 1);
  obj.set_no_cache(true);

  const auto first = texture::resolve_static_texture(obj);
  const auto second = texture::resolve_static_texture(obj);

  EXPECT_EQ(first, second);
  EXPECT_EQ(testing::texture_allocations(), 1);
  EXPECT_EQ(texture_stats().contentHits, 1);
  EXPECT_EQ(texture_stats().objectHits, 0);
}

TEST_F(GxTextureCacheTest, PaletteContentIncludesTlutBytesAndMetadata) {
  std::array<uint8_t, 32> indicesA{};
  std::array<uint8_t, 32> indicesB{};
  std::array<uint8_t, 32> paletteA{};
  std::array<uint8_t, 32> paletteB{};
  auto objA = make_texture(indicesA.data(), 1, GX_TF_C4, 4, 4);
  auto objB = make_texture(indicesB.data(), 2, GX_TF_C4, 4, 4);
  auto tlutA = make_tlut(paletteA.data(), 1);
  auto tlutB = make_tlut(paletteB.data(), 2);

  const auto first = texture::resolve_static_palette_texture(objA, tlutA);
  const auto second = texture::resolve_static_palette_texture(objB, tlutB);
  EXPECT_EQ(first, second);
  EXPECT_EQ(testing::texture_allocations(), 1);

  paletteB[3] = 1;
  tlutB.tlutDataVersion = 2;
  const auto third = texture::resolve_static_palette_texture(objB, tlutB);
  EXPECT_NE(first, third);
  EXPECT_EQ(testing::texture_allocations(), 2);

  auto tlutC = make_tlut(paletteA.data(), 3);
  tlutC.format = GX_TL_RGB565;
  texture::resolve_static_palette_texture(make_texture(indicesA.data(), 3, GX_TF_C4, 4, 4), tlutC);
  EXPECT_EQ(testing::texture_allocations(), 3);
}

TEST_F(GxTextureCacheTest, StaticClearReresolvesBoundTextureButRetainsContent) {
  std::array<uint8_t, 16> pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  const auto first = g_gxState.textures[0].ref;

  clear_static_texture_cache();
  resolve_sampled_textures(info);

  EXPECT_EQ(g_gxState.textures[0].ref, first);
  EXPECT_EQ(testing::texture_allocations(), 1);
  EXPECT_EQ(texture_stats().contentHits, 1);
}

TEST_F(GxTextureCacheTest, ReplacementAppearsOnAlreadyBoundTexture) {
  std::array<uint8_t, 16> pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  const auto raw = g_gxState.textures[0].ref;

  const auto replacement = testing::make_texture_handle(8, 8);
  testing::set_replacement(replacement);
  clear_static_texture_cache();
  resolve_sampled_textures(info);

  EXPECT_NE(raw, replacement);
  EXPECT_EQ(g_gxState.textures[0].ref, replacement);
  EXPECT_EQ(texture_stats().replacementHits, 1);
}

TEST_F(GxTextureCacheTest, PendingReplacementPublishEvictsItsVanillaObjectEntry) {
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  testing::set_replacement({}, 77);
  const auto vanilla = texture::resolve_static_texture(obj);
  ASSERT_NE(vanilla, nullptr);

  const auto replacement = testing::make_texture_handle(8, 8);
  testing::set_replacement(replacement, 77);
  texture::invalidate_replacement(77);
  const auto resolved = texture::resolve_static_texture(obj);

  EXPECT_NE(vanilla, replacement);
  EXPECT_EQ(resolved, replacement);
  EXPECT_EQ(texture_stats().objectHits, 0);
}

TEST_F(GxTextureCacheTest, PendingReplacementPublishRebindsLoadedSlot) {
  std::array<uint8_t, 16> pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  testing::set_replacement({}, 91);
  resolve_sampled_textures(info);
  const auto vanilla = g_gxState.textures[0].ref;
  ASSERT_NE(vanilla, nullptr);

  const auto replacement = testing::make_texture_handle(8, 8);
  testing::set_replacement(replacement, 91);
  texture::invalidate_replacement(91);
  texture::invalidate_bindings();
  resolve_sampled_textures(info);

  EXPECT_NE(vanilla, replacement);
  EXPECT_EQ(g_gxState.textures[0].ref, replacement);
}

TEST_F(GxTextureCacheTest, SourceReplacementReusesContentHashPass) {
  std::array<uint8_t, 16> pixels{};
  pixels[4] = 7;
  const auto replacement = testing::make_texture_handle(8, 8);
  testing::set_source_replacement(
      {
          .textureHash = XXH64(pixels.data(), pixels.size(), 0),
          .width = 2,
          .height = 2,
          .format = GX_TF_RGBA8_PC,
          .hasTlut = false,
      },
      replacement);

  const auto resolved = texture::resolve_static_texture(make_texture(pixels.data(), 1));

  EXPECT_EQ(resolved, replacement);
  EXPECT_EQ(testing::texture_allocations(), 0);
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
  EXPECT_EQ(texture_stats().replacementHits, 1);
}

TEST_F(GxTextureCacheTest, TlutRefreshInvalidatesBoundPaletteTexture) {
  std::array<uint8_t, 32> indices{};
  std::array<uint8_t, 32> palette{};
  g_gxState.loadedTextures[0] = make_texture(indices.data(), 1, GX_TF_C4, 4, 4);
  g_gxState.loadedTextures[0].tlut = GX_TLUT0;
  g_gxState.loadedTluts[0] = make_tlut(palette.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  const auto first = g_gxState.textures[0].ref;

  palette[1] = 1;
  ++g_gxState.loadedTluts[0].tlutDataVersion;
  texture::invalidate_bindings();
  resolve_sampled_textures(info);

  EXPECT_NE(g_gxState.textures[0].ref, first);
  EXPECT_EQ(testing::texture_allocations(), 2);
}

TEST_F(GxTextureCacheTest, CopyRevisionRequeuesDynamicPaletteConversion) {
  std::array<uint8_t, 32> palette{};
  copy_texture(palette.data(), 4, 4, GX_TF_I8);
  g_gxState.loadedTextures[0] = make_texture(palette.data(), 1, GX_TF_C8, 4, 4);
  g_gxState.loadedTextures[0].tlut = GX_TLUT0;
  g_gxState.loadedTluts[0] = make_tlut(palette.data(), 1, 256);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  EXPECT_EQ(testing::palette_conversions(), 1);

  copy_texture(palette.data(), 4, 4, GX_TF_I8);
  resolve_sampled_textures(info);

  EXPECT_EQ(testing::palette_conversions(), 2);
}

TEST_F(GxTextureCacheTest, PaddedCopiesPreserveScaledPixelsAndUntouchedColumns) {
  std::vector<u8> pixels(328 * 100 * 4);
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1, GX_TF_RGBA8, 328, 100);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  const auto patch = [&](u32 width, u32 physical) {
    texture::resolve_copy_texture({.dest = pixels.data(), .width = physical, .height = 400,
                                   .format = GX_TF_RGBA8, .stridePixels = 328});
    auto& current = g_gxState.copyTextures.at(pixels.data());
    current.width = width;
    current.height = 100;
    resolve_sampled_textures(info);
    return g_gxState.textures[0].ref;
  };
  testing::set_scaled_area({0, 0, 1924, 400});
  const auto first = patch(326, 1913);
  ASSERT_TRUE(first);
  EXPECT_EQ(first->size.width, 1924u);
  EXPECT_EQ(first->size.height, 400u);
  const auto& blits = testing::blit_rects();
  ASSERT_EQ(blits.size(), 2u);
  EXPECT_EQ(blits[0], gfx::ClipRect{});
  EXPECT_EQ(blits[1], (gfx::ClipRect{0, 0, 1912, 400}));
  texture::invalidate_bindings();
  resolve_sampled_textures(info);
  EXPECT_EQ(blits.size(), 2u);

  texture::end_frame();
  copy_texture(pixels.data(), 3755, 1920);
  EXPECT_EQ(patch(324, 1901), first);
  ASSERT_EQ(blits.size(), 4u);
  EXPECT_EQ(blits[2], gfx::ClipRect{});
  EXPECT_EQ(blits[3], (gfx::ClipRect{0, 0, 1901, 400}));
  testing::set_scaled_area({});
  const auto small = patch(324, 324);
  EXPECT_NE(small, first);
  EXPECT_EQ(small->size.width, 328u);
  EXPECT_EQ(blits.back(), (gfx::ClipRect{0, 0, 324, 100}));

  // scaling follows the filter that the game draws the picture with
  EXPECT_EQ(std::ranges::count(testing::linear_blits(), true), 0);
  const auto count = blits.size();
  g_gxState.loadedTextures[0].mode0 |= 1u << 4;
  texture::invalidate_bindings();
  resolve_sampled_textures(info);
  EXPECT_EQ(testing::linear_blits().size(), count + 2);
  EXPECT_EQ(std::ranges::count(testing::linear_blits(), true), 2);
}

TEST_F(GxTextureCacheTest, AdjacentPatchesUseNativeTileOffsetsAndShareScaledEdges) {
  std::array<u8, 12 * 8 * 4> pixels{};
  ShaderInfo info{};
  info.sampledTextures.set(0);
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1, GX_TF_RGBA8, 12, 8);
  testing::set_scaled_area({0, 0, 70, 32});
  for (auto tile : {3, 4, 5}) {
    auto* dest = pixels.data() + tile * 64;
    texture::resolve_copy_texture({.dest = dest, .width = 23, .height = 16, .format = GX_TF_RGBA8, .stridePixels = 12});
    auto& current = g_gxState.copyTextures.at(dest);
    current.width = current.height = 4;
  }
  resolve_sampled_textures(info);
  EXPECT_EQ(testing::blit_rects(), (std::vector<gfx::ClipRect>{{}, {0, 16, 23, 16}, {23, 16, 24, 16}, {47, 16, 23, 16}}));
  const auto original = g_gxState.textures[0].ref;
  evict_copy_texture(pixels.data() + 4 * 64);
  resolve_sampled_textures(info);
  EXPECT_NE(g_gxState.textures[0].ref, original);
  EXPECT_EQ(testing::blit_rects().size(), 7u);
}

TEST_F(GxTextureCacheTest, SeparateBlurDrawsAndTheirAdditiveUpsampleUseLogicalTexels) {
  std::array<u8, 4> destination{};
  ShaderInfo info{};
  info.sampledTextures.set(0);
  auto& state = g_gxState;
  state.numTevStages = 1;
  state.projType = GX_ORTHOGRAPHIC;
  state.blendMode = GX_BM_BLEND;
  auto& obj = state.loadedTextures[0];
  obj = make_texture(destination.data(), 1, GX_TF_RGBA8, 80, 60);
  const gfx::ClipRect area{160, 0, 80, 60};
  const auto copy = [&] {
    auto result = copy_texture(destination.data(), 469, 240);
    auto& current = state.copyTextures.at(destination.data());
    current.width = 80;
    current.height = 60;
    current.sourceRect = area;
    return result.handle;
  };
  const auto draw = [&] {
    resolve_sampled_textures(info, texture::copy_pass(GX_QUADS, 4));
    return state.textures[0].ref;
  };
  const auto full = copy();
  state.logicalScissor = {0, 0, 80, 60};
  EXPECT_EQ(draw(), full);
  state.logicalScissor = area;
  state.projType = GX_PERSPECTIVE;
  EXPECT_EQ(draw(), full);
  state.projType = GX_ORTHOGRAPHIC;
  const auto level = draw();
  ASSERT_NE(level, full);
  EXPECT_EQ(level->size.width, 80u);
  EXPECT_EQ(level->size.height, 60u);
  const auto steps = testing::texture_blits();
  EXPECT_GT(steps, 0u);
  EXPECT_EQ(draw(), level);
  EXPECT_EQ(testing::texture_blits(), steps);
  copy();
  EXPECT_EQ(draw(), level);
  EXPECT_EQ(testing::texture_blits(), 2 * steps);
  copy();
  copy();
  state.logicalScissor = {0, 0, 160, 120};
  obj.mode0 = (1u << 4) | (4u << 5);
  state.blendFacSrc = GX_BL_ONE;
  state.blendFacDst = GX_BL_ONE;
  EXPECT_EQ(draw(), level);
  EXPECT_EQ(testing::texture_blits(), 3 * steps);
  EXPECT_EQ(state.textures[0].texObj.mag_filter(), GX_LINEAR);
  obj.mode0 = 0;
  state.logicalScissor = area;
  state.blendFacSrc = GX_BL_SRCALPHA;
  state.blendFacDst = GX_BL_INVSRCALPHA;
  EXPECT_EQ(draw(), level);
  EXPECT_EQ(state.textures[0].texObj.mag_filter(), GX_NEAR);
  state.logicalScissor = {0, 0, 160, 120};
  obj.mode0 = (1u << 4) | (4u << 5);
  state.blendFacDst = GX_BL_ONE;
  EXPECT_EQ(draw(), level);
  EXPECT_EQ(state.textures[0].texObj.mag_filter(), GX_LINEAR);
  state.blendMode = GX_BM_NONE;
  EXPECT_EQ(draw(), full);
  texture::end_frame();
  state.blendMode = GX_BM_BLEND;
  EXPECT_EQ(draw(), full);
}

TEST_F(GxTextureCacheTest, BlursReadACopyAtTheSizeTheGameAskedFor) {
  std::array<uint8_t, 16> destination{};
  // drawn at 8x, or a little wider for 16:9
  for (const auto [width, height, steps] : {std::array{640u, 456u, 3u}, std::array{939u, 456u, 4u}}) {
    const auto copy = [&] {
      const auto result = copy_texture(destination.data(), width, height);
      auto& current = g_gxState.copyTextures[destination.data()];
      current.width = 80;
      current.height = 57;
      return result.handle;
    };
    const auto large = copy();
    g_gxState.loadedTextures[0] = make_texture(destination.data(), 1, GX_TF_RGB565, 80, 57);
    ShaderInfo info{};
    info.sampledTextures.set(0);
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref, large);

    const auto blits = testing::texture_blits();
    info.blurredTextures.set(0);
    resolve_sampled_textures(info);
    const auto small = g_gxState.textures[0].ref;
    EXPECT_EQ(small->size.width, 80u);
    EXPECT_EQ(small->size.height, 57u);
    resolve_sampled_textures(info);
    EXPECT_EQ(testing::texture_blits(), blits + steps);
    // a new picture in the same texture
    copy();
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref, small);
    EXPECT_EQ(testing::texture_blits(), blits + 2 * steps);
    // the same picture bound again
    texture::invalidate_bindings();
    resolve_sampled_textures(info);
    EXPECT_EQ(testing::texture_blits(), blits + 2 * steps);
    // another size that shares the texture
    g_gxState.copyTextures[destination.data()].height = 60;
    texture::invalidate_bindings();
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref->size.height, 60u);
    // the whole picture stays sharp
    g_gxState.copyTextures[destination.data()].width = 640;
    texture::invalidate_bindings();
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref, large);

    info.blurredTextures.reset(0);
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref, large);
  }
}

TEST_F(GxTextureCacheTest, RetiredCopyTextureServesTheNextCopyOfItsShape) {
  std::array<uint8_t, 3> destinations{};
  const auto first = copy_texture(&destinations[0], 4, 4);
  evict_copy_texture(&destinations[0]);
  EXPECT_FALSE(g_gxState.copyTextures.contains(&destinations[0]));
  EXPECT_EQ(texture_stats().copyCacheEntries, 1);

  EXPECT_NE(copy_texture(&destinations[1], 4, 8).handle, first.handle);
  EXPECT_NE(copy_texture(&destinations[1], 4, 4, GX_TF_RGB565).handle, first.handle);
  const auto reused = copy_texture(&destinations[1], 4, 4);
  EXPECT_EQ(reused.handle, first.handle);
  EXPECT_GT(reused.revision, first.revision);
  EXPECT_EQ(reused.key.dest, &destinations[1]);
  EXPECT_EQ(reused.consecutiveFrames, 0u);
  // it only goes to one of them
  EXPECT_NE(copy_texture(&destinations[2], 4, 4).handle, first.handle);

  evict_copy_texture(&destinations[1]);
  evict_copy_texture(&destinations[2]);
  for (uint64_t frame = 0; frame <= 2 * gfx::RenderTextureCacheLimits.idleFrames.value(); ++frame) {
    texture::end_frame();
  }
  EXPECT_EQ(texture_stats().copyCacheEntries, 0);
}

TEST_F(GxTextureCacheTest, CopyRetiredEveryFrameStillRecurs) {
  uint8_t destination{};
  for (uint32_t frame = 0; frame < 4; ++frame) {
    EXPECT_EQ(copy_texture(&destination, 4, 4).consecutiveFrames, frame);
    evict_copy_texture(&destination);
    texture::end_frame();
  }
  for (uint32_t frame = 0; frame < 4; ++frame) texture::end_frame();
  EXPECT_EQ(copy_texture(&destination, 4, 4).consecutiveFrames, 0);
}

TEST_F(GxTextureCacheTest, RetiredScratchBufferKeepsEachFormatAndStrideHistory) {
  uint8_t destination{};
  for (uint32_t frame = 0; frame < 5; ++frame) {
    EXPECT_EQ(copy_texture(&destination, 4, 4, GX_TF_I8).consecutiveFrames, frame);
    EXPECT_EQ(copy_texture(&destination, 4, 4, GX_TF_RGB565).consecutiveFrames, frame);
    const auto partial = texture::resolve_copy_texture(
        {.dest = &destination, .width = 4, .height = 4, .format = GX_TF_RGB565, .stridePixels = 8});
    EXPECT_EQ(partial.consecutiveFrames, frame);
    evict_copy_texture(&destination);
    texture::end_frame();
  }
}

TEST_F(GxTextureCacheTest, CopyRecreationAtSameDestinationRebindsHandle) {
  std::array<uint8_t, 16> destination{};
  const auto first = copy_texture(destination.data(), 2, 2).handle;
  g_gxState.loadedTextures[0] = make_texture(destination.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, first);

  evict_copy_texture(destination.data());
  resolve_sampled_textures(info);
  EXPECT_NE(g_gxState.textures[0].ref, first);
  const auto second = copy_texture(destination.data(), 2, 2).handle;
  resolve_sampled_textures(info);

  EXPECT_EQ(g_gxState.textures[0].ref, second);
}

TEST_F(GxTextureCacheTest, CopyCacheReusesAlternatingSizesAcrossFrames) {
  uint8_t destination{};
  const auto quarter = copy_texture(&destination, 160, 120);
  const auto eighth = copy_texture(&destination, 80, 60);
  for (uint64_t frame = 0; frame < 4 * gfx::RenderTextureCacheLimits.idleFrames.value(); ++frame) {
    const auto repeatedQuarter = copy_texture(&destination, 160, 120);
    EXPECT_EQ(repeatedQuarter.handle, quarter.handle);
    EXPECT_GT(repeatedQuarter.revision, quarter.revision);
    EXPECT_EQ(copy_texture(&destination, 80, 60).handle, eighth.handle);
    EXPECT_EQ(copy_texture(&destination, 160, 120).handle, quarter.handle);
    texture::end_frame();
  }
  EXPECT_EQ(testing::copy_allocations(), 2);
  EXPECT_EQ(texture_stats().copyCacheBytes, 80 * 60 * 4);
  EXPECT_EQ(texture_stats().copyCacheEntries, 1);
  EXPECT_EQ(texture_stats().currentCopyBytes, 160 * 120 * 4);
}

TEST_F(GxTextureCacheTest, CopyCacheKeysIncludeBothDimensionsFormatAndDestination) {
  std::array<uint8_t, 2> destinations{};
  const auto base = copy_texture(&destinations[0], 8, 8, GX_TF_I4);
  const auto wide = copy_texture(&destinations[0], 16, 8, GX_TF_I4);
  const auto tall = copy_texture(&destinations[0], 8, 16, GX_TF_I4);
  const auto format = copy_texture(&destinations[0], 8, 8, GX_TF_I8);
  const auto other = copy_texture(&destinations[1], 8, 8, GX_TF_I4);
  EXPECT_NE(base.handle, wide.handle);
  EXPECT_NE(base.handle, tall.handle);
  EXPECT_NE(base.handle, format.handle);
  EXPECT_NE(base.handle, other.handle);
  EXPECT_EQ(copy_texture(&destinations[0], 8, 8, GX_TF_I4).handle, base.handle);
  EXPECT_EQ(testing::copy_allocations(), 5);
  // I4 copy textures occupy RGBA8 GPU storage, not the tiled source's 4 bits/pixel.
  EXPECT_EQ(texture_stats().copyCacheBytes, (16 * 8 + 8 * 16 + 8 * 8) * 4);
  EXPECT_EQ(texture_stats().currentCopyBytes, 2 * 8 * 8 * 4);
}

TEST_F(GxTextureCacheTest, CopyCacheBudgetUsesLruOrderWithinOneFrame) {
  texture::set_copy_cache_budget(80);
  uint8_t destination{};
  const std::weak_ptr<gfx::TextureRef> a = copy_texture(&destination, 4).handle; // 16 bytes
  const std::weak_ptr<gfx::TextureRef> b = copy_texture(&destination, 8).handle; // 32 bytes
  copy_texture(&destination, 4); // Refresh A after B, without advancing the frame.
  const std::weak_ptr<gfx::TextureRef> c = copy_texture(&destination, 12).handle; // 48 bytes
  copy_texture(&destination, 16);

  EXPECT_FALSE(a.expired());
  EXPECT_TRUE(b.expired());
  EXPECT_FALSE(c.expired());
  EXPECT_EQ(texture_stats().copyCacheBytes, 64);
  EXPECT_EQ(texture_stats().copyCacheEntries, 2);
  EXPECT_EQ(texture_stats().copyCacheEvictions, 1);
  EXPECT_EQ(testing::copy_allocations(), 4);
  EXPECT_EQ(copy_texture(&destination, 4).handle, a.lock());
}

TEST_F(GxTextureCacheTest, CopyCacheBudgetIsSharedAcrossDestinations) {
  texture::set_copy_cache_budget(64);
  std::array<uint8_t, 2> destinations{};
  const std::weak_ptr<gfx::TextureRef> a = copy_texture(&destinations[0], 16).handle;
  copy_texture(&destinations[0], 8);
  const std::weak_ptr<gfx::TextureRef> b = copy_texture(&destinations[1], 16).handle;
  copy_texture(&destinations[1], 8);
  EXPECT_TRUE(a.expired());
  EXPECT_FALSE(b.expired());
  EXPECT_EQ(texture_stats().copyCacheBytes, 64);
  EXPECT_EQ(texture_stats().currentCopyBytes, 64);
  EXPECT_EQ(g_gxState.copyTextures.size(), 2);
}

TEST_F(GxTextureCacheTest, CopyCacheHitAlsoTrimsNewlySupersededLargeCopy) {
  texture::set_copy_cache_budget(32);
  uint8_t destination{};
  const auto small = copy_texture(&destination, 4);
  const std::weak_ptr<gfx::TextureRef> large = copy_texture(&destination, 64).handle;
  EXPECT_EQ(texture_stats().copyCacheBytes, 16);
  EXPECT_EQ(copy_texture(&destination, 4).handle, small.handle);
  EXPECT_TRUE(large.expired());
  EXPECT_EQ(texture_stats().copyCacheBytes, 0);
  EXPECT_EQ(testing::copy_allocations(), 2);
}

TEST_F(GxTextureCacheTest, CopyCacheSweepExpiresVariantsButPreservesCurrentContents) {
  std::array<uint8_t, 2> destinations{};
  // Keep an older current copy ahead of an expired variant in LRU order.
  const std::weak_ptr<gfx::TextureRef> persistent = copy_texture(&destinations[0], 16).handle;
  const std::weak_ptr<gfx::TextureRef> obsolete = copy_texture(&destinations[1], 8).handle;
  const std::weak_ptr<gfx::TextureRef> current = copy_texture(&destinations[1], 4).handle;
  // SetUp starts at frame 1. Frame 32 is a sweep, but these entries are only 31 frames old.
  for (uint64_t i = 1; i < gfx::RenderTextureCacheLimits.idleFrames.value(); ++i) {
    texture::end_frame();
  }
  EXPECT_FALSE(obsolete.expired());
  for (uint64_t i = 1; i < gfx::RenderTextureCacheLimits.sweepFrames; ++i) {
    texture::end_frame();
  }
  EXPECT_FALSE(obsolete.expired());
  texture::end_frame(); // Frame 48: first eligible sweep.
  EXPECT_TRUE(obsolete.expired());
  EXPECT_FALSE(persistent.expired());
  EXPECT_FALSE(current.expired());
  EXPECT_EQ(texture_stats().copyCacheBytes, 0);
  EXPECT_EQ(texture_stats().copyCacheEntries, 0);
  EXPECT_EQ(texture_stats().currentCopyBytes, 80);
  EXPECT_EQ(copy_texture(&destinations[1], 4).handle, current.lock());
}

TEST_F(GxTextureCacheTest, CopyCacheCanDisableReuseWithoutDiscardingCurrentCopies) {
  texture::set_copy_cache_budget(0);
  uint8_t destination{};
  const std::weak_ptr<gfx::TextureRef> large = copy_texture(&destination, 4096, 4096).handle;
  EXPECT_FALSE(large.expired());
  EXPECT_EQ(copy_texture(&destination, 4096, 4096).handle, large.lock());
  for (uint64_t i = 0; i < 2 * gfx::RenderTextureCacheLimits.idleFrames.value(); ++i) {
    texture::end_frame();
  }
  EXPECT_FALSE(large.expired());
  copy_texture(&destination, 4);
  EXPECT_TRUE(large.expired());
  EXPECT_EQ(texture_stats().copyCacheBytes, 0);
  EXPECT_EQ(testing::copy_allocations(), 2);
}

TEST_F(GxTextureCacheTest, CopyCacheBoundsContinuousParticleSizeChurn) {
  uint8_t destination{};
  std::vector<std::weak_ptr<gfx::TextureRef>> copies;
  for (uint32_t width = 256; width < 2048; ++width) {
    copies.push_back(copy_texture(&destination, width, 1024, GX_TF_RGB565).handle);
    EXPECT_LE(texture_stats().copyCacheBytes, gfx::RenderTextureCacheLimits.bytes);
  }
  EXPECT_TRUE(copies.front().expired());
  EXPECT_FALSE(copies.back().expired());
  EXPECT_LT(texture_stats().copyCacheEntries, 16);
  EXPECT_GT(texture_stats().copyCacheEvictions, 0);
}

TEST_F(GxTextureCacheTest, CopyCacheEvictionRetainsOutstandingOwners) {
  uint8_t destination{};
  auto recordedCopy = copy_texture(&destination, 8);
  const std::weak_ptr<gfx::TextureRef> old = recordedCopy.handle;
  copy_texture(&destination, 4);
  texture::set_copy_cache_budget(0);
  EXPECT_EQ(texture_stats().copyCacheBytes, 0);
  EXPECT_FALSE(old.expired());
  // Render passes retain TextureHandles in the same way until their work is retired.
  recordedCopy.handle.reset();
  EXPECT_TRUE(old.expired());
}

TEST_F(GxTextureCacheTest, CopyCacheEvictionRetiresDependentPaletteConversions) {
  uint8_t destination{};
  std::array<uint8_t, 512> palette{};
  copy_texture(&destination, 8, 8, GX_TF_I8);
  g_gxState.loadedTextures[0] = make_texture(&destination, 1, GX_TF_C8, 8, 8);
  g_gxState.loadedTluts[0] = make_tlut(palette.data(), 1, 256);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  const std::weak_ptr<gfx::TextureRef> converted = g_gxState.textures[0].ref;
  g_gxState.textures[0].reset();

  texture::set_copy_cache_budget(0);
  EXPECT_FALSE(converted.expired()); // Its source is still the current copy.
  copy_texture(&destination, 16, 8, GX_TF_I8);
  EXPECT_TRUE(converted.expired());
  resolve_sampled_textures(info);
  EXPECT_EQ(testing::palette_conversions(), 2);
}

TEST_F(GxTextureCacheTest, DestroyCopyRetiresEveryVariantAndOnlyThatDestination) {
  std::array<uint8_t, 2> destinations{};
  copy_texture(&destinations[0], 4);
  copy_texture(&destinations[0], 8);
  const std::weak_ptr<gfx::TextureRef> c = copy_texture(&destinations[1], 4).handle;
  const std::weak_ptr<gfx::TextureRef> d = copy_texture(&destinations[1], 8).handle;
  evict_copy_texture(&destinations[0]);
  evict_copy_texture(&destinations[0]); // Repeated retirement must not corrupt accounting.
  EXPECT_FALSE(c.expired());
  EXPECT_FALSE(d.expired());
  EXPECT_FALSE(g_gxState.copyTextures.contains(&destinations[0]));
  EXPECT_EQ(texture_stats().copyCacheBytes, 64);
  EXPECT_EQ(texture_stats().copyCacheEntries, 3);
  EXPECT_EQ(texture_stats().currentCopyBytes, 32);
  EXPECT_EQ(copy_texture(&destinations[1], 4).handle, c.lock());
}

TEST_F(GxTextureCacheTest, CopyCacheClearAndShutdownResetOwnershipAndAccounting) {
  uint8_t destination{};
  for (bool shutdown : {false, true}) {
    const std::weak_ptr<gfx::TextureRef> a = copy_texture(&destination, 4).handle;
    const std::weak_ptr<gfx::TextureRef> b = copy_texture(&destination, 8).handle;
    if (shutdown) {
      texture::shutdown();
    } else {
      clear_copy_texture_cache();
    }
    EXPECT_TRUE(a.expired());
    EXPECT_TRUE(b.expired());
    EXPECT_TRUE(g_gxState.copyTextures.empty());
    EXPECT_EQ(texture_stats().copyCacheBytes, 0);
    EXPECT_EQ(texture_stats().copyCacheEntries, 0);
    EXPECT_EQ(texture_stats().currentCopyBytes, 0);
  }
  copy_texture(&destination, 4);
  copy_texture(&destination, 8);
  EXPECT_EQ(texture_stats().copyCacheBytes, 16);
  EXPECT_EQ(texture_stats().currentCopyBytes, 32);
}

TEST_F(GxTextureCacheTest, ShutdownForgetsTheLastShownPicture) {
  g_gxState.shownDisplayCopy = testing::make_texture_handle(640, 480);
  texture::shutdown();
  EXPECT_FALSE(g_gxState.shownDisplayCopy);
}

TEST_F(GxTextureCacheTest, ObjectAgingKeepsContentEntry) {
  std::array<uint8_t, 16> pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto first = texture::resolve_static_texture(obj);
  for (uint64_t i = 0; i <= texture::ObjectCacheIdleFrames; ++i) {
    texture::end_frame();
  }

  const auto second = texture::resolve_static_texture(obj);

  EXPECT_EQ(first, second);
  EXPECT_EQ(testing::texture_allocations(), 1);
  EXPECT_EQ(texture_stats().contentHits, 1);
  EXPECT_EQ(texture_stats().objectHits, 0);
}

TEST_F(GxTextureCacheTest, BoundObjectIsNotAgedOut) {
  testing::set_guest_write_generation(0);
  std::array<uint8_t, 16> pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);

  for (uint64_t i = 0; i <= texture::ObjectCacheIdleFrames; ++i) {
    texture::end_frame();
    resolve_sampled_textures(info);
  }
  texture::invalidate_bindings();
  resolve_sampled_textures(info);

  EXPECT_EQ(testing::texture_allocations(), 1);
  EXPECT_EQ(texture_stats().hashedBytes, 0);
  EXPECT_EQ(texture_stats().objectHits, 1);
}

TEST_F(GxTextureCacheTest, ContentCacheEvictsLeastRecentlyUsedEntry) {
  texture::set_content_cache_budget_for_testing(128);
  std::array<uint8_t, 64> a{};
  std::array<uint8_t, 64> b{};
  std::array<uint8_t, 64> c{};
  b[0] = 1;
  c[0] = 2;
  texture::resolve_static_texture(make_texture(a.data(), 1, GX_TF_RGBA8_PC, 4, 4));
  texture::resolve_static_texture(make_texture(b.data(), 2, GX_TF_RGBA8_PC, 4, 4));
  texture::resolve_static_texture(make_texture(a.data(), 3, GX_TF_RGBA8_PC, 4, 4));
  texture::resolve_static_texture(make_texture(c.data(), 4, GX_TF_RGBA8_PC, 4, 4));
  texture::resolve_static_texture(make_texture(b.data(), 5, GX_TF_RGBA8_PC, 4, 4));

  EXPECT_EQ(testing::texture_allocations(), 4);
  EXPECT_EQ(texture_stats().evictions, 2);
  EXPECT_EQ(texture_stats().contentCacheBytes, 128);
  EXPECT_EQ(texture_stats().contentCacheEntries, 2);
}

TEST_F(GxTextureCacheTest, OversizedEntryIsReturnedButNotRetained) {
  texture::set_content_cache_budget_for_testing(32);
  std::array<uint8_t, 64> pixels{};
  auto obj = make_texture(pixels.data(), 1, GX_TF_RGBA8_PC, 4, 4);
  obj.set_no_cache(true);

  EXPECT_NE(texture::resolve_static_texture(obj), nullptr);
  EXPECT_NE(texture::resolve_static_texture(obj), nullptr);

  EXPECT_EQ(testing::texture_allocations(), 2);
  EXPECT_EQ(texture_stats().contentCacheEntries, 0);
  EXPECT_EQ(texture_stats().evictions, 0);
}

TEST_F(GxTextureCacheTest, ContentEvictionPreservesObjectAndRecordedOwners) {
  std::array<uint8_t, 64> pixels{};
  const auto obj = make_texture(pixels.data(), 1, GX_TF_RGBA8_PC, 4, 4);
  auto recorded = texture::resolve_static_texture(obj);
  const std::weak_ptr<gfx::TextureRef> resource = recorded;

  texture::set_content_cache_budget_for_testing(0);
  EXPECT_EQ(texture_stats().contentCacheBytes, 0);
  EXPECT_EQ(texture_stats().contentCacheEntries, 0);
  EXPECT_EQ(texture::resolve_static_texture(obj), recorded);
  EXPECT_EQ(testing::texture_allocations(), 1);

  evict_texture_object(obj.texObjId);
  EXPECT_FALSE(resource.expired());
  recorded.reset();
  EXPECT_TRUE(resource.expired());
}

TEST_F(GxTextureCacheTest, ShutdownRestoresContentCacheBudgetAndAccounting) {
  std::array<uint8_t, 64> pixels{};
  const auto obj = make_texture(pixels.data(), 1, GX_TF_RGBA8_PC, 4, 4);
  texture::resolve_static_texture(obj);
  texture::set_content_cache_budget_for_testing(0);
  texture::shutdown();
  EXPECT_EQ(texture_stats().contentCacheBytes, 0);
  EXPECT_EQ(texture_stats().contentCacheEntries, 0);
  EXPECT_EQ(texture_stats().evictions, 0);

  texture::resolve_static_texture(obj);
  EXPECT_EQ(texture_stats().contentCacheBytes, 64);
  EXPECT_EQ(texture_stats().contentCacheEntries, 1);
}

using Pixels = std::array<uint8_t, 16>;

uint64_t digest_of(const Pixels& pixels) { return XXH64(pixels.data(), pixels.size(), 0); }

// A decoder rewriting the source followed by GXInvalidateTexAll.
void rewrite(Pixels& pixels, uint8_t value) {
  pixels[0] = value;
  texture::invalidate_sources();
}

// First sighting plus two content changes on consecutive frames: the third resolve promotes the source.
gfx::TextureHandle promote(Pixels& pixels, const GXTexObj_& obj) {
  gfx::TextureHandle handle;
  for (const uint8_t value : {1, 2, 3}) {
    rewrite(pixels, value);
    handle = texture::resolve_static_texture(obj);
    texture::end_frame();
  }
  return handle;
}

bool was_written(const gfx::TextureHandle& handle) {
  const auto& written = testing::written_textures();
  return std::find(written.begin(), written.end(), handle.get()) != written.end();
}

TEST_F(GxTextureCacheTest, RepeatedlyChangingSourceIsPromotedAndUpdatedInPlace) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  std::vector<gfx::TextureHandle> beforePromotion;
  for (const uint8_t value : {1, 2}) {
    rewrite(pixels, value);
    beforePromotion.push_back(texture::resolve_static_texture(obj));
    texture::end_frame();
  }
  EXPECT_EQ(testing::texture_allocations(), 2);
  EXPECT_EQ(texture_stats().contentCacheEntries, 2);

  rewrite(pixels, 3);
  const auto streaming = texture::resolve_static_texture(obj);
  texture::end_frame();
  EXPECT_EQ(testing::texture_allocations(), 3);
  // The streaming texture is private to its source, never shared through the content cache.
  EXPECT_EQ(texture_stats().contentCacheEntries, 2);
  EXPECT_EQ(testing::texture_writes(), 0);

  for (uint8_t value = 4; value < 20; ++value) {
    rewrite(pixels, value);
    EXPECT_EQ(texture::resolve_static_texture(obj), streaming);
    EXPECT_EQ(texture_stats().streamingUpdates, 1);
    EXPECT_EQ(testing::uploaded_content(streaming), digest_of(pixels));
    texture::end_frame();
  }
  EXPECT_EQ(testing::texture_allocations(), 3);
  EXPECT_EQ(testing::texture_writes(), 16);
  EXPECT_EQ(streaming->contentVersion, 16);
  for (const auto& handle : beforePromotion) {
    EXPECT_FALSE(was_written(handle));
  }
}

class StreamingI8Test : public GxTextureCacheTest {
protected:
  std::array<uint8_t, 32> pixels{};
  GXTexObj_ obj = make_texture(pixels.data(), 1, GX_TF_I8, 8, 4);
  gfx::TextureHandle stream;

  void update(uint8_t value) {
    pixels[0] = value;
    testing::set_guest_write_generation(value);
    texture::invalidate_sources();
  }

  void SetUp() override {
    GxTextureCacheTest::SetUp();
    for (uint8_t value : {1, 2, 3}) {
      update(value);
      stream = texture::resolve_static_texture(obj);
      texture::end_frame();
    }
    update(4);
  }
};

TEST_F(StreamingI8Test, TrackedUpdatesSkipHashAndRespectEarlierDraws) {
  g_gxState.loadedTextures[0] = obj;
  ShaderInfo info{};
  info.sampledTextures.set(0);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, stream);
  const auto content = XXH64(pixels.data(), pixels.size(), 0);
  EXPECT_EQ(testing::uploaded_content(stream), content);
  ++obj.texObjId;
  EXPECT_EQ(texture::resolve_static_texture(obj), stream);
  EXPECT_EQ(texture_stats().hashedBytes, 0u);
  EXPECT_EQ(testing::texture_writes(), 1u);

  update(5);
  resolve_sampled_textures(info);
  EXPECT_NE(g_gxState.textures[0].ref, stream);
  EXPECT_EQ(testing::uploaded_content(stream), content);
  EXPECT_EQ(testing::uploaded_content(g_gxState.textures[0].ref), XXH64(pixels.data(), pixels.size(), 0));
}

TEST_F(StreamingI8Test, SourceReplacementAndDumpRequireKeys) {
  g_config.allowTextureDumps = true;
  EXPECT_EQ(texture::resolve_static_texture(obj), stream);
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
  g_config.allowTextureDumps = false;
  texture::end_frame();
  update(5);
  const auto replacement = testing::make_texture_handle(16, 8);
  testing::set_source_replacement({.textureHash = XXH64(pixels.data(), pixels.size(), 0),
                                   .width = 8, .height = 4, .format = GX_TF_I8, .hasTlut = false},
                                  replacement);
  EXPECT_EQ(texture::resolve_static_texture(obj), replacement);
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
}

TEST_F(StreamingI8Test, PendingPointerReplacementKeepsPrivateStreamUntouched) {
  testing::set_replacement({}, 5);
  EXPECT_NE(texture::resolve_static_texture(obj), stream);
  EXPECT_EQ(testing::texture_writes(), 0u);
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
}

TEST_F(StreamingI8Test, FallingBackToDigestCannotReuseOldPixels) {
  EXPECT_EQ(texture::resolve_static_texture(obj), stream);
  texture::end_frame();
  pixels[0] = 3;
  testing::set_guest_write_generation(AURORA_GUEST_WRITE_UNTRACKED);
  texture::invalidate_sources();
  const auto handle = texture::resolve_static_texture(obj);
  EXPECT_EQ(testing::uploaded_content(handle), XXH64(pixels.data(), pixels.size(), 0));
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
}

TEST_F(GxTextureCacheTest, InfrequentChangesAreNotPromoted) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  for (uint8_t value = 1; value < 6; ++value) {
    rewrite(pixels, value);
    texture::resolve_static_texture(obj);
    for (uint64_t i = 0; i <= texture::StreamingChangeWindowFrames; ++i) {
      texture::end_frame();
    }
  }
  EXPECT_EQ(testing::texture_allocations(), 5);
  EXPECT_EQ(testing::texture_writes(), 0);
  EXPECT_EQ(texture_stats().contentCacheEntries, 5);
}

TEST_F(GxTextureCacheTest, StreamingTextureSampledThisFrameIsReplacedNotRewritten) {
  Pixels pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  const auto streaming = promote(pixels, g_gxState.loadedTextures[0]);
  const uint64_t allocations = testing::texture_allocations();

  // A draw samples the streaming texture, then the source changes again within the same frame.
  rewrite(pixels, 4);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, streaming);
  EXPECT_EQ(testing::texture_writes(), 1);
  rewrite(pixels, 5);
  resolve_sampled_textures(info);

  const auto fresh = g_gxState.textures[0].ref;
  EXPECT_NE(fresh, streaming);
  EXPECT_EQ(testing::texture_allocations(), allocations + 1);
  EXPECT_EQ(testing::texture_writes(), 1);
  EXPECT_EQ(streaming->contentVersion, 1);
  EXPECT_EQ(testing::uploaded_content(fresh), digest_of(pixels));

  // Next frame the replacement owns the source and is updated in place.
  texture::end_frame();
  rewrite(pixels, 6);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, fresh);
  EXPECT_EQ(testing::texture_writes(), 2);
  EXPECT_EQ(testing::uploaded_content(fresh), digest_of(pixels));
  EXPECT_EQ(testing::texture_allocations(), allocations + 1);
}

TEST_F(GxTextureCacheTest, BoundFastPathMarksStreamingTextureSampled) {
  Pixels pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  const auto streaming = promote(pixels, g_gxState.loadedTextures[0]);
  rewrite(pixels, 4);
  resolve_sampled_textures(info);
  texture::end_frame();

  // Re-sampled through the bind fast path (no invalidation), then rewritten by another object at the address.
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, streaming);
  rewrite(pixels, 5);
  const auto other = texture::resolve_static_texture(make_texture(pixels.data(), 2));
  EXPECT_NE(other, streaming);
  EXPECT_EQ(testing::texture_writes(), 1);
  EXPECT_EQ(testing::uploaded_content(other), digest_of(pixels));
}

TEST_F(GxTextureCacheTest, ObjectEntryRejectsStreamingTextureRewrittenThroughAnotherObject) {
  Pixels pixels{};
  const auto objA = make_texture(pixels.data(), 1);
  const auto objB = make_texture(pixels.data(), 2);
  const auto streaming = promote(pixels, objA);

  // D1 through A, D2 through B (rewrites the shared streaming texture), then the guest restores D1.
  rewrite(pixels, 10);
  const Pixels d1 = pixels;
  EXPECT_EQ(texture::resolve_static_texture(objA), streaming);
  texture::end_frame();
  rewrite(pixels, 11);
  EXPECT_EQ(texture::resolve_static_texture(objB), streaming);
  EXPECT_EQ(testing::uploaded_content(streaming), digest_of(pixels));
  texture::end_frame();
  pixels = d1;
  texture::invalidate_sources();

  const auto resolved = texture::resolve_static_texture(objA);
  EXPECT_EQ(testing::uploaded_content(resolved), digest_of(d1));
  EXPECT_EQ(texture_stats().objectHits, 0);
}

TEST_F(GxTextureCacheTest, UnchangedStreamingSourceDoesNotUpload) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto streaming = promote(pixels, obj);
  const uint64_t allocations = testing::texture_allocations();

  texture::invalidate_sources();
  EXPECT_EQ(texture::resolve_static_texture(obj), streaming);
  EXPECT_EQ(texture_stats().objectHits, 1);
  // A new texture object for the same unchanged bytes reuses the streaming texture without uploading.
  EXPECT_EQ(texture::resolve_static_texture(make_texture(pixels.data(), 2)), streaming);
  EXPECT_EQ(texture_stats().streamingHits, 1);
  EXPECT_EQ(testing::texture_writes(), 0);
  EXPECT_EQ(testing::texture_allocations(), allocations);
}

TEST_F(GxTextureCacheTest, AlternatingCachedContentsStayInContentCache) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  for (int frame = 0; frame < 12; ++frame) {
    rewrite(pixels, frame % 2 == 0 ? 1 : 2);
    texture::resolve_static_texture(obj);
    texture::end_frame();
  }
  EXPECT_EQ(testing::texture_allocations(), 2);
  EXPECT_EQ(testing::texture_writes(), 0);
}

TEST_F(GxTextureCacheTest, ReplacementTakesPrecedenceOverStreaming) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto streaming = promote(pixels, obj);

  const auto replacement = testing::make_texture_handle(8, 8);
  testing::set_replacement(replacement, 5);
  rewrite(pixels, 4);
  EXPECT_EQ(texture::resolve_static_texture(obj), replacement);
  texture::end_frame();

  // A pending replacement keeps today's shared vanilla path: no in-place write.
  testing::set_replacement({}, 6);
  rewrite(pixels, 5);
  const auto vanilla = texture::resolve_static_texture(make_texture(pixels.data(), 2));
  EXPECT_NE(vanilla, streaming);
  EXPECT_EQ(testing::texture_writes(), 0);
  EXPECT_EQ(testing::uploaded_content(vanilla), digest_of(pixels));
}

TEST_F(GxTextureCacheTest, StaticCacheClearAndShutdownDropStreamingSources) {
  std::array<Pixels, 2> sources{};
  for (const bool shutdown : {false, true}) {
    Pixels& pixels = sources[shutdown ? 1 : 0];
    const auto obj = make_texture(pixels.data(), shutdown ? 2 : 1);
    std::weak_ptr<gfx::TextureRef> streaming = promote(pixels, obj);
    EXPECT_FALSE(streaming.expired());
    if (shutdown) {
      texture::shutdown();
    } else {
      clear_static_texture_cache();
      texture::end_frame();
    }
    EXPECT_TRUE(streaming.expired());
    const uint64_t allocations = testing::texture_allocations();
    rewrite(pixels, 4);
    texture::resolve_static_texture(obj);
    EXPECT_EQ(testing::texture_writes(), 0);
    EXPECT_EQ(testing::texture_allocations(), allocations + 1);
    texture::end_frame();
  }
}

TEST_F(GxTextureCacheTest, SweepDropsIdleStreamingSources) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  promote(pixels, obj);
  for (uint64_t i = 0; i <= texture::StreamingIdleFrames; ++i) {
    texture::end_frame();
  }
  // The idle source lost its texture: the next change allocates instead of writing.
  rewrite(pixels, 4);
  texture::resolve_static_texture(obj);
  EXPECT_EQ(testing::texture_writes(), 0);
  EXPECT_EQ(testing::texture_allocations(), 4);
  EXPECT_EQ(texture_stats().contentCacheEntries, 3);

  // After the object idle limit the record itself is gone: a new sighting is not a change, so two more
  // changes are needed before promotion.
  for (uint64_t i = 0; i <= texture::ObjectCacheIdleFrames; ++i) {
    texture::end_frame();
  }
  for (const uint8_t value : {5, 6}) {
    rewrite(pixels, value);
    texture::resolve_static_texture(obj);
    texture::end_frame();
  }
  EXPECT_EQ(texture_stats().contentCacheEntries, 5);
  rewrite(pixels, 7);
  texture::resolve_static_texture(obj);
  EXPECT_EQ(texture_stats().contentCacheEntries, 5);
  EXPECT_EQ(testing::texture_allocations(), 7);
  EXPECT_EQ(testing::texture_writes(), 0);
}

TEST_F(GxTextureCacheTest, SweepKeepsActivelySampledStreamingSource) {
  Pixels pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  const auto streaming = promote(pixels, g_gxState.loadedTextures[0]);
  const uint64_t allocations = testing::texture_allocations();

  for (uint64_t i = 0; i <= texture::StreamingIdleFrames; ++i) {
    resolve_sampled_textures(info);
    EXPECT_EQ(g_gxState.textures[0].ref, streaming);
    texture::end_frame();
  }

  rewrite(pixels, 4);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, streaming);
  EXPECT_EQ(testing::texture_allocations(), allocations);
  EXPECT_EQ(testing::texture_writes(), 1);
  EXPECT_EQ(testing::uploaded_content(streaming), digest_of(pixels));
}

TEST_F(GxTextureCacheTest, InvalidateTexAllStillRevalidatesStreamingSource) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  const auto streaming = promote(pixels, obj);
  const uint64_t staleContent = digest_of(pixels);

  pixels[0] = 4;
  EXPECT_EQ(texture::resolve_static_texture(obj), streaming);
  EXPECT_EQ(testing::uploaded_content(streaming), staleContent);
  EXPECT_EQ(testing::texture_writes(), 0);

  texture::invalidate_sources();
  EXPECT_EQ(texture::resolve_static_texture(obj), streaming);
  EXPECT_EQ(testing::uploaded_content(streaming), digest_of(pixels));
  EXPECT_EQ(testing::texture_writes(), 1);
}

TEST_F(GxTextureCacheTest, MissReusesValidationDigest) {
  Pixels pixels{};
  const auto obj = make_texture(pixels.data(), 1);
  texture::resolve_static_texture(obj);
  texture::end_frame();
  rewrite(pixels, 1);
  texture::resolve_static_texture(obj);
  EXPECT_EQ(texture_stats().hashedBytes, pixels.size());
}

TEST_F(GxTextureCacheTest, CopyDestinationNeverReceivesStaleStreamingPixels) {
  Pixels pixels{};
  g_gxState.loadedTextures[0] = make_texture(pixels.data(), 1);
  ShaderInfo info{};
  info.sampledTextures.set(0);
  const auto streaming = promote(pixels, g_gxState.loadedTextures[0]);

  const auto copy = copy_texture(pixels.data(), 2, 2).handle;
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, copy);
  texture::end_frame();

  // The copy goes away and the guest bytes at the address changed meanwhile.
  evict_copy_texture(pixels.data());
  rewrite(pixels, 9);
  resolve_sampled_textures(info);
  EXPECT_EQ(g_gxState.textures[0].ref, streaming);
  EXPECT_EQ(testing::uploaded_content(streaming), digest_of(pixels));
}

#ifdef AURORA_XXHASH_DISPATCH
TEST(TextureHashTest, DispatchedDigestsMatchThePlainOnes) {
  std::vector<uint8_t> bytes(64 * 1024 + 64);
  uint32_t value = 1;
  for (auto& byte : bytes) {
    value = value * 1664525 + 1013904223;
    byte = static_cast<uint8_t>(value >> 24);
  }
  const auto expect_same = [&](size_t offset, size_t size) {
    const auto* data = bytes.data() + offset;
    EXPECT_TRUE(XXH128_isEqual(XXH3_128bits_dispatch(data, size), XXH3_128bits(data, size)))
        << "offset " << offset << " size " << size;
  };
  // every short length and tail, over the first few 1024 byte blocks
  for (size_t size = 0; size <= 4200; ++size) {
    expect_same(size % 64, size);
  }
  for (const size_t size : {8192, 32768, 65535, 65536}) {
    for (const size_t offset : {0, 1, 32, 63}) {
      expect_same(offset, size);
    }
  }
}
#endif
} // namespace
} // namespace aurora::gx
