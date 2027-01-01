#pragma once
#include <dolphin/gx.h>
#include <aurora/math.hpp>
#include <aurora/xfb.hpp>

#include "../internal.hpp"
#include "../gfx/types.hpp"
#include "../gfx/texture.hpp"

#include <absl/container/flat_hash_map.h>
#include <algorithm>
#include <type_traits>
#include <cstring>
#include <bit>
#include <bitset>
#include <memory>
#include <array>
#include <cfloat>
#include <tuple>

#define M_PIF 3.14159265358979323846f

namespace GX {
constexpr u8 MaxLights = 8;
using LightMask = std::bitset<MaxLights>;
} // namespace GX

struct GXLightObj_ {
  GXColor color;
  float a0 = 1.f;
  float a1 = 0.f;
  float a2 = 0.f;
  float k0 = 1.f;
  float k1 = 0.f;
  float k2 = 0.f;
  float px = 0.f;
  float py = 0.f;
  float pz = 0.f;
  float nx = 0.f;
  float ny = 0.f;
  float nz = 0.f;
};
static_assert(sizeof(GXLightObj_) <= sizeof(GXLightObj), "GXLightObj too small!");

#if GX_IS_WII
constexpr float GX_LARGE_NUMBER = -1.0e+18f;
#else
constexpr float GX_LARGE_NUMBER = -1048576.0f;
#endif

namespace aurora::gx {
constexpr bool EnableNormalVisualization = false;
constexpr bool EnableDebugPrints = false;
constexpr bool UseReversedZ = true;

constexpr u32 MaxTextures = GX_MAX_TEXMAP;
constexpr u32 MaxTluts = 20;
constexpr u32 MaxTevStages = GX_MAX_TEVSTAGE;
constexpr u32 MaxColorChannels = 4;
constexpr u32 MaxTevRegs = 4; // TEVPREV, TEVREG0-2
constexpr u32 MaxKColors = GX_MAX_KCOLOR;
constexpr u32 MaxTexMtx = 10;
constexpr u32 MaxPTTexMtx = 20;
constexpr u32 MaxTexCoord = GX_MAX_TEXCOORD;
constexpr u32 MaxVtxAttr = GX_VA_MAX_ATTR;
constexpr u32 MaxTevSwap = GX_MAX_TEVSWAP;
constexpr u32 MaxIndStages = GX_MAX_INDTEXSTAGE;
constexpr u32 MaxIndTexMtxs = 3;
constexpr u32 MaxVtxFmt = GX_MAX_VTXFMT;
constexpr u32 MaxPnMtx = (GX_PNMTX9 / 3) + 1;
constexpr u32 MaxIndexAttr = 12; // VA_POS -> VA_TEX7
constexpr u32 MaxUniformSize = 4096;
constexpr u32 XfRegCount = 0x58; // 0x1000-0x1057

enum DirtyFlag : u8 {
  DirtyPipeline = 1 << 0,
  DirtyTextures = 1 << 1,
  DirtyUniform = 1 << 2,
  DirtyImmediates = 1 << 3,
  DirtyAll = DirtyPipeline | DirtyTextures | DirtyUniform | DirtyImmediates,
};

struct InterpolatedVertices {
  u32 mesh = UINT32_MAX;
  u32 native = UINT32_MAX;
  u32 normalOffset = 0;
  u32 bytes = 0;
};

struct DrawImmediateData {
  u32 vtxStart = 0;
  u32 currentPnMtx = 0;
  u32 fogRangeBase = 0;
  u32 uberConfig = UINT32_MAX; // word index into the storage buffer, unset while the draw has its own shader
  std::array<u32, MaxIndexAttr> arrayStart{};
};
static_assert(std::has_unique_object_representations_v<DrawImmediateData>);
static_assert(sizeof(DrawImmediateData) == 64);

extern wgpu::BindGroup g_emptyTextureBindGroup;

template <typename Arg, Arg Default>
struct TevPass {
  Arg a = Default;
  Arg b = Default;
  Arg c = Default;
  Arg d = Default;

  bool operator==(const TevPass& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const TevPass& rhs) const { return !(*this == rhs); }
};
static_assert(std::has_unique_object_representations_v<TevPass<GXTevColorArg, GX_CC_ZERO>>);
static_assert(std::has_unique_object_representations_v<TevPass<GXTevAlphaArg, GX_CA_ZERO>>);
struct TevOp {
  GXTevOp op = GX_TEV_ADD;
  GXTevBias bias = GX_TB_ZERO;
  GXTevScale scale = GX_CS_SCALE_1;
  GXTevRegID outReg = GX_TEVPREV;
  bool clamp = true;
  u8 _p1 = 0;
  u8 _p2 = 0;
  u8 _p3 = 0;

  bool operator==(const TevOp& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const TevOp& rhs) const { return !(*this == rhs); }
};
static_assert(std::has_unique_object_representations_v<TevOp>);
struct TevStage {
  TevPass<GXTevColorArg, GX_CC_ZERO> colorPass;
  TevPass<GXTevAlphaArg, GX_CA_ZERO> alphaPass;
  TevOp colorOp;
  TevOp alphaOp;
  GXTevKColorSel kcSel = GX_TEV_KCSEL_1;
  GXTevKAlphaSel kaSel = GX_TEV_KASEL_1;
  GXTexCoordID texCoordId = GX_TEXCOORD_NULL;
  GXTexMapID texMapId = GX_TEXMAP_NULL;
  GXChannelID channelId = GX_COLOR_NULL;
  GXTevSwapSel tevSwapRas = GX_TEV_SWAP0;
  GXTevSwapSel tevSwapTex = GX_TEV_SWAP0;
  GXIndTexStageID indTexStage = GX_INDTEXSTAGE0;
  GXIndTexFormat indTexFormat = GX_ITF_8;
  GXIndTexBiasSel indTexBiasSel = GX_ITB_NONE;
  GXIndTexAlphaSel indTexAlphaSel = GX_ITBA_OFF;
  GXIndTexMtxID indTexMtxId = GX_ITM_OFF;
  GXIndTexWrap indTexWrapS = GX_ITW_OFF;
  GXIndTexWrap indTexWrapT = GX_ITW_OFF;
  bool indTexUseOrigLOD = false;
  bool indTexAddPrev = false;
  u8 _p1 = 0;
  u8 _p2 = 0;

  bool operator==(const TevStage& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const TevStage& rhs) const { return !(*this == rhs); }
};
static_assert(std::has_unique_object_representations_v<TevStage>);
struct IndStage {
  GXTexCoordID texCoordId;
  GXTexMapID texMapId;
  GXIndTexScale scaleS;
  GXIndTexScale scaleT;
};
static_assert(std::has_unique_object_representations_v<IndStage>);
// For shader generation
struct ColorChannelConfig {
  GXColorSrc matSrc = GX_SRC_REG;
  GXColorSrc ambSrc = GX_SRC_REG;
  GXDiffuseFn diffFn = GX_DF_NONE;
  GXAttnFn attnFn = GX_AF_NONE;
  bool lightingEnabled = false;
  u8 _p1 = 0;
  u8 _p2 = 0;
  u8 _p3 = 0;

  bool operator==(const ColorChannelConfig& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const ColorChannelConfig& rhs) const { return !(*this == rhs); }
};
static_assert(std::has_unique_object_representations_v<ColorChannelConfig>);
// For uniform generation
struct ColorChannelState {
  Vec4<float> matColor;
  Vec4<float> ambColor;
  GX::LightMask lightMask;
};
struct TcgConfig {
  GXTexGenType type = GX_TG_MTX2x4;
  GXTexGenSrc src = GX_MAX_TEXGENSRC;
  GXTexMtx mtx = GX_IDENTITY;
  GXPTTexMtx postMtx = GX_PTIDENTITY;
  bool normalize = false;
  u8 embossSrc = 0; // Emboss source texcoord (GX_TG_BUMP*)
  bool inputFormAB11 = false; // Source z is replaced by 1 before the matrix
  u8 _p3 = 0;

  bool operator==(const TcgConfig& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const TcgConfig& rhs) const { return !(*this == rhs); }
};
static_assert(std::has_unique_object_representations_v<TcgConfig>);
struct FogState {
  GXFogType type = GX_FOG_NONE;
  float a = 0.f;
  float b = 0.5f;
  float c = 0.f;
  Vec4<float> color;
  std::array<u16, 10> rangeK{};
  s16 rangeCenter = 0;
  bool rangeEnabled = false;
  // Raw encoded register values for A/B reconstruction across separate BP writes
  u32 fog0Raw = 0; // 0xEE: encoded A parameter
  u32 fog1Raw = 0; // 0xEF: B mantissa
  u32 fog2Raw = 0; // 0xF0: B shift

  bool operator==(const FogState& rhs) const {
    return type == rhs.type && a == rhs.a && b == rhs.b && c == rhs.c && color == rhs.color && rangeK == rhs.rangeK &&
           rangeCenter == rhs.rangeCenter && rangeEnabled == rhs.rangeEnabled;
  }
  bool operator!=(const FogState& rhs) const { return !(*this == rhs); }
};
struct TevSwap {
  GXTevColorChan red = GX_CH_RED;
  GXTevColorChan green = GX_CH_GREEN;
  GXTevColorChan blue = GX_CH_BLUE;
  GXTevColorChan alpha = GX_CH_ALPHA;

  bool operator==(const TevSwap& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const TevSwap& rhs) const { return !(*this == rhs); }
  explicit operator bool() const { return !(*this == TevSwap{}); }
};
static_assert(std::has_unique_object_representations_v<TevSwap>);
struct AlphaCompare {
  GXCompare comp0 = GX_ALWAYS;
  u32 ref0; // would be u8 but extended to avoid padding bytes
  GXAlphaOp op = GX_AOP_AND;
  GXCompare comp1 = GX_ALWAYS;
  u32 ref1;

  bool operator==(const AlphaCompare& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
  bool operator!=(const AlphaCompare& rhs) const { return !(*this == rhs); }
  explicit operator bool() const { return comp0 != GX_ALWAYS || comp1 != GX_ALWAYS; }
};
static_assert(std::has_unique_object_representations_v<AlphaCompare>);
struct IndTexMtxInfo {
  Mat3x2<float> mtx;
  s8 scaleExp = 0;
  // Accumulated adjScale bits from BP registers (2 bits per row, 3 rows)
  u8 adjScaleRaw = 0;

  bool operator==(const IndTexMtxInfo& rhs) const { return mtx == rhs.mtx && scaleExp == rhs.scaleExp; }
  bool operator!=(const IndTexMtxInfo& rhs) const { return !(*this == rhs); }
};
struct TexCoordScale {
  u16 scaleS = 0; // texture width - 1
  u16 scaleT = 0; // texture height - 1
  bool biasS = false;
  bool biasT = false;
  bool cylWrapS = false;
  bool cylWrapT = false;
  bool lineOffset = false;
  bool pointOffset = false;

  bool operator==(const TexCoordScale& rhs) const {
    return scaleS == rhs.scaleS && scaleT == rhs.scaleT && biasS == rhs.biasS && biasT == rhs.biasT &&
           cylWrapS == rhs.cylWrapS && cylWrapT == rhs.cylWrapT && lineOffset == rhs.lineOffset &&
           pointOffset == rhs.pointOffset;
  }
  bool operator!=(const TexCoordScale& rhs) const { return !(*this == rhs); }
};
struct VtxAttrFmt {
  GXCompCnt cnt;
  GXCompType type;
  u8 frac;
  u8 _p1 = 0;
  u8 _p2 = 0;
  u8 _p3 = 0;
};
static_assert(std::has_unique_object_representations_v<VtxAttrFmt>);
struct VtxFmt {
  std::array<VtxAttrFmt, MaxVtxAttr> attrs;
};
static_assert(std::has_unique_object_representations_v<VtxFmt>);
struct PnMtx {
  Mat3x4<float> pos;
  Mat3x4<float> nrm;
};
static_assert(sizeof(PnMtx) == sizeof(Mat3x4<float>) * 2);
struct Light {
  Vec4<float> pos{0.f, 0.f, 0.f};
  Vec4<float> dir{0.f, 0.f, 0.f};
  Vec4<float> color{0.f, 0.f, 0.f, 0.f};
  Vec4<float> cosAtt{0.f, 0.f, 0.f};
  Vec4<float> distAtt{0.f, 0.f, 0.f};

  bool operator==(const Light& rhs) const {
    return pos == rhs.pos && dir == rhs.dir && color == rhs.color && cosAtt == rhs.cosAtt && distAtt == rhs.distAtt;
  }
  bool operator!=(const Light& rhs) const { return !(*this == rhs); }
};
static_assert(sizeof(Light) == 80);
struct Fog {
  Vec4<float> color;
  float a = 0.f;
  float b = 0.5f;
  float c = 0.f;
  float rangeCenter = 0.f;
  std::array<Vec4<float>, 3> rangeK;
};
static_assert(sizeof(Fog) == 80);
struct AttrArray {
  const void* data;
  u32 size;
  u8 stride;
  bool le = true;
  gfx::Range cachedRange;
};
inline bool operator==(const AttrArray& lhs, const AttrArray& rhs) {
  return lhs.data == rhs.data && lhs.size == rhs.size && lhs.stride == rhs.stride && lhs.le == rhs.le;
}
inline bool operator!=(const AttrArray& lhs, const AttrArray& rhs) { return !(lhs == rhs); }

// Names matrix number `index` of an object. Told from an address in memory by the first bit.
constexpr uint64_t ObjectMatrix = 1ull << 63;
constexpr uint64_t object_matrix(uint64_t object, uint32_t index) noexcept {
  if (object >= (ObjectMatrix >> 16) || index > 0xffff) return 0;
  return ObjectMatrix | object << 16 | index;
}

struct GXState {
  struct {
    u16 left = 1023, right = 0, top = 1023, bottom = 0;
    bool active = false;
  } boundingBox;

  struct CopyTextureKey {
    const void* dest = nullptr;
    u32 width = 0;
    u32 height = 0;
    GXTexFmt format = GX_TF_I4;
    u32 stridePixels = 0;

    bool operator==(const CopyTextureKey& rhs) const = default;

    template <typename H>
    friend H AbslHashValue(H h, const CopyTextureKey& key) {
      return H::combine(std::move(h), key.dest, key.width, key.height, key.format, key.stridePixels);
    }
  };

  // a scratch buffer can alternate several formats and strides while each copy changes size
  struct CopyHistory {
    uint64_t producedFrame = UINT64_MAX;
    u32 width = 0;
    u32 height = 0;
    u32 consecutiveFrames = 0;
    bool variableBounds = false;

    bool recent(uint64_t frame) const noexcept {
      // a moving copy can briefly disappear at the edge of the view
      const auto window = variableBounds ? std::clamp(consecutiveFrames, 3u, 30u) : 3u;
      return producedFrame != UINT64_MAX && frame - producedFrame <= window;
    }

    u32 record(const CopyTextureKey& key, uint64_t frame) noexcept {
      const bool recurring = recent(frame);
      variableBounds = recurring && (variableBounds || width != key.width || height != key.height);
      consecutiveFrames = recurring ? consecutiveFrames + (frame != producedFrame) : 0;
      producedFrame = frame;
      width = key.width;
      height = key.height;
      return consecutiveFrames;
    }
  };
  using CopyHistoryMap = absl::flat_hash_map<std::tuple<const void*, GXTexFmt, u32>, CopyHistory>;

  struct CopyTextureRef {
    gfx::TextureHandle handle;
    u32 revision = 0;
    CopyTextureKey key;
    u32 width = 0;
    u32 height = 0;
    gfx::ClipRect sourceRect{};
    bool quantizeRgba6 = false;
    uint32_t consecutiveFrames = 0;

    void record_copy(CopyHistoryMap& history, uint64_t frame, const CopyTextureRef& previous) noexcept {
      // a patch replaced before the frame ends says nothing about a later, persistent texture
      if (!key.stridePixels && previous.key.stridePixels) {
        const auto old = history.find(std::tuple{key.dest, previous.key.format, previous.key.stridePixels});
        if (old != history.end() && old->second.producedFrame == frame) history.erase(old);
      }
      consecutiveFrames = history[std::tuple{key.dest, key.format, key.stridePixels}].record(key, frame);
      ++revision;
    }

    operator bool() const noexcept { return handle.operator bool(); }
  };

  // Where a position matrix was loaded from, to find what is drawn with it in the previous frame.
  struct MatrixSource {
    // An address in memory, or an object's (object_matrix). 0 if nobody said.
    uint64_t address = 0;
    // The draws that were recorded with it.
    u32 draws = 0;
  };

  // Decoded state
  std::array<PnMtx, MaxPnMtx> pnMtx;
  std::array<MatrixSource, MaxPnMtx> pnMtxSources{};
  // The object that the array of position matrices belongs to, or 0.
  uint64_t pnMtxArrayObject = 0;
  // The object that the next draw's vertices were calculated for, or 0.
  uint64_t vertexOwner = 0;
  u32 currentPnMtx;
  Mat4x4<float> proj;
  GXProjectionType projType; // for GXGetProjectionv
  bool clipDisabled = false;
  FogState fog;
  u32 zTextureBias = 0;
  u8 zTextureOp = GX_ZT_DISABLE;
  u8 zTextureFormat = 0;
  GXCullMode cullMode = GX_CULL_BACK;
  // GXSetCoPlanar: draws get the depth of the last triangle before them.
  struct {
    bool enabled = false;
    bool tracked = false; // from the first use on, so nobody else pays for finding triangles
    bool known = false;
    Vec4<float> plane; // see triangle_depth_plane
  } coplanar;
  u8 lineWidth = 0;
  u8 pointSize = 0;
  GXTexOffset lineTexOffset = GX_TO_ZERO;
  GXTexOffset pointTexOffset = GX_TO_ZERO;
  bool lineHalfAspect = false;
  GXBlendMode blendMode = GX_BM_NONE;
  GXBlendFactor blendFacSrc = GX_BL_SRCALPHA;
  GXBlendFactor blendFacDst = GX_BL_INVSRCALPHA;
  GXLogicOp blendOp = GX_LO_CLEAR;
  GXCompare depthFunc = GX_LEQUAL;
  Vec4<float> clearColor{0.f, 0.f, 0.f, 1.f};
  u32 clearDepth = 0xFFFFFF;
  GXPixelFmt pixelFmt = GX_PF_RGB8_Z24;
  GXZFmt16 zFmt = GX_ZC_LINEAR;
  bool zCompLocBeforeTex = false;
  u32 dstAlpha; // u8; UINT32_MAX = disabled
  AlphaCompare alphaCompare;
  std::array<Vec4<float>, MaxTevRegs> colorRegs;
  std::array<Vec4<float>, GX_MAX_KCOLOR> kcolors;
  std::array<ColorChannelConfig, MaxColorChannels> colorChannelConfig;
  std::array<ColorChannelState, MaxColorChannels> colorChannelState;
  std::array<Light, GX::MaxLights> lights;
  std::array<TevStage, MaxTevStages> tevStages;
  std::array<GXTexObj_, MaxTextures> loadedTextures;
  std::array<GXTlutObj_, MaxTluts> loadedTluts;
  std::array<Mat3x4<float>, MaxTexMtx> texMtxs;
  std::array<Mat3x4<float>, MaxPTTexMtx> ptTexMtxs;
  std::array<TcgConfig, MaxTexCoord> tcgs;
  std::array<TexCoordScale, MaxTexCoord> texCoordScales;
  std::array<GXAttrType, MaxVtxAttr> vtxDesc;
  std::array<VtxFmt, MaxVtxFmt> vtxFmts;
  std::array<TevSwap, MaxTevSwap> tevSwapTable{
      TevSwap{},
      TevSwap{GX_CH_RED, GX_CH_RED, GX_CH_RED, GX_CH_ALPHA},
      TevSwap{GX_CH_GREEN, GX_CH_GREEN, GX_CH_GREEN, GX_CH_ALPHA},
      TevSwap{GX_CH_BLUE, GX_CH_BLUE, GX_CH_BLUE, GX_CH_ALPHA},
  };
  std::array<IndStage, MaxIndStages> indStages;
  std::array<IndTexMtxInfo, MaxIndTexMtxs> indTexMtxs;
  std::array<AttrArray, MaxVtxAttr> arrays;
  bool depthCompare = true;
  bool depthUpdate = true;
  bool colorUpdate = true;
  bool alphaUpdate = true;
  u8 numChans = 0;
  u8 numIndStages = 0;
  u8 numTevStages = 0;
  u8 numTexGens = 0;
  // XF 0x12: enables the post-transform matrix and normalization stage of texgens.
  bool dualTex = false;

  // GX2 polygon offset state
  f32 frontOffset = 0.0f;
  f32 frontScale = 0.0f;
  f32 backOffset = 0.0f;
  f32 backScale = 0.0f;
  f32 clamp = 0.0f;

  // View state
  AuroraViewportPolicy viewportPolicy = AURORA_VIEWPORT_FIT;
  gfx::Viewport logicalViewport{0.f, 0.f, 640.f, 480.f, 0.f, 1.f};
  gfx::Viewport renderViewport{0.f, 0.f, 640.f, 480.f, 0.f, 1.f};
  bool renderViewportOverride = false;
  bool multisample = false;
  gfx::ClipRect logicalScissor{0, 0, 640, 480};
  // GXSetScissorBoxOffset, in logical EFB pixels.
  s32 scissorOffsetX = 0;
  s32 scissorOffsetY = 0;
  gfx::ClipRect renderScissor{0, 0, 640, 480};

  // EFB copy state
  gfx::ClipRect texCopySrc;
  GXTexFmt texCopyFmt;
  u32 texCopyDstWidth = 0;
  u32 texCopyDstHeight = 0;
  bool texCopyDstWide = false;
  const void* texCopyDest = nullptr;
  absl::flat_hash_map<const void*, CopyTextureRef> copyTextures;
  // oldest first, with the current frame at the end in copy order
  struct DisplayCopy {
    u32 address = UINT32_MAX;
    u32 stride = 0;
    u32 width = 0;
    u32 lines = 0;
    gfx::TextureHandle texture;
    gfx::TextureHandle guestTexture;
  };
  std::array<DisplayCopy, xfb::MaxCopies> displayCopies;
  u32 displayCopyCount = 0;
  gfx::TextureHandle splitDisplayCopy;
  gfx::TextureHandle shownDisplayCopy;

  // Cache state
  std::array<gfx::TextureBind, MaxTextures> textures;
  u16 lastVtxSize = 0;
  GXVtxFmt lastVtxFmt = GX_MAX_VTXFMT;
  u8 dirty = DirtyAll;

  // Shadow registers
  std::array<u32, 0x100> bpRegCache = [] {
    std::array<u32, 0x100> regs{};
    regs[0xFE] = 0x00FFFFFF;
    regs[0x59] = 171 | (171 << 10);
    return regs;
  }();
  std::bitset<0x100> bpRegValid;
  std::array<u32, 0x100> cpRegCache{};
  std::bitset<0x100> cpRegValid;
  std::array<u32, XfRegCount> xfRegCache{};
  std::bitset<XfRegCount> xfRegValid;

  void clearVtxSizeCache() { lastVtxFmt = GX_MAX_VTXFMT; }
};
extern GXState g_gxState;
struct ShaderInfo;

void initialize() noexcept;
void shutdown() noexcept;
void update() noexcept;
void set_viewport_policy(AuroraViewportPolicy policy) noexcept;
void clear_static_texture_cache() noexcept;
void clear_copy_texture_cache() noexcept;
void evict_copy_texture(const void* dest) noexcept;
void evict_texture_object(u32 texObjId) noexcept;
void evict_tlut_object(u32 tlutObjId) noexcept;
Vec2<uint32_t> logical_fb_size() noexcept;
gfx::Viewport map_logical_viewport(const gfx::Viewport& logicalViewport) noexcept;
gfx::ClipRect map_logical_scissor(const gfx::ClipRect& logicalScissor) noexcept;
// Render-target viewport and scissor for the current logical state, including the scissor box offset.
gfx::Viewport mapped_render_viewport() noexcept;
gfx::ClipRect mapped_render_scissor() noexcept;
void set_logical_viewport(const gfx::Viewport& viewport) noexcept;
void set_render_viewport(const gfx::Viewport& viewport) noexcept;
void set_logical_scissor(const gfx::ClipRect& scissor) noexcept;
void set_render_scissor(const gfx::ClipRect& scissor) noexcept;
void copy_tex(const void* dest, GXBool clear, u32 copyControl) noexcept;
void copy_disp(GXBool clear, u32 copyControl) noexcept;
// ends the frame's display copies and returns the picture to present, if any.
gfx::TextureHandle take_display_copy() noexcept;
bool take_black() noexcept;
const gfx::TextureBind& get_texture(GXTexMapID id) noexcept;
enum class CopyPass : uint8_t { Normal, Feedback, Additive };
void resolve_sampled_textures(const ShaderInfo& info, CopyPass pass = CopyPass::Normal) noexcept;

// invert the integer first. subtracting a rounded float from one loses odd Z24 values.
inline float depth_from_z24(u32 z) {
  z &= 0xffffffu;
  if constexpr (UseReversedZ) z = 0xffffffu - z;
  // match z_texture_depth even with fast-math reciprocal folding.
  return z == 0 ? 0.f : std::bit_cast<float>(std::bit_cast<u32>(static_cast<float>(z) * 0x1p-24f) + 1u);
}

inline float clear_depth_value() { return depth_from_z24(g_gxState.clearDepth); }

static inline bool requires_load_conversion(const GXTexObj_& obj) {
  switch (obj.format()) {
  case GX_TF_I4:
  case GX_TF_I8:
  case GX_TF_C4:
  case GX_TF_C8:
  case GX_TF_C14X2:
  case GX_TF_R8_PC:
    return true;
  default:
    return false;
  }
}
static inline bool is_palette_format(u32 fmt) { return fmt == GX_TF_C4 || fmt == GX_TF_C8 || fmt == GX_TF_C14X2; }
static inline bool is_depth_format(u32 fmt) {
  return fmt == GX_TF_Z8 || fmt == GX_TF_Z16 || fmt == GX_TF_Z24X8 || fmt == GX_CTF_Z4 || fmt == GX_CTF_Z8M ||
         fmt == GX_CTF_Z8L || fmt == GX_CTF_Z16L;
}

struct AttrConfig {
  u8 attrType = GX_NONE; // GXAttrType
  u8 cnt = 0xFF;         // Actual count; not GXCompCnt
  u8 compType = 0xFF;    // GXCompType
  u8 offset = 0;         // Offset within vertex
  u8 stride = 0;         // Array stride
  u8 frac = 0;
  bool le = true;
  bool nbt3 = false; // GX_NRM_NBT3
};

enum class DstAlphaMode : u8 { None, Replace, DualSource };
// What a shader hands to the blend unit, as some logic ops need the inverse of its color or just ones.
enum class LogicSource : u8 { Color, Inverse, Ones };

struct ShaderConfig {
  u8 fogType = GX_FOG_NONE;
  u8 vtxStride = 0;
  u8 lineMode : 2 = 0; // 1 = GX_LINES, 2 = GX_LINESTRIP, 3 = GX_POINTS
  u8 fogRangeEnabled : 1 = false;
  u8 remapsDepth : 1 = false; // the depth comes from UniformLayout::depthPlane
  u8 logicSource : 2 = 0;     // LogicSource
  u8 clipDisabled : 1 = false;
  u8 pad1 : 1 = 0;
  u8 zTextureOp : 2 = GX_ZT_DISABLE;
  u8 zTextureFormat : 2 = 0;
  u8 forceAlphaOne : 1 = false;
  u8 zTextureForFogOnly : 1 = false;
  u8 pad2 : 2 = 0;
  std::array<AttrConfig, MaxVtxAttr> attrs;
  std::array<TevSwap, MaxTevSwap> tevSwapTable;
  std::array<TevStage, MaxTevStages> tevStages;
  u32 tevStageCount = 0;
  std::array<ColorChannelConfig, MaxColorChannels> colorChannels;
  std::array<TcgConfig, MaxTexCoord> tcgs;
  AlphaCompare alphaCompare;
  std::array<IndStage, MaxIndStages> indStages{};
  u32 numIndStages = 0;

  bool writes_z_texture() const noexcept { return zTextureOp != GX_ZT_DISABLE && !zTextureForFogOnly; }
  bool writes_depth() const noexcept { return writes_z_texture() || remapsDepth; }

  void set_z_texture(const GXState& state) noexcept {
    // early depth uses geometry, but fog can still use the sampled depth.
    const bool skip = state.zCompLocBeforeTex && (!state.colorUpdate || state.fog.type == GX_FOG_NONE);
    zTextureOp = skip ? GX_ZT_DISABLE : state.zTextureOp;
    zTextureFormat = zTextureOp == GX_ZT_DISABLE ? 0 : state.zTextureFormat;
    zTextureForFogOnly = state.zCompLocBeforeTex && zTextureOp != GX_ZT_DISABLE;
  }

  bool operator==(const ShaderConfig& rhs) const { return memcmp(this, &rhs, sizeof(*this)) == 0; }
};
static_assert(std::has_unique_object_representations_v<ShaderConfig>);

// A stage's coordinate is also the base of the next stage when that stage adds the previous one.
inline bool tev_stage_feeds_add_prev(const ShaderConfig& config, u32 stageIdx) noexcept {
  return stageIdx + 1 < config.tevStageCount && config.tevStages[stageIdx + 1].indTexAddPrev;
}

inline bool tev_stage_uses_coord_state(const ShaderConfig& config, u32 stageIdx) noexcept {
  const auto& stage = config.tevStages[stageIdx];
  return stage.indTexMtxId != GX_ITM_OFF || stage.indTexWrapS != GX_ITW_OFF || stage.indTexWrapT != GX_ITW_OFF ||
         stage.indTexAddPrev || tev_stage_feeds_add_prev(config, stageIdx);
}

struct PipelineConfig;
struct PipelineOptions;

struct GXBindGroups {
  gfx::BindGroupRef textureBindGroup;
  // Cached by the bind group cache for as long as the frames recorded with it are in flight.
  WGPUBindGroup textureBindGroupHandle = nullptr;
};
// Output info from shader generation
struct ShaderInfo {
  std::bitset<MaxTexCoord> sampledTexCoords;
  std::bitset<MaxTextures> sampledTextures;
  std::bitset<MaxKColors> sampledKColors;
  std::bitset<MaxColorChannels / 2> sampledColorChannels;
  std::bitset<MaxTevRegs> loadsTevReg;
  std::bitset<MaxTevRegs> writesTevReg;
  std::bitset<MaxPTTexMtx> usesPTTexMtx;
  std::bitset<MaxVtxAttr> indexAttr;
  std::bitset<MaxIndStages> usedIndStages;
  std::bitset<MaxTextures> sampledIndTextures;
  // textures one draw blurs, by adding up reads at several places
  std::bitset<MaxTextures> blurredTextures;
  std::bitset<MaxIndTexMtxs> usedIndTexMtxs;
  u32 uniformSize = 0;
  bool usesFog : 1 = false;
  bool usesZTexture : 1 = false;
  bool remapsDepth : 1 = false;
  bool lightingEnabled : 1 = false;
  u8 lineMode : 2 = 0;
};
struct BindGroupRanges {
  std::array<gfx::Range, MaxIndexAttr> vaRanges{};
};
struct BlendFunc {
  GXBlendMode mode = GX_BM_NONE;
  GXBlendFactor src = GX_BL_ONE;
  GXBlendFactor dst = GX_BL_ZERO;
};
// clears what the mode ignores and turns logic ops into plain blends, all but the kinds of GX_LO_OR.
BlendFunc resolve_blend(GXBlendMode mode, GXBlendFactor src, GXBlendFactor dst, GXLogicOp op) noexcept;
constexpr GXBlendFactor efb_blend_factor(GXBlendFactor factor, bool hasAlpha) noexcept {
  if (!hasAlpha && factor == GX_BL_DSTALPHA) return GX_BL_ONE;
  if (!hasAlpha && factor == GX_BL_INVDSTALPHA) return GX_BL_ZERO;
  return factor;
}
wgpu::CompareFunction to_compare_function(GXCompare func);
wgpu::BlendState to_blend_state(GXBlendMode mode, GXBlendFactor src, GXBlendFactor dst, GXLogicOp op,
                                u32 dstAlpha, bool dualSource);
constexpr LogicSource logic_source(GXBlendMode mode, GXLogicOp op) noexcept {
  if (mode != GX_BM_LOGIC) {
    return LogicSource::Color;
  }
  switch (op) {
  case GX_LO_NOR:
  case GX_LO_EQUIV:
  case GX_LO_INVCOPY:
  case GX_LO_INVOR:
  case GX_LO_NAND:
    return LogicSource::Inverse;
  case GX_LO_INV:
  case GX_LO_SET:
    return LogicSource::Ones;
  default:
    return LogicSource::Color;
  }
}
// whether the op takes a draw of its own to invert what is there
constexpr bool inverts_destination(GXBlendMode mode, GXLogicOp op) noexcept {
  return mode == GX_BM_LOGIC && (op == GX_LO_REVOR || op == GX_LO_NAND);
}
// `config` must be default or hold the result of an earlier call: only what that one set is reset.
void populate_pipeline_config(PipelineConfig& config, GXPrimitive primitive, GXVtxFmt fmt) noexcept;
// UINT32_MAX without one
uint32_t normal_attachment(const gfx::RenderTargetLayout& layout) noexcept;
wgpu::RenderPipeline build_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout,
                                    const PipelineOptions& options, ArrayRef<wgpu::VertexBufferLayout> vtxBuffers,
                                    wgpu::ShaderModule shader, const char* label) noexcept;
std::string build_shader_source(const ShaderConfig& config, DstAlphaMode dstAlphaMode,
                                uint32_t normalAttachment = UINT32_MAX) noexcept;
wgpu::ShaderModule build_shader(const ShaderConfig& config, const gfx::RenderTargetLayout& layout,
                                DstAlphaMode dstAlphaMode) noexcept;
GXBindGroups build_bind_groups(const ShaderInfo& info) noexcept;

u8 comp_type_size(GXAttr attr, GXCompType type) noexcept;
u8 comp_cnt_count(GXAttr attr, GXCompCnt cnt) noexcept;

constexpr bool efb_has_alpha(GXPixelFmt format) noexcept { return format == GX_PF_RGBA6_Z24; }
// Drain deferred destruction on the GX FIFO thread.
void flush_texture_destructions();

} // namespace aurora::gx
