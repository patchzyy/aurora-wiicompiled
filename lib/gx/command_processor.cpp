#include "command_processor.hpp"

#include "../gfx/clear.hpp"
#include "../gfx/presentation.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/resources.hpp"
#include "../internal.hpp"
#include "dolphin/gd/GDGeometry.h"
#include "dolphin/gx/GXAurora.h"
#include "depth_plane.hpp"
#include "frame_interpolation.hpp"
#include "gx.hpp"
#include "pipeline.hpp"
#include "readback.hpp"
#include "regs.hpp"
#include "scissor.hpp"
#include "shader_info.hpp"
#include "texture.hpp"
#include "uber_shader.hpp"

#include <absl/container/flat_hash_map.h>
#include <aurora/dl.hpp>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace aurora::gx::fifo {
namespace {
constexpr Module Log{"aurora::gx::fifo"};

// Each primitive uses a prefix of one immutable index sequence. Keep the CPU copy
// for merged draws, whose later vertices need rebased indices.
struct IndexPatterns {
  std::vector<u16> indices;
  u32 quads, fan, strip, lines;

  IndexPatterns() {
    indices.reserve(8 * (size_t{1} << 16));
    const auto append = [this](u16 a, u16 b, u16 c) { indices.insert(indices.end(), {a, b, c}); };
    const auto begin = [this] {
      if (indices.size() % 2 != 0) {
        indices.push_back(0);
      }
      return static_cast<u32>(indices.size());
    };
    quads = begin();
    dl::expand_triangles(GX_QUADS, 65532, append);
    append(65532, 65533, 65534);
    fan = begin();
    dl::expand_triangles(GX_TRIANGLEFAN, UINT16_MAX, append);
    strip = begin();
    dl::expand_triangles(GX_TRIANGLESTRIP, UINT16_MAX, append);
    lines = begin();
    indices.insert(indices.end(), {0, 1, 3, 3, 2, 0});
  }

  std::span<const u16> pattern(GXPrimitive prim, u16 vertices) const {
    switch (prim) {
    case GX_QUADS:
      return {indices.data() + quads, size_t(vertices / 4) * 6 + (vertices % 4 == 3 ? 3 : 0)};
    case GX_TRIANGLEFAN:
    case GX_TRIANGLESTRIP:
      return {indices.data() + (prim == GX_TRIANGLEFAN ? fan : strip), (size_t(vertices) - 2) * 3};
    case GX_LINES:
    case GX_LINESTRIP:
    case GX_POINTS:
      return {indices.data() + lines, 6};
    default:
      FATAL("unsupported primitive type {}", static_cast<u32>(prim));
    }
  }
};

const IndexPatterns& index_patterns() {
  static const IndexPatterns patterns;
  return patterns;
}

constexpr size_t IndexBlock = 8;

// Appends a merged draw's indices at `out`, which needs room for a block past them.
u32 prepare_idx_buffer(u16*& out, GXPrimitive prim, u16 vtxStart, u16 vtxCount) noexcept {
  if (prim == GX_TRIANGLES) {
    std::iota(out, out + vtxCount, vtxStart);
    out += vtxCount;
    return vtxCount;
  }
  // whole blocks keep short strips free of loop overhead. a merged draw has too few vertices to use up its
  // pattern, so the last block still reads inside the table.
  const auto pattern = index_patterns().pattern(prim, vtxCount);
  for (size_t i = 0; i < pattern.size(); i += IndexBlock) {
    std::array<u16, IndexBlock> block;
    std::memcpy(block.data(), pattern.data() + i, sizeof(block));
    for (u16& index : block) {
      index += vtxStart;
    }
    std::memcpy(out + i, block.data(), sizeof(block));
  }
  out += pattern.size();
  return static_cast<u32>(pattern.size());
}

// GX FIFO opcodes - use CP_ prefix to avoid clashing with GXCommandList.h macros
constexpr u8 CP_CMD_NOP = GX_NOP;
constexpr u8 CP_CMD_LOAD_CP_REG = GX_LOAD_CP_REG;
constexpr u8 CP_CMD_LOAD_XF_REG = GX_LOAD_XF_REG;
constexpr u8 CP_CMD_LOAD_INDX_A = GX_LOAD_INDX_A;
constexpr u8 CP_CMD_LOAD_INDX_B = GX_LOAD_INDX_B;
constexpr u8 CP_CMD_LOAD_INDX_C = GX_LOAD_INDX_C;
constexpr u8 CP_CMD_LOAD_INDX_D = GX_LOAD_INDX_D;
constexpr u8 CP_CMD_CALL_DL = GX_CMD_CALL_DL;
constexpr u8 CP_CMD_INVAL_VTX = GX_CMD_INVL_VC;
constexpr u8 CP_CMD_LOAD_BP_REG = GX_LOAD_BP_REG & GX_OPCODE_MASK;

// Primitive type mask
constexpr u8 CP_OPCODE_MASK = GX_OPCODE_MASK;
constexpr u8 CP_VAT_MASK = GX_VAT_MASK;

struct FogRangeLutKey {
  std::array<u16, 10> rangeK;
  f32 rangeCenter;
  f32 renderWidth;
  u32 targetWidth;

  bool operator==(const FogRangeLutKey&) const = default;
};

struct FogRangeLutEntry {
  FogRangeLutKey key;
  std::vector<f32> factors;
};

constexpr size_t MaxFogRangeLuts = 32;
std::vector<FogRangeLutEntry> sFogRangeLuts;

// what a pipeline config resolves to on one render target layout.
struct DrawPipeline {
  ShaderInfo shaderInfo{};
  gfx::PipelineRef ref{};
  gfx::PipelineRef uberRef = 0; // looked up once a draw needs it
  bool ready = false;
};

struct DrawCache {
  uint64_t targetLayoutKey = 0;
  PipelineConfig config{};
  // the pipeline cache never drops a pipeline while it runs, so these stay valid until it shuts down.
  absl::flat_hash_map<HashType, std::unique_ptr<DrawPipeline>> pipelines;
  DrawPipeline* pipeline = nullptr;
  GXBindGroups bindGroups{};
  uint64_t bindGeneration = 0;
  CopyPass copyPass = CopyPass::Normal;
  gfx::ClipRect copyArea{};
  bool texturesResolved = false; // since the uniform block was built
  GXVtxFmt fmt = GX_MAX_VTXFMT;
  u8 lineMode = 0;
  gfx::Range uniformRange{};
  gfx::Range fogRange{};
  FogRangeLutKey fogRangeKey{};
  bool hasFogRange = false;
  // storage word of the ubershader config pushed for each pipeline this frame.
  absl::flat_hash_map<gfx::PipelineRef, u32> uberConfigs;
  GXVtxFmt lastDrawFmt = GX_MAX_VTXFMT;
  // Frame interpolation state of the cached uniform block.
  uint32_t blendedDraw = UINT32_MAX;
  u32 interpCurrentMatrix = 0;
  bool interpRecorded = false;
  std::array<uint64_t, MaxPnMtx> matrixSources{};

  bool same_sources() const noexcept {
    if (!interpRecorded || !frame_interpolation_active()) return true;
    for (size_t i = 0; i < MaxPnMtx; ++i) {
      if (matrixSources[i] != g_gxState.pnMtxSources[i].address) return false;
    }
    return true;
  }
  // The block's draw consists of quads that belong to objects (see GXSetVertexOwner).
  bool owned = false;
  bool direct = false;
};
DrawCache sDrawCache;

// Device offsets remain valid until the storage buffer wraps or the vertex cache is invalidated.
struct StagedArray {
  u32 size = 0;
  uint64_t generation = AURORA_GUEST_WRITE_UNTRACKED;
  gfx::Range range{};
};
absl::flat_hash_map<const void*, StagedArray> sStagedArrays;

// Reuses the staged copy of `array` when the guest has not written to it since. The
// generation sums granule counters, so it is compared over the exact staged span.
void resolve_staged_array(AttrArray& array) noexcept {
  if (array.cachedRange.size != 0 || sStagedArrays.empty()) {
    return;
  }
  const auto it = sStagedArrays.find(array.data);
  if (it == sStagedArrays.end()) {
    return;
  }
  auto& staged = it->second;
  // sample the longer range first so a racing prefix write cannot validate stale data.
  const bool growing = array.size > staged.size;
  const auto nextGeneration = growing ? gfx::presentation::guest_write_generation(array.data, array.size)
                                      : staged.generation;
  const uint64_t generation = gfx::presentation::guest_write_generation(array.data, staged.size);
  if (generation == AURORA_GUEST_WRITE_UNTRACKED || generation != staged.generation) {
    sStagedArrays.erase(it);
    return;
  }
  if (growing) {
    if (nextGeneration == AURORA_GUEST_WRITE_UNTRACKED ||
        !gfx::extend_storage_array(staged.range, staged.size, static_cast<const u8*>(array.data), array.size)) {
      return;
    }
    staged.size = array.size;
    staged.generation = nextGeneration;
  }
  array.cachedRange = {staged.range.offset, staged.size};
}

void stage_array(AttrArray& array, u32 capacity) noexcept {
  const uint64_t generation = gfx::presentation::guest_write_generation(array.data, array.size);
  const auto range = gfx::push_storage_array(static_cast<const u8*>(array.data), array.size, capacity);
  array.cachedRange = {range.offset, std::min(range.size, array.size)};
  if (generation != AURORA_GUEST_WRITE_UNTRACKED && range.size != 0) {
    sStagedArrays.insert_or_assign(array.data, StagedArray{array.size, generation, range});
  }
}
BlendedFields sBlendedFields;

struct PnMtxUsage {
  uint16_t mask = 0;
  HashType topologySignature = 0;
};

// Position matrix slots a draw reads, and a hash of its per-vertex matrix-index stream.
PnMtxUsage pn_mtx_usage(const uint8_t* vertices, uint16_t vtxCount, uint32_t vtxStride, bool needTopology) noexcept {
  if (g_gxState.vtxDesc[GX_VA_PNMTXIDX] != GX_DIRECT) {
    return {.mask = static_cast<uint16_t>(1u << std::min<uint32_t>(g_gxState.currentPnMtx, MaxPnMtx - 1))};
  }
  // merged draws only extend the mask. hash the same row stream in batches for a new block.
  std::optional<Hasher> topology;
  if (needTopology) topology.emplace().update(vtxCount);
  std::array<uint8_t, 256> rows;
  uint16_t mask = 0;
  for (size_t first = 0; first < vtxCount; first += rows.size()) {
    const size_t count = std::min(rows.size(), vtxCount - first);
    for (size_t i = 0; i < count; ++i) {
      const uint8_t row = vertices[(first + i) * vtxStride] & 0x3fu;
      rows[i] = row;
      if (const uint32_t index = row / 3u; index < MaxPnMtx) {
        mask |= static_cast<uint16_t>(1u << index);
      }
    }
    if (topology) topology->update(rows.data(), count);
  }
  return {.mask = mask, .topologySignature = topology ? static_cast<HashType>(topology->digest()) : 0};
}

// Mesh identity: vertex data without the matrix-index bytes, which only select palette slots,
// plus the arrays indexed attributes read from.
HashType draw_geometry_signature(const uint8_t* vertices, uint16_t vtxCount, uint32_t vtxStride, GXVtxFmt fmt) noexcept {
  Hasher hasher;
  hasher.update(vtxCount);
  hasher.update(vtxStride);
  uint32_t matrixPrefix = 0;
  for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
    matrixPrefix += g_gxState.vtxDesc[i] != GX_NONE ? 1 : 0;
  }
  matrixPrefix = std::min(matrixPrefix, vtxStride);
  if (matrixPrefix == 0) {
    hasher.update(vertices, static_cast<size_t>(vtxCount) * vtxStride);
  } else {
    for (uint16_t vertex = 0; vertex < vtxCount; ++vertex) {
      hasher.update(vertices + static_cast<size_t>(vertex) * vtxStride + matrixPrefix, vtxStride - matrixPrefix);
    }
  }
  const bool skin = interleaved_skin(g_gxState, fmt);
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (g_gxState.vtxDesc[i] != GX_INDEX8 && g_gxState.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    const auto& array = g_gxState.arrays[i];
    hasher.update(static_cast<uint32_t>(i));
    if (!skin || i > GX_VA_NRM) {
      hasher.update(reinterpret_cast<uintptr_t>(array.data));
    }
    hasher.update(array.stride);
  }
  return static_cast<HashType>(hasher.digest());
}

FogRangeLutKey fog_range_lut_key() noexcept {
  const auto& state = g_gxState.fog;
  const f32 logicalWidth = std::max(g_gxState.logicalViewport.width, 1.f);
  const f32 renderWidth = std::max(g_gxState.renderViewport.width, 1.f);
  return {
      .rangeK = state.rangeK,
      .rangeCenter = ((static_cast<f32>(state.rangeCenter) - g_gxState.logicalViewport.left) / logicalWidth) * 2.f -
                     1.f + (g_gxState.renderViewport.left / renderWidth) * 2.f,
      .renderWidth = renderWidth,
      .targetWidth = gfx::get_render_target_size().x,
  };
}

std::vector<f32> build_fog_range_lut(const FogRangeLutKey& key) {
  std::array<f32, 10> rangeK;
  for (u32 i = 0; i < rangeK.size(); ++i) {
    const u32 source = (i & ~1u) | (1u - (i & 1u));
    rangeK[i] = static_cast<f32>(key.rangeK[source]) / 64.f;
  }

  std::vector<f32> lut(key.targetWidth);
  for (u32 x = 0; x < key.targetWidth; ++x) {
    const f32 screenX = ((static_cast<f32>(x) + 0.5f) / key.renderWidth) * 2.f - 1.f;
    const f32 offset = screenX - key.rangeCenter;
    const f32 rangeIndex = std::clamp(9.f - std::abs(offset) * 9.f, 0.f, 9.f);
    const u32 lower = static_cast<u32>(rangeIndex);
    const u32 upper = std::min(lower + 1, 9u);
    const f32 fraction = rangeIndex - static_cast<f32>(lower);
    const f32 k = std::max(rangeK[lower] * (1.f - fraction) + rangeK[upper] * fraction, 0.000001f);
    lut[x] = std::sqrt(offset * offset + k * k) / k;
  }
  return lut;
}

const std::vector<f32>& resolve_fog_range_lut(const FogRangeLutKey& key) {
  for (const auto& entry : sFogRangeLuts) {
    if (entry.key == key) {
      return entry.factors;
    }
  }
  if (sFogRangeLuts.size() == MaxFogRangeLuts) {
    sFogRangeLuts.erase(sFogRangeLuts.begin());
  }
  sFogRangeLuts.emplace_back(FogRangeLutEntry{key, build_fog_range_lut(key)});
  return sFogRangeLuts.back().factors;
}

gfx::Range push_fog_range_lut(const FogRangeLutKey& key) {
  const auto& lut = resolve_fog_range_lut(key);
  return gfx::push_storage(reinterpret_cast<const u8*>(lut.data()), lut.size() * sizeof(f32));
}

// TEV stages past the count always hold their defaults, so the key skips them.
HashType draw_pipeline_key(const PipelineConfig& config, uint64_t targetLayoutKey) noexcept {
  const auto& shader = config.shaderConfig;
  const auto* begin = reinterpret_cast<const u8*>(&config);
  const auto* stagesEnd = reinterpret_cast<const u8*>(shader.tevStages.data() + shader.tevStageCount);
  const auto* rest = reinterpret_cast<const u8*>(&shader.tevStageCount);
  // seeding a hash of more than 240 bytes is slow, so the parts are hashed on their own.
  const std::array<HashType, 2> parts{xxh3_hash_s(begin, stagesEnd - begin),
                                      xxh3_hash_s(rest, begin + sizeof(config) - rest)};
  return xxh3_hash(targetLayoutKey, xxh3_hash(parts));
}

u32 resolve_uber_config(DrawCache& cache) {
  const auto [it, inserted] = cache.uberConfigs.try_emplace(cache.pipeline->ref, NoUberConfig);
  if (inserted) {
    it->second = gfx::push_storage(build_uber_config(cache.config.shaderConfig, cache.pipeline->shaderInfo)).offset /
                 sizeof(u32);
  }
  return it->second;
}

// room for what a draw may push besides its arrays: a fog range LUT (one float per pixel column) and its
// ubershader config.
constexpr size_t DrawStateReserve = 16384 * sizeof(f32) + sizeof(UberConfig);
constexpr size_t DrawStateAllocations = 2;

// The staging buffers have a fixed size per frame. A frame that would overflow them skips its remaining
// large draws and renders incomplete, instead of aborting the process.
bool prepare_draw_staging(size_t vertBytes, size_t indexBytes) noexcept {
  size_t storageBytes = DrawStateReserve;
  struct Upload {
    AttrArray* array;
    u32 capacity;
  };
  Upload uploads[GX_VA_TEX7 - GX_VA_POS + 1];
  size_t count = 0;
  size_t spare = 0;
  auto& state = g_gxState;
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    // Arrays already staged this frame need no new storage.
    auto& array = state.arrays[i];
    resolve_staged_array(array);
    if (array.cachedRange.size == 0) {
      // successive lists often reference longer prefixes of the same array.
      // limit spare space so a large array cannot take the rest of the frame.
      constexpr u32 maxSpare = 64 * 1024;
      const bool growing = array.size <= gfx::StorageBufferSize && sStagedArrays.contains(array.data);
      const u32 capacity = growing ? std::min(std::bit_ceil(array.size), array.size + maxSpare) : array.size;
      uploads[count++] = {&array, capacity};
      storageBytes += array.size;
      spare += capacity - array.size;
    }
  }
  // leave room for a late resolve after the last draw.
  const auto fits = [&](size_t bytes) {
    return gfx::draw_space_available(vertBytes, indexBytes, bytes, count + DrawStateAllocations, 2 * MaxUniformSize);
  };
  const bool reserve = fits(storageBytes + spare);
  if (reserve || (spare && fits(storageBytes))) {
    for (size_t i = 0; i < count; ++i) {
      auto& [array, capacity] = uploads[i];
      if (i) resolve_staged_array(*array);
      if (!array->cachedRange.size) stage_array(*array, reserve ? capacity : array->size);
    }
    return true;
  }
  static u64 sSkippedDraws = 0;
  if (sSkippedDraws++ % 1000 == 0) {
    Log.warn("The frame's staging buffers are full; skipping draws ({} skipped so far)", sSkippedDraws);
  }
  return false;
}

// Whether the draw about to be recorded hides what is behind it.
bool is_solid() noexcept {
  const auto& state = g_gxState;
  if (!state.depthCompare || !state.depthUpdate) {
    return false;
  }
  switch (state.blendMode) {
  case GX_BM_BLEND:
    return state.blendFacSrc == GX_BL_ONE && state.blendFacDst == GX_BL_ZERO;
  case GX_BM_LOGIC:
    return state.blendOp == GX_LO_COPY;
  case GX_BM_SUBTRACT:
    return false;
  default:
    return true;
  }
}

u8 line_mode_for_prim(GXPrimitive prim) noexcept {
  switch (prim) {
  case GX_LINES:
    return 1;
  case GX_LINESTRIP:
    return 2;
  case GX_POINTS:
    return 3;
  default:
    return 0;
  }
}
} // namespace

// these return the reader past the command, so the decode loop can keep its own in registers.
static ByteReader handle_draw(u8 cmd, ByteReader reader) noexcept;
static ByteReader handle_aurora(ByteReader reader) noexcept;

ProcessResult process(const u8* data, u32 size) noexcept {
  ZoneScoped;
  ByteReader reader{{data, size}};

  while (!reader.empty()) {
    const u8 cmd = reader.read<u8>();
    u8 opcode = cmd & CP_OPCODE_MASK;

    switch (opcode) {
    case CP_CMD_NOP:
      continue;

    case CP_CMD_LOAD_BP_REG: {
      const u32 value = reader.read<u32>();
      handle_bp(value);
      if (reg_get(value, 8, 24) == 0x48) {
        return {static_cast<u32>(reader.offset()), false, true, static_cast<u16>(value)};
      }
      // only this value raises the finish interrupt
      if (reg_get(value, 8, 24) == GX_BP_REG_DRAWDONE && reg_get(value, 8, 0) == 2) {
        return {static_cast<u32>(reader.offset()), true};
      }
      break;
    }

    case CP_CMD_LOAD_CP_REG: {
      const u8 addr = reader.read<u8>();
      handle_cp(addr, reader.read<u32>());
      break;
    }

    case CP_CMD_LOAD_XF_REG: {
      const u32 header = reader.read<u32>();
      const u32 count = ((header >> 16) & 0xFFFF) + 1;
      const u16 addr = header & 0xFFFF;
      handle_xf(addr, reader.take(count * sizeof(u32)));
      break;
    }

    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: {
      ZoneScopedN("LOAD_INDX");
      const u32 arrayType = GX_POS_MTX_ARRAY + (opcode - CP_CMD_LOAD_INDX_A) / 0x08;
      const u16 srcArrayIdx = reader.read<u16>();
      const u16 addrLen = reader.read<u16>();

      const u16 len = (addrLen >> 12) + 1;
      const u16 dstAddr = addrLen & 0x0FFF;
      auto const& array = g_gxState.arrays[arrayType];
      const u32 srcOffset = static_cast<u32>(srcArrayIdx) * array.stride;
      const u32 srcSize = static_cast<u32>(len) * sizeof(u32);
      if (array.data == nullptr || srcOffset > array.size || srcSize > array.size - srcOffset) {
        static int sLogged = 0;
        if (sLogged < 16) {
          ++sLogged;
          Log.warn("Skipping indexed XF load outside array {}: offset={}, size={}, array size={}", arrayType,
                   srcOffset, srcSize, array.data != nullptr ? array.size : 0);
        }
        break;
      }
      auto const* srcData = static_cast<const u8*>(array.data) + srcOffset;
      if (!copy_xf_data(dstAddr, srcData, len, array.le ? std::endian::little : std::endian::big)) {
#ifndef NDEBUG
        Log.debug("Unimplemented indexed XF load (opcode 0x{:02X}, dstAddr=%04x)", opcode, dstAddr);
#endif
      } else if (opcode == CP_CMD_LOAD_INDX_A && len == 12 && dstAddr % 12 == 0 && dstAddr / 12 < MaxPnMtx) {
        g_gxState.pnMtxSources[dstAddr / 12] = {.address = g_gxState.pnMtxArrayObject != 0
                                                               ? object_matrix(g_gxState.pnMtxArrayObject, srcArrayIdx)
                                                               : reinterpret_cast<uintptr_t>(srcData)};
      }
      break;
    }

    case CP_CMD_CALL_DL: {
      // Call display list: 8 bytes (address + size)
      Log.warn("Ignoring nested GX_CMD_CALL_DL");
      reader.skip(8);
      break;
    }

    case CP_CMD_INVAL_VTX: {
      clear_staged_arrays();
      g_gxState.dirty |= DirtyImmediates;
      break;
    }

    case GX_AURORA: {
      reader = handle_aurora(reader);
      break;
    }

    // Draw commands: 0x80-0xBF
    case GX_DRAW_QUADS:
    case GX_DRAW_TRIANGLES:
    case GX_DRAW_TRIANGLE_STRIP:
    case GX_DRAW_TRIANGLE_FAN:
    case GX_DRAW_LINES:
    case GX_DRAW_LINE_STRIP:
    case GX_DRAW_POINTS: {
      reader = handle_draw(cmd, reader);
      break;
    }

    default:
      // Check if it's a draw command (0x80-0xBF range)
      if (cmd >= 0x80) {
        reader = handle_draw(cmd, reader);
      } else {
        // Hex dump surrounding bytes for debugging
        {
          const size_t pos = reader.offset();
          size_t dumpStart = (pos > 17) ? pos - 17 : 0;
          size_t dumpEnd = (pos + 16 < size) ? pos + 16 : size;
          std::string hex;
          for (size_t i = dumpStart; i < dumpEnd; i++) {
            if (i == pos - 1)
              hex += fmt::format("[{:02x}]", data[i]);
            else
              hex += fmt::format(" {:02x}", data[i]);
          }
          static int sLogged = 0;
          if (sLogged < 16) {
            ++sLogged;
            Log.warn("command_processor: unknown opcode 0x{:02X} at pos {}, skipping the rest of the buffer",
                     cmd, reader.offset() - 1);
            Log.warn("  hex dump (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
          }
        }
        reader.skip(reader.remaining());
      }
      break;
    }
  }
  return {size, false};
}

static void handle_draw_overrun(size_t totalVtxBytes, ByteReader& reader) noexcept {
  static int sLogged = 0;
  if (sLogged >= 64) {
    reader.skip(reader.remaining());
    return;
  }
  ++sLogged;
  // Hex dump around the draw command for debugging
  const size_t pos = reader.offset();
  const size_t size = reader.size();
  const u8* data = reader.data();
  size_t cmdPos = pos - 2 - 1; // opcode byte position (before vtxCount and pos++)
  size_t dumpStart = (cmdPos > 16) ? cmdPos - 16 : 0;
  size_t dumpEnd = (cmdPos + 32 < size) ? cmdPos + 32 : size;
  std::string hex;
  for (size_t i = dumpStart; i < dumpEnd; i++) {
    if (i == cmdPos)
      hex += fmt::format("[{:02x}]", data[i]);
    else
      hex += fmt::format(" {:02x}", data[i]);
  }
  Log.warn("draw vertex data overrun: need {} bytes at pos {}, have {}; skipping the rest of the buffer",
           totalVtxBytes, pos, reader.remaining());
  Log.warn("  hex dump around draw cmd (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
  reader.skip(reader.remaining());
}

// Vertices a primitive actually uses: incomplete trailing primitives are never drawn, so they
// cannot join a later merged draw either.
static u16 usable_vertex_count(GXPrimitive prim, u16 vtxCount) noexcept {
  switch (prim) {
  case GX_QUADS:
    return vtxCount % 4 == 3 ? vtxCount : vtxCount - vtxCount % 4;
  case GX_TRIANGLES:
    return vtxCount - vtxCount % 3;
  case GX_TRIANGLESTRIP:
  case GX_TRIANGLEFAN:
    return vtxCount >= 3 ? vtxCount : 0;
  case GX_LINES:
    return vtxCount - vtxCount % 2;
  case GX_LINESTRIP:
    return vtxCount >= 2 ? vtxCount : 0;
  default:
    return vtxCount;
  }
}

static u32 calc_vtx_size(GXVtxFmt fmt) noexcept {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT: {
      const auto attr = static_cast<GXAttr>(i);
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    }
    case GX_INDEX8:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 6 : 2;
      break;
    }
  }
  g_gxState.lastVtxFmt = fmt;
  g_gxState.lastVtxSize = vtxSize;
  return vtxSize;
}

static void record_quads(u64 owner, std::span<const u8> data, u32 stride, u32 offset) noexcept {
  const u32 bytes = 4 * stride;
  while (data.size() >= bytes && bytes) {
    record_interpolation_quad(owner, data.first(bytes), offset);
    data = data.subspan(bytes);
    offset += bytes;
  }
}

static bool fills_view(GXVtxFmt fmt, std::span<const u8> data, u32 stride, const void* indexData) noexcept;

// read the command stream instead of the write-combined staging buffer
static void push_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const u8* vertexData, gfx::Range vertRange,
                         gfx::Range idxRange, u32 numIndices, const void* indexData,
                         std::optional<u64> owner = std::nullopt, bool direct = false) noexcept {
  auto& state = g_gxState;
  auto& cache = sDrawCache;

  DrawImmediateData immediates{.vtxStart = vertRange.offset, .currentPnMtx = state.currentPnMtx};
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    immediates.arrayStart[i - GX_VA_POS] = state.arrays[i].cachedRange.offset;
  }

  const u8 lineMode = line_mode_for_prim(prim);
  const auto* previous = cache.pipeline;
  const auto targetLayoutKey = gfx::get_render_target_layout().key;
  const bool pipelineValid = cache.pipeline != nullptr && (state.dirty & DirtyPipeline) == 0 && cache.fmt == fmt &&
                             cache.lineMode == lineMode && cache.targetLayoutKey == targetLayoutKey;
  if (!pipelineValid) {
    populate_pipeline_config(cache.config, prim, fmt);
    auto& pipeline = cache.pipelines[draw_pipeline_key(cache.config, targetLayoutKey)];
    if (!pipeline) {
      pipeline = std::make_unique<DrawPipeline>(DrawPipeline{
          .shaderInfo = build_shader_info(cache.config.shaderConfig),
          .ref = gfx::pipeline_ref(cache.config),
      });
    }
    cache.pipeline = pipeline.get();
    cache.targetLayoutKey = targetLayoutKey;
    cache.fmt = fmt;
    cache.lineMode = lineMode;
    state.dirty &= ~DirtyPipeline;
    if (previous == nullptr || previous->shaderInfo.sampledTextures != pipeline->shaderInfo.sampledTextures ||
        previous->shaderInfo.sampledIndTextures != pipeline->shaderInfo.sampledIndTextures ||
        previous->shaderInfo.blurredTextures != pipeline->shaderInfo.blurredTextures) {
      cache.bindGeneration = 0;
    }
  }
  auto& pipeline = *cache.pipeline;
  const auto& shaderInfo = pipeline.shaderInfo;

  const auto copyPass = texture::copy_pass(prim, vtxCount);
  const bool bindGroupsValid = (state.dirty & DirtyTextures) == 0 &&
      cache.bindGeneration == texture::current_bind_generation() && cache.copyPass == copyPass &&
      (copyPass == CopyPass::Normal || cache.copyArea == state.logicalScissor);
  if (!bindGroupsValid) {
    const auto prevBindGroup = cache.bindGroups.textureBindGroup;
    resolve_sampled_textures(shaderInfo, copyPass);
    cache.copyPass = copyPass;
    cache.copyArea = state.logicalScissor;
    cache.bindGroups = build_bind_groups(shaderInfo);
    cache.bindGeneration = texture::current_bind_generation();
    cache.texturesResolved = true;
    state.dirty &= ~DirtyTextures;
    // For texture_size_bias uniform
    if (cache.bindGroups.textureBindGroup != prevBindGroup) {
      state.dirty |= DirtyUniform;
    }
  }

  const bool interpolate = frame_interpolation_active();
  // a new pipeline can keep the block if it reads the same state. texture sizes and LOD biases also change
  // without a new bind group, and an interpolated block belongs to the pipeline it was recorded with.
  if (!pipelineValid && (previous == nullptr || cache.texturesResolved || interpolate || cache.interpRecorded ||
                         !same_uniform_block(previous->shaderInfo, shaderInfo))) {
    state.dirty |= DirtyUniform;
  }
  const bool indexedMatrices = state.vtxDesc[GX_VA_PNMTXIDX] != GX_NONE;
  bool uniformValid = (state.dirty & DirtyUniform) == 0 && cache.uniformRange.size != 0 && cache.same_sources();
  // A block holds one interpolated live matrix, so each live matrix gets its own block.
  if (interpolate && uniformValid && cache.interpRecorded && !indexedMatrices &&
      cache.interpCurrentMatrix != state.currentPnMtx) {
    uniformValid = false;
  }
  // The number that finds a draw's block in a picture in between finds its vertices as well.
  if (owner || cache.owned) {
    uniformValid = false;
  }
  PnMtxUsage usage{};
  const uint8_t* vertices = nullptr;
  uint32_t vtxStride = 0;
  if (interpolate && vtxCount != 0) {
    vertices = vertexData;
    vtxStride = vertRange.size / vtxCount;
    usage = pn_mtx_usage(vertices, vtxCount, vtxStride, !uniformValid);
  }
  if (!uniformValid) {
    const bool recordInterpolation = interpolate && vertices != nullptr;
    auto uniform = recordInterpolation ? map_interpolation_uniform(shaderInfo.uniformSize) : ByteBuffer{};
    cache.uniformRange = recordInterpolation ? build_uniform(shaderInfo, cache.config.shaderConfig,
                                                             uniform, sBlendedFields)
                                             : build_uniform(shaderInfo);
    state.dirty &= ~DirtyUniform;
    cache.texturesResolved = false;
    cache.blendedDraw = UINT32_MAX;
    cache.interpRecorded = false;
    cache.owned = false;
    cache.direct = false;
    if (recordInterpolation) {
      const size_t projectionOffset = 16 + (shaderInfo.lineMode != 0 ? 16 : 0);
      const size_t positionOffset = projectionOffset + sizeof(Mat4x4<float>);
      const size_t normalOffset = positionOffset + sizeof(Mat3x4<float>) * (MaxPnMtx + MaxTexMtx);
      Mat4x4<float> projection;
      std::memcpy(&projection, uniform.data() + projectionOffset, sizeof(projection));

      const HashType drawShape = static_cast<HashType>(owner ? 4 : vtxCount) | (static_cast<HashType>(prim) << 16) |
                                 (static_cast<HashType>(fmt) << 24);
      cache.blendedDraw = record_interpolation_draw(
          InterpolatedDraw{
              .identity = make_interpolation_draw_identity(
                  draw_geometry_signature(vertices, vtxCount, vtxStride, fmt), xxh3_hash(pipeline.ref, drawShape),
                  xxh3_hash(cache.bindGroups.textureBindGroup), usage.topologySignature),
              .projection = projection,
              .usedPnMtxMask = usage.mask,
              .vertices = vtxCount,
              .solid = is_solid(),
              .flat = state.projType != GX_PERSPECTIVE,
              .owned = owner.has_value(),
              .frozenDepth = shaderInfo.remapsDepth && frozen_depth(state),
              .fillsView = vtxCount == 4 && lineMode == 0 && numIndices == 6 && !indexedMatrices &&
                           state.projType == GX_PERSPECTIVE &&
                           fills_view(fmt, {vertices, size_t{vtxCount} * vtxStride}, vtxStride, indexData),
              .textures = cache.bindGroups.textureBindGroupHandle,
          },
          InterpolatedUniformLayout{
              .uniformSize = cache.uniformRange.size,
              .stagedOffset = cache.uniformRange.offset,
              .projectionOffset = projectionOffset,
              .positionOffset = positionOffset,
              .normalOffset = normalOffset,
              .fields = &sBlendedFields,
              .currentMatrix = std::min<size_t>(state.currentPnMtx, MaxPnMtx - 1),
              .indexedMatrices = indexedMatrices,
          });
      cache.interpRecorded = true;
      for (size_t i = 0; i < MaxPnMtx; ++i) cache.matrixSources[i] = state.pnMtxSources[i].address;
      cache.interpCurrentMatrix = state.currentPnMtx;
      if (owner) {
        cache.owned = true;
        record_quads(*owner, {vertices, size_t{vtxCount} * vtxStride}, vtxStride, vertRange.offset);
      } else if (direct) {
        cache.direct = true;
        record_direct_vertices(prim, cache.config.shaderConfig.attrs[GX_VA_POS], vtxCount,
                               {vertices, size_t{vtxCount} * vtxStride}, vertRange.offset);
      }
    }
  } else if (interpolate && cache.interpRecorded && vertices != nullptr) {
    // a shared block has no single vertex range. the extended count rules out a partial replay
    cache.direct = direct;
    extend_interpolation_draw(usage.mask, vtxCount);
  }
  if (cache.config.shaderConfig.fogRangeEnabled) {
    const auto key = fog_range_lut_key();
    if (!cache.hasFogRange || cache.fogRangeKey != key) {
      cache.fogRange = push_fog_range_lut(key);
      cache.fogRangeKey = key;
      cache.hasFogRange = true;
    }
  }
  immediates.fogRangeBase = cache.fogRange.offset / sizeof(u32);

  const auto shaderMode = aurora_get_shader_mode();
  if (shaderMode == AURORA_SHADER_MODE_AUTO && !pipeline.ready) {
    pipeline.ready = gfx::is_pipeline_ready(pipeline.ref);
  }
  const bool usesUber =
      shaderMode == AURORA_SHADER_MODE_UBER || (shaderMode == AURORA_SHADER_MODE_AUTO && !pipeline.ready);
  if (usesUber) {
    if (pipeline.uberRef == 0) {
      pipeline.uberRef = gfx::find_uber_pipeline(cache.config, gfx::get_render_target_layout());
    }
    immediates.uberConfig = resolve_uber_config(cache);
  }

  state.dirty &= ~DirtyImmediates;

  uint16_t instanceCount = 1;
  if (prim == GX_LINES) {
    instanceCount = vtxCount / 2;
  } else if (prim == GX_LINESTRIP) {
    instanceCount = vtxCount - 1;
  } else if (prim == GX_POINTS) {
    instanceCount = vtxCount;
  }
  u32 logicBatchSize = 1;
  if (inverts_destination(state.blendMode, state.blendOp))
    UNLIKELY {
      const std::span indices{static_cast<const u8*>(indexData), size_t{numIndices} * sizeof(u16)};
      logicBatchSize = lineMode != 0 ? 2 : logic_batch_size(fmt, {vertexData, vertRange.size}, vtxCount, indices);
    }
  cache.lastDrawFmt = fmt;
  gfx::push_draw_command(DrawData{
      .pipeline = shaderMode == AURORA_SHADER_MODE_UBER ? pipeline.uberRef : pipeline.ref,
      .uberPipeline = usesUber ? pipeline.uberRef : 0,
      .textureBindGroup = cache.bindGroups.textureBindGroupHandle,
      .vertRange = vertRange,
      .idxRange = idxRange,
      .uniformOffset = cache.uniformRange.offset,
      .logicBatchSize = logicBatchSize,
      .blendedDraw = cache.blendedDraw,
      .interpVertices = interpolate && cache.interpRecorded && !indexedMatrices
                            ? record_interpolated_vertices(fmt)
                            : InterpolatedVertices{},
      .immediateData = immediates,
      .vtxCount = vtxCount,
      .instanceCount = instanceCount,
      .indexCount = numIndices,
      .dstAlpha = state.dstAlpha,
  });
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, const u8* vertexData,
                                 gfx::Range vertRange, std::optional<u64> owner, bool direct) noexcept {
  ZoneScoped;
  std::span<const u16> indices;
  gfx::Range idxRange;

  if (prim != GX_TRIANGLES) {
    const auto& patterns = index_patterns();
    indices = patterns.pattern(prim, vtxCount);
    idxRange.offset = static_cast<u32>(gfx::IndexBufferSize + (indices.data() - patterns.indices.data()) * sizeof(u16));
    idxRange.size = static_cast<u32>(indices.size_bytes());
  }

  push_gx_draw(prim, fmt, vtxCount, vertexData, vertRange, idxRange, static_cast<u32>(indices.size()), indices.data(),
               owner, direct);
}

// Whether interpolation can move the corners of a quad: they are complete in the vertices.
static bool has_own_corners(GXVtxFmt fmt) noexcept {
  const auto& position = g_gxState.vtxFmts[fmt].attrs[GX_VA_POS];
  for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
    if (g_gxState.vtxDesc[i] != GX_NONE) {
      return false;
    }
  }
  return g_gxState.vtxDesc[GX_VA_POS] == GX_DIRECT && position.type == GX_F32 && position.cnt == GX_POS_XYZ;
}

static bool billboard_state() noexcept {
  const auto& state = g_gxState;
  return state.projType == GX_PERSPECTIVE && state.blendMode == GX_BM_BLEND && !is_solid() &&
         state.currentPnMtx < MaxPnMtx && in_view_space(state.pnMtx[state.currentPnMtx].pos);
}

static bool billboard_batch(ByteReader reader, u32 stride, u16 count) noexcept {
  if (count % 4 != 0) return false;
  for (u32 i = 0; i < count; ++i) {
    reader.skip(i ? stride - sizeof(float) : 2 * sizeof(float));
    const float depth = reader.read<float>();
    if (!std::isfinite(depth) || depth >= 0.f) return false;
  }
  return true;
}

// Reads where a draw's vertices end up in clip space.
class ClipPositions {
public:
  ClipPositions(GXVtxFmt fmt, std::span<const u8> data, u32 stride) noexcept
  : m_mode{g_gxState.vtxDesc[GX_VA_POS]}
  , m_pos{g_gxState.vtxFmts[fmt].attrs[GX_VA_POS]}
  , m_array{g_gxState.arrays[GX_VA_POS]}
  , m_data{data}
  , m_stride{stride} {
    if (!stride || m_mode == GX_NONE || m_pos.type > GX_F32) return;
    for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) m_offset += g_gxState.vtxDesc[i] != GX_NONE;
    m_width = 1u << (m_pos.type / 2);
    m_size = (m_pos.cnt == GX_POS_XYZ ? 3 : 2) * m_width;
    if (m_offset + (m_mode == GX_DIRECT ? m_size : m_mode == GX_INDEX8 ? 1u : 2u) > stride) return;
    m_endian = m_mode != GX_DIRECT && m_array.le ? std::endian::little : std::endian::big;
    if (m_pos.type != GX_F32 && m_pos.frac != 0) m_scale = std::ldexp(1.f, -m_pos.frac);
    m_count = data.size() / stride;
  }

  size_t size() const noexcept { return m_count; }

  bool direct_xy(size_t index, float& x, float& y) const noexcept {
    if (m_mode != GX_DIRECT || index >= m_count) return false;
    const u8* p = m_data.data() + index * m_stride + m_offset;
    x = component(p);
    y = component(p + m_width);
    return (std::bit_cast<u32>(x) & 0x7f800000u) != 0x7f800000u &&
           (std::bit_cast<u32>(y) & 0x7f800000u) != 0x7f800000u;
  }

  bool read(size_t index, Vec4<float>& clip) const noexcept {
    const auto& state = g_gxState;
    if (index >= m_count) return false;
    const auto* vertex = m_data.data() + index * m_stride;
    const u32 slot = state.vtxDesc[GX_VA_PNMTXIDX] == GX_DIRECT ? (vertex[0] & 63) / 3 : state.currentPnMtx;
    if (slot >= MaxPnMtx) return false;
    const u8* p = vertex + m_offset;
    if (m_mode != GX_DIRECT) {
      const u32 start = (m_mode == GX_INDEX8 ? *p : read_bits<u16>(p)) * m_array.stride;
      if (!m_array.data || start + m_size > m_array.size) return false;
      p = static_cast<const u8*>(m_array.data) + start;
    }
    const Vec4<float> v{component(p), component(p + m_width), m_pos.cnt == GX_POS_XYZ ? component(p + 2 * m_width) : 0.f,
                        1.f};
    const auto& m = state.pnMtx[slot].pos;
    const Vec4<float> view{dot(m.m0, v), dot(m.m1, v), dot(m.m2, v), 1.f};
    const auto& proj = state.proj;
    clip = {dot(proj.m0, view), dot(proj.m1, view), dot(proj.m2, view), dot(proj.m3, view)};
    return true;
  }

private:
  static float dot(const Vec4<float>& a, const Vec4<float>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  }
  float component(const u8* p) const noexcept {
    switch (m_pos.type) {
    case GX_U8: return *p * m_scale;
    case GX_S8: return read_bits<s8>(p) * m_scale;
    case GX_U16: return read_bits<u16>(p, m_endian) * m_scale;
    case GX_S16: return read_bits<s16>(p, m_endian) * m_scale;
    default: return read_bits<float>(p, m_endian);
    }
  }

  GXAttrType m_mode;
  const VtxAttrFmt& m_pos;
  const AttrArray& m_array;
  std::span<const u8> m_data;
  u32 m_stride;
  u32 m_offset = 0;
  u32 m_width = 0;
  u32 m_size = 0;
  std::endian m_endian = std::endian::big;
  float m_scale = 1.f;
  size_t m_count = 0;
};

// keep disjoint screen geometry batched. with just scale and translation, testing the original coordinates
// also handles touching edges without having to predict how the gpu rounds the transformed positions.
u32 logic_batch_size(GXVtxFmt fmt, std::span<const u8> vertices, u16 count, std::span<const u8> indices) noexcept {
  const u32 triangles = (indices.empty() ? count : static_cast<u32>(indices.size() / sizeof(u16))) / 3;
  const auto& state = g_gxState;
  if (triangles < 2 || !count || state.vtxDesc[GX_VA_PNMTXIDX] != GX_NONE || state.currentPnMtx >= MaxPnMtx) {
    return 1;
  }
  const auto axisAligned = [](const auto& m) {
    return m.m0[1] == 0 && m.m0[2] == 0 && m.m1[0] == 0 && m.m1[2] == 0;
  };
  if (!axisAligned(state.pnMtx[state.currentPnMtx].pos) || !axisAligned(state.proj) ||
      state.proj.m3 != Vec4<float>{0, 0, 0, 1}) {
    return 1;
  }
  const ClipPositions positions{fmt, vertices, static_cast<u32>(vertices.size() / count)};
  struct Bounds {
    float l, r, t, b;
    u32 corners = 0;

    bool completes_rectangle(const Bounds& other) const {
      if (l != other.l || r != other.r || t != other.t || b != other.b) return false;
      const u32 diagonal = corners & other.corners;
      return (corners | other.corners) == 15 && (diagonal == 0b1001 || diagonal == 0b0110);
    }
  };
  // combine adjacent groups in pairs. a possible overlap limits every batch to the smaller group size.
  u32 batch = std::bit_ceil(triangles);
  const auto bounds = [&](auto& self, u32 first, u32 size) -> Bounds {
    if (size == 1) {
      float x[3], y[3];
      for (u32 i = 0; i < 3; ++i) {
        const u32 at = first * 3 + i;
        const u32 index = indices.empty() ? at : unaligned_load<u16>(&indices[at * sizeof(u16)]);
        if (!positions.direct_xy(index, x[i], y[i])) {
          batch = 1;
          return {};
        }
      }
      Bounds box{std::min({x[0], x[1], x[2]}), std::max({x[0], x[1], x[2]}),
                 std::min({y[0], y[1], y[2]}), std::max({y[0], y[1], y[2]})};
      for (u32 i = 0; i < 3; ++i) {
        if ((x[i] != box.l && x[i] != box.r) || (y[i] != box.t && y[i] != box.b)) {
          box.corners = 0;
          break;
        }
        box.corners |= 1u << ((x[i] == box.r ? 1 : 0) + (y[i] == box.b ? 2 : 0));
      }
      return box;
    }
    const u32 half = size / 2;
    const auto a = self(self, first, half);
    if (batch == 1 || first + half >= triangles) return a;
    const auto b = self(self, first + half, half);
    if (a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b && !a.completes_rectangle(b)) {
      batch = std::min(batch, half);
    }
    return {std::min(a.l, b.l), std::max(a.r, b.r), std::min(a.t, b.t), std::max(a.b, b.b)};
  };
  bounds(bounds, 0, batch);
  return batch;
}

// Whether the four corners are those of the picture, as of an effect that is laid over the whole scene.
static bool fills_view(GXVtxFmt fmt, std::span<const u8> data, u32 stride, const void* indexData) noexcept {
  constexpr float Tolerance = 0.01f;
  const ClipPositions positions{fmt, data, stride};
  std::array<u32, 4> corners;
  for (size_t i = 0; i < 4; ++i) {
    Vec4<float> clip;
    if (!positions.read(i, clip) || !(clip[3] > 0.f)) return false;
    const float x = clip[0] / clip[3], y = clip[1] / clip[3];
    if (!(std::abs(std::abs(x) - 1.f) < Tolerance && std::abs(std::abs(y) - 1.f) < Tolerance)) return false;
    corners[i] = 1u << ((x > 0.f ? 1 : 0) + (y > 0.f ? 2 : 0));
  }
  // the two triangles must meet along a diagonal
  const auto indices = unaligned_load<std::array<u16, 6>>(indexData);
  u32 triangles[2]{};
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= corners.size()) return false;
    triangles[i / 3] |= corners[indices[i]];
  }
  const u32 shared = triangles[0] & triangles[1];
  return (triangles[0] | triangles[1]) == 15 && (shared == 0b1001 || shared == 0b0110);
}

// GXSetCoPlanar gives what is drawn after it the depth of the last triangle before it. lines and points don't count.
static void measure_depth_plane(GXPrimitive prim, GXVtxFmt fmt, std::span<const u8> data, u32 stride,
                                std::span<const u8> indices = {}) noexcept {
  auto& coplanar = g_gxState.coplanar;
  if (coplanar.enabled || line_mode_for_prim(prim) != 0) return;
  const ClipPositions positions{fmt, data, stride};
  if (positions.size() == 0) return;
  std::span<const u16> pattern;
  if (indices.empty() && prim != GX_TRIANGLES) {
    pattern = index_patterns().pattern(prim, static_cast<u16>(positions.size()));
  }
  const auto vertex = [&](size_t i) -> size_t {
    if (!indices.empty()) return read_bits<u16>(indices.data() + i * sizeof(u16), std::endian::native);
    return pattern.empty() ? i : pattern[i];
  };
  const size_t count = !indices.empty()   ? indices.size() / sizeof(u16)
                       : !pattern.empty() ? pattern.size()
                                          : positions.size();
  // one without an area has no depth of its own, so the one before it still counts
  for (size_t end = count - count % 3; end != 0; end -= 3) {
    std::array<Vec4<float>, 3> corners;
    if (!positions.read(vertex(end - 3), corners[0]) || !positions.read(vertex(end - 2), corners[1]) ||
        !positions.read(vertex(end - 1), corners[2])) {
      continue;
    }
    if (const auto plane = triangle_depth_plane(corners, g_gxState.renderViewport)) {
      // fast math can fold std::isfinite away
      const auto finite = [](float value) { return (std::bit_cast<u32>(value) & 0x7f800000u) != 0x7f800000u; };
      if (!finite((*plane)[0]) || !finite((*plane)[1]) || !finite((*plane)[2])) continue;
      coplanar.plane = *plane;
      coplanar.known = true;
      return;
    }
  }
}

// conservative screen bounds for texture copies, before depth and alpha tests.
static void measure_draw(GXPrimitive prim, GXVtxFmt fmt, std::span<const u8> data, u32 stride,
                         std::span<const u8> indices = {}) noexcept {
  auto& state = g_gxState;
  const ClipPositions positions{fmt, data, stride};
  const auto& vp = state.logicalViewport;
  const auto scissor = has_scissor_offset() ? offset_scissor() : OffsetScissor{state.logicalScissor};
  const auto& clip = scissor.rect;
  float l = 1024, r = -1, t = 1024, b = -1;
  const auto count = indices.empty() ? positions.size() : indices.size() / sizeof(u16);
  for (size_t i = 0; i < count; ++i) {
    const auto index = indices.empty() ? i : read_bits<u16>(indices.data() + i * sizeof(u16), std::endian::native);
    Vec4<float> clipPos;
    if (!positions.read(index, clipPos)) continue;
    const float w = clipPos[3];
    if (!(w > 0)) continue;
    const float x = vp.left + vp.width * .5f * (1 + clipPos[0] / w) - scissor.xOff;
    const float y = vp.top + vp.height * .5f * (1 - clipPos[1] / w) - scissor.yOff;
    if (!std::isfinite(x) || !std::isfinite(y)) continue;
    l = std::min(l, x);
    r = std::max(r, x);
    t = std::min(t, y);
    b = std::max(b, y);
  }
  if (l > r || t > b) return;
  if (prim == GX_POINTS || prim == GX_LINES || prim == GX_LINESTRIP) {
    const float radius = std::max(0.5f, (prim == GX_POINTS ? state.pointSize : state.lineWidth) / 12.f);
    l -= radius;
    r += radius;
    t -= radius;
    b += radius;
  }
  const int x0 = clip.x, y0 = clip.y;
  l = std::max<float>(std::max(0, x0), std::floor(l));
  t = std::max<float>(std::max(0, y0), std::floor(t));
  r = std::min<float>(std::min(1023, x0 + clip.width - 1), std::ceil(r) - 1);
  b = std::min<float>(std::min(1023, y0 + clip.height - 1), std::ceil(b) - 1);
  if (l > r || t > b) return;
  auto& box = state.boundingBox;
  box.left = std::min(box.left, static_cast<u16>(l));
  box.right = std::max(box.right, static_cast<u16>(r));
  box.top = std::min(box.top, static_cast<u16>(t));
  box.bottom = std::max(box.bottom, static_cast<u16>(b));
}

static void draw_prim(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, ByteReader& reader) noexcept {
  ZoneScoped;
  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt)
    LIKELY { vtxSize = g_gxState.lastVtxSize; }
  else
    UNLIKELY { vtxSize = calc_vtx_size(fmt); }

  u32 totalVtxBytes = vtxCount * vtxSize;
  if (totalVtxBytes > reader.remaining())
    UNLIKELY {
      handle_draw_overrun(totalVtxBytes, reader);
      return;
    }

  const u64 owner = std::exchange(g_gxState.vertexOwner, 0);
  const u16 usableCount = usable_vertex_count(prim, vtxCount);
  const bool culledAll =
      g_gxState.cullMode == GX_CULL_ALL && prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  // a draw barrier still drains registers and signals callbacks while the window has no surface.
  if (usableCount == 0 || culledAll || !gfx::has_render_pass()) {
    const auto data = reader.take(totalVtxBytes).first(usableCount * vtxSize);
    if (usableCount != 0 && !culledAll && g_gxState.boundingBox.active) {
      measure_draw(prim, fmt, data, vtxSize);
    }
    if (usableCount != 0 && g_gxState.coplanar.tracked) {
      measure_depth_plane(prim, fmt, data, vtxSize);
    }
    return;
  }
  if (usableCount != vtxCount) {
    const u32 usableBytes = usableCount * vtxSize;
    const auto usableData = reader.take(usableBytes);
    reader.skip(totalVtxBytes - usableBytes);
    ByteReader usableReader{usableData.data(), usableData.size()};
    draw_prim(prim, fmt, usableCount, usableReader);
    return;
  }

  const bool trackQuads = prim == GX_QUADS && frame_interpolation_active() && has_own_corners(fmt) &&
                          (owner != 0 || billboard_state());
  const bool owned = trackQuads && (owner ? vtxCount == 4 : billboard_batch(reader, vtxSize, vtxCount));
  const bool direct = !owned && frame_interpolation_active() && g_gxState.projType == GX_PERSPECTIVE &&
                      g_gxState.vtxDesc[GX_VA_PNMTXIDX] == GX_NONE && g_gxState.vtxDesc[GX_VA_POS] == GX_DIRECT &&
                      g_gxState.vtxFmts[fmt].attrs[GX_VA_POS].cnt == GX_POS_XYZ;
  const bool cleanState = g_gxState.dirty == 0 && sDrawCache.same_sources() &&
                          fmt == sDrawCache.lastDrawFmt && sDrawCache.lineMode == 0 &&
                          owned == sDrawCache.owned && direct == sDrawCache.direct &&
                          texture::copy_pass(prim, vtxCount) == sDrawCache.copyPass &&
                          prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  auto* lastDraw = cleanState ? gfx::get_last_draw_command<DrawData>() : nullptr;
  // keep an inverting draw's disjoint batches within the geometry we checked
  const bool canMerge = lastDraw != nullptr && lastDraw->instanceCount == 1 &&
                        u32(lastDraw->vtxCount) + vtxCount <= 0xffff &&
                        !inverts_destination(g_gxState.blendMode, g_gxState.blendOp);

  const bool staticIndices = canMerge && lastDraw->idxRange.offset >= gfx::IndexBufferSize;
  size_t indexBytes = 0;
  if (canMerge && (lastDraw->indexCount != 0 || prim != GX_TRIANGLES)) {
    indexBytes = size_t{3} * vtxCount * sizeof(u16);
    if (staticIndices) {
      indexBytes += lastDraw->idxRange.size;
    } else if (lastDraw->indexCount == 0) {
      indexBytes += lastDraw->vtxCount * sizeof(u16);
    }
  }
  if (!prepare_draw_staging(totalVtxBytes, indexBytes)) {
    reader.skip(totalVtxBytes);
    return;
  }

  auto vertexData = reader.take(totalVtxBytes);
  if (g_gxState.boundingBox.active) measure_draw(prim, fmt, vertexData, vtxSize);
  if (g_gxState.coplanar.tracked) measure_depth_plane(prim, fmt, vertexData, vtxSize);

  // Try to merge with previous draw call
  if (canMerge) {
    u32 numIndices = 0;
    gfx::Range idxRange;
    // a merged draw has at most UINT16_MAX vertices, and no primitive takes over three indices for each.
    static std::array<u16, size_t{3} * UINT16_MAX + IndexBlock> idxBuf;
    u16* idxEnd = idxBuf.data();
    if (staticIndices) {
      const auto first = (lastDraw->idxRange.offset - gfx::IndexBufferSize) / sizeof(u16);
      std::memcpy(idxEnd, index_patterns().indices.data() + first, lastDraw->idxRange.size);
      idxEnd += lastDraw->idxRange.size / sizeof(u16);
      lastDraw->idxRange = {};
    }
    const bool hadIndexRange = lastDraw->idxRange.size != 0;
    if (lastDraw->indexCount == 0 && prim != GX_TRIANGLES) {
      // Generate triangle index buffer for previous draw
      lastDraw->indexCount = prepare_idx_buffer(idxEnd, GX_TRIANGLES, 0, lastDraw->vtxCount);
    }
    if (lastDraw->indexCount != 0) {
      numIndices += prepare_idx_buffer(idxEnd, prim, lastDraw->vtxCount, vtxCount);
    }

    // collect adjacent short strips before writing to the staging buffers. each strip
    // keeps its own index pattern so winding restarts at the original boundary.
    const auto record = [&](std::span<const u8> data, u16 count, u32 offset) {
      if (direct) {
        record_direct_vertices(prim, sDrawCache.config.shaderConfig.attrs[GX_VA_POS], count, data,
                               lastDraw->vertRange.offset + lastDraw->vertRange.size + offset);
      }
    };
    record(vertexData, vtxCount, 0);
    static std::array<u8, 4096> batch;
    const u8 opcode = static_cast<u8>(prim) | static_cast<u8>(fmt);
    if (!trackQuads && vtxSize && totalVtxBytes < batch.size() && reader.remaining() >= 3 &&
        reader.data()[reader.offset()] == opcode &&
        gfx::draw_space_available(batch.size(), indexBytes + batch.size() / vtxSize * 3 * sizeof(u16),
                                  DrawStateReserve, DrawStateAllocations, 2 * MaxUniformSize)) {
      auto next = reader;
      while (next.remaining() >= 3 && next.read<u8>() == opcode) {
        const u16 count = next.read<u16>();
        const u32 bytes = count * vtxSize;
        if (!count || usable_vertex_count(prim, count) != count || bytes > next.remaining() ||
            texture::copy_pass(prim, count) != sDrawCache.copyPass ||
            totalVtxBytes + bytes > batch.size() || u32(lastDraw->vtxCount) + vtxCount + count > UINT16_MAX) {
          break;
        }
        if (vertexData.data() != batch.data()) {
          std::memcpy(batch.data(), vertexData.data(), totalVtxBytes);
        }
        const auto more = next.take(bytes);
        if (g_gxState.boundingBox.active) measure_draw(prim, fmt, more, vtxSize);
        if (g_gxState.coplanar.tracked) measure_depth_plane(prim, fmt, more, vtxSize);
        record(more, count, totalVtxBytes);
        std::memcpy(batch.data() + totalVtxBytes, more.data(), bytes);
        if (lastDraw->indexCount != 0) {
          numIndices += prepare_idx_buffer(idxEnd, prim, static_cast<u16>(lastDraw->vtxCount + vtxCount), count);
        }
        vtxCount += count;
        totalVtxBytes += bytes;
        vertexData = {batch.data(), totalVtxBytes};
        reader = next;
        gfx::detail::increment_merged_draw_count();
      }
    }
    const auto vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), 0);
    if (lastDraw->indexCount != 0) {
      idxRange = gfx::push_indices(reinterpret_cast<const u8*>(idxBuf.data()), (idxEnd - idxBuf.data()) * sizeof(u16),
                                   hadIndexRange ? 0 : 4);
    }
    CHECK(lastDraw->vertRange.offset + lastDraw->vertRange.size == vertRange.offset,
          "Non-consecutive vertex ranges ({} < {})", lastDraw->vertRange.offset + lastDraw->vertRange.size,
          vertRange.offset);
    if (hadIndexRange) {
      CHECK(lastDraw->idxRange.offset + lastDraw->idxRange.size == idxRange.offset,
            "Non-consecutive index ranges ({} < {})", lastDraw->idxRange.offset + lastDraw->idxRange.size,
            idxRange.offset);
    }
    lastDraw->vertRange.size += vertRange.size;
    if (lastDraw->idxRange.size == 0) {
      lastDraw->idxRange = idxRange;
    } else {
      lastDraw->idxRange.size += idxRange.size;
    }
    lastDraw->vtxCount += vtxCount;
    lastDraw->indexCount += numIndices;
    if (owned) {
      record_quads(owner, vertexData, vtxSize, vertRange.offset);
    } else if (sDrawCache.interpRecorded && frame_interpolation_active() && vtxCount != 0) {
      extend_interpolation_draw(pn_mtx_usage(vertexData.data(), vtxCount, vtxSize, false).mask, vtxCount);
    }
    gfx::detail::increment_merged_draw_count();
    return;
  }

  const auto vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), 4);
  handle_draw_unmerged(prim, fmt, vtxCount, vertexData.data(), vertRange, owned ? std::optional{owner} : std::nullopt,
                       direct);
}

static u8 poke_channel(u8 value, unsigned bits, int dither = -1) noexcept {
  if (dither >= 0) value = value - (value >> 6) + dither;
  return (value & (0xff << (8 - bits))) | (value >> bits);
}

static void poke_efb(s32 x, s32 y, u32 value, u8 flags, u16 blend, u8 dstAlpha, GXCompare depthFunc) noexcept {
  if (!gfx::has_render_pass()) return;
  const bool depth = (flags & GX_AURORA_POKE_DEPTH) != 0;
  const bool color = !depth && !(flags & GX_AURORA_POKE_SKIP_RGB);
  const bool hasAlpha = efb_has_alpha(g_gxState.pixelFmt);
  const bool alpha = !depth && !(flags & GX_AURORA_POKE_SKIP_ALPHA) && hasAlpha;
  if (!depth && !color && !alpha) return;
  const auto [targetWidth, targetHeight] = gfx::get_render_target_size();
  auto rect = map_logical_scissor({x, y, 1, 1});
  rect.width = std::min(rect.width, static_cast<s32>(targetWidth) - rect.x);
  rect.height = std::min(rect.height, static_cast<s32>(targetHeight) - rect.y);
  if (rect.width <= 0 || rect.height <= 0) {
    return;
  }
  if (depth) {
    gfx::push_draw_command(gfx::clear::DrawData{
        .pipeline = gfx::pipeline_ref(gfx::clear::PipelineConfig{
            .clearColor = false, .clearAlpha = false, .depthFunc = static_cast<u8>(depthFunc)}),
        .depth = depth_from_z24(value),
        .rect = rect,
    });
    return;
  }

  const auto mode = static_cast<GXBlendMode>(blend & 3);
  const auto op = static_cast<GXLogicOp>((blend >> 8) & 15);
  const bool replaceAlpha = alpha && (flags & GX_AURORA_POKE_DST_ALPHA);
  const auto draw = [&](u32 argb, bool rgb, bool a, GXBlendMode type, GXLogicOp logic) {
    switch (logic_source(type, logic)) {
    case LogicSource::Inverse: argb = ~argb; break;
    case LogicSource::Ones: argb = 0xffffffffu; break;
    default: break;
    }
    u8 r = argb >> 16, g = argb >> 8, b = argb, opacity = argb >> 24;
    if (g_gxState.pixelFmt == GX_PF_RGBA6_Z24) {
      constexpr int offsets[2][2] = {{0, 2}, {3, 1}};
      const int dither = flags & GX_AURORA_POKE_DITHER ? offsets[y & 1][x & 1] : -1;
      r = poke_channel(r, 6, dither);
      g = poke_channel(g, 6, dither);
      b = poke_channel(b, 6, dither);
      if (type == GX_BM_NONE) opacity = poke_channel(opacity, 6);
    } else if (g_gxState.pixelFmt == GX_PF_RGB565_Z16) {
      r = poke_channel(r, 5);
      g = poke_channel(g, 6);
      b = poke_channel(b, 5);
    }

    // a full staging buffer falls back to one scissored triangle.
    const bool batch = gfx::draw_space_available(sizeof(gfx::clear::PokeInstance), 0, 0, 0, 0);
    gfx::clear::PipelineConfig config{.clearColor = rgb, .clearAlpha = a, .clearDepth = false, .instances = batch};
    config.blendMode = type;
    if (type == GX_BM_BLEND) {
      config.srcFactor = efb_blend_factor(static_cast<GXBlendFactor>((blend >> 2) & 7), hasAlpha);
      config.dstFactor = efb_blend_factor(static_cast<GXBlendFactor>((blend >> 5) & 7), hasAlpha);
    }
    if (type == GX_BM_LOGIC) config.logicOp = logic;
    gfx::clear::DrawData data{.pipeline = gfx::pipeline_ref(config),
                              .color = {r / 255.0, g / 255.0, b / 255.0, opacity / 255.0}, .rect = rect};
    if (batch) {
      const auto edge = [](s32 position, u32 size) { return static_cast<u16>((position * 65535u + size / 2) / size); };
      const gfx::clear::PokeInstance pixel{
          {edge(rect.x, targetWidth), edge(rect.y, targetHeight), edge(rect.x + rect.width, targetWidth),
           edge(rect.y + rect.height, targetHeight)}, {r, g, b, opacity}};
      data.instances = gfx::push_verts(reinterpret_cast<const u8*>(&pixel), sizeof(pixel), 4);
    } else if (type != GX_BM_NONE) {
      data.singleColor = r | (u32(g) << 8) | (u32(b) << 16) | (u32(opacity) << 24);
    }
    gfx::push_draw_command(data);
  };
  if (color || !replaceAlpha) {
    if (inverts_destination(mode, op)) draw(0xffffffffu, color, alpha && !replaceAlpha, GX_BM_LOGIC, GX_LO_INV);
    draw(value, color, alpha && !replaceAlpha, mode, op);
  }
  // preserve the source alpha for rgb blending, then replace only the stored alpha.
  if (replaceAlpha) draw(u32(dstAlpha) << 24, false, true, GX_BM_NONE, GX_LO_COPY);
}

static ByteReader handle_draw(u8 cmd, ByteReader reader) noexcept {
  const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  auto prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
  // 0x88 is the hardware alias of the quad opcode.
  if (prim == static_cast<GXPrimitive>(0x88)) {
    prim = GX_QUADS;
  }
  draw_prim(prim, fmt, reader.read<u16>(), reader);
  return reader;
}

ByteReader handle_aurora(ByteReader reader) noexcept {
  ZoneScoped;
  const u16 subCmd = reader.read<u16>();

  if (subCmd == GX_AURORA_LOAD_VIEWPORT_RENDER) {
    const f32 left = reader.read<f32>();
    const f32 top = reader.read<f32>();
    const f32 width = reader.read<f32>();
    const f32 height = reader.read<f32>();
    const f32 nearZ = reader.read<f32>();
    const f32 farZ = reader.read<f32>();
    set_render_viewport({
        .left = left,
        .top = top,
        .width = width,
        .height = height,
        .znear = nearZ,
        .zfar = farZ,
    });
    g_gxState.renderViewportOverride = true;
  } else if (subCmd == GX_AURORA_LOAD_SCISSOR_RENDER) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    set_render_scissor({left, top, width, height});
  } else if (subCmd == GX_AURORA_LOAD_PROJECTION_FULL) {
    auto& proj = g_gxState.proj;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        proj[r][c] = reader.read<f32>();
      }
    }
    // Invalidate projection XF regs
    for (u32 reg = 0x20; reg <= 0x26; ++reg) {
      g_gxState.xfRegValid.reset(reg);
    }
    g_gxState.dirty |= DirtyUniform;
  } else if (subCmd == GX_AURORA_MTX_SOURCE) {
    const u8 slot = reader.read<u8>();
    const u64 address = reader.read<u64>();
    if (slot < MaxPnMtx) {
      g_gxState.pnMtxSources[slot] = {.address = address};
    }
  } else if (subCmd == GX_AURORA_MTX_ARRAY_OBJECT) {
    g_gxState.pnMtxArrayObject = reader.read<u64>();
  } else if (subCmd == GX_AURORA_POKE_EFB) {
    const u16 x = reader.read<u16>();
    const u16 y = reader.read<u16>();
    const u32 value = reader.read<u32>();
    const u8 flags = reader.read<u8>();
    const u16 blend = flags & GX_AURORA_POKE_BLEND ? reader.read<u16>() : 0;
    const u8 dstAlpha = flags & GX_AURORA_POKE_DST_ALPHA ? reader.read<u8>() : 0;
    const auto func = flags & GX_AURORA_POKE_Z_COMPARE ? static_cast<GXCompare>(reader.read<u8>()) : GX_ALWAYS;
    poke_efb(x, y, value, flags, blend, dstAlpha, func);
  } else if (subCmd == GX_AURORA_VERTEX_OWNER) {
    g_gxState.vertexOwner = reader.read<u64>();
  } else if (subCmd >= GX_AURORA_LOAD_ARRAYBASE && subCmd <= (GX_AURORA_LOAD_ARRAYBASE | 0x0f)) {
    const u32 attrIdx = subCmd - GX_AURORA_LOAD_ARRAYBASE + GX_VA_POS;
    const u64 arrayAddr = reader.read<u64>();
    const u32 arraySize = reader.read<u32>();
    const bool le = reader.read<u8>() == 1;

    auto& array = g_gxState.arrays[attrIdx];
    const auto newData = reinterpret_cast<void*>(arrayAddr);
    if (array.data != newData || array.size != arraySize || array.le != le) {
      if (array.le != le) {
        // Endianness is baked into the shader
        g_gxState.dirty |= DirtyPipeline;
      }
      array.data = newData;
      array.size = arraySize;
      array.le = le;
      array.cachedRange = {};
      g_gxState.dirty |= DirtyImmediates;
    }
  } else if (subCmd == GX_AURORA_LOAD_TEX_POINTER) {
	const auto id = reader.read<u8>();
	CHECK(id < MaxTextures, "invalid texture map id {}", id);
	auto& slot = g_gxState.loadedTextures[id];
    slot.image3 = 0;
    g_gxState.bpRegValid.reset(0x94 + (id & 3) + (id >= 4 ? 0x20 : 0));
	slot.data = reinterpret_cast<const void*>(reader.read<u64>());
	slot.mWidth = 0;
	slot.mHeight = 0;
	slot.mFormat = gfx::InvalidTextureFormat;
	slot.texObjId = 0;
	slot.texDataVersion = 0;
	slot.flags = 0;
	if (((slot.mode1 >> 8) & 0xff) != 0) {
		slot.flags |= 1;
	}
	g_gxState.dirty |= DirtyTextures;
  } else if (subCmd == GX_AURORA_LOAD_TLUT_POINTER) {
	const auto id = reader.read<u8>();
	CHECK(id < MaxTluts, "invalid tlut slot {}", id);
	auto& slot = g_gxState.loadedTluts[id];
	slot.data = reinterpret_cast<const void*>(reader.read<u64>());
	slot.format = static_cast<GXTlutFmt>(reader.read<u32>());
	slot.numEntries = reader.read<u16>();
	slot.tlutObjId = 0;
	slot.tlutDataVersion = 0;
	slot.flags = 0;
	g_gxState.dirty |= DirtyTextures;
  } else if (subCmd == GX_AURORA_LOAD_TEXOBJ) {
    const auto texMapId = reader.read<u8>();
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const u32 newWidth = reader.read<u32>();
    const u32 newHeight = reader.read<u32>();
    const auto newFormat = static_cast<GXTexFmt>(reader.read<u32>());
    const auto newTlut = static_cast<GXTlut>(reader.read<u32>());
    u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (reader.read<u8>() != 0) {
      newFlags |= 1u;
    } else {
      newFlags &= ~1u;
    }
    const u32 newTexObjId = reader.read<u32>();
    const u32 newTexDataVersion = reader.read<u32>();
    if (slot.data != newData || slot.mWidth != newWidth || slot.mHeight != newHeight ||
        slot.mFormat != static_cast<u32>(newFormat) || slot.tlut != newTlut || slot.flags != newFlags ||
        slot.texObjId != newTexObjId || slot.texDataVersion != newTexDataVersion) {
      slot.data = newData;
      slot.mWidth = newWidth;
      slot.mHeight = newHeight;
      slot.mFormat = newFormat;
      slot.tlut = newTlut;
      slot.flags = newFlags;
      slot.texObjId = newTexObjId;
      slot.texDataVersion = newTexDataVersion;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX_AURORA_LOAD_TLUT) {
    const auto idx = reader.read<u8>();
    CHECK(idx < MaxTluts, "invalid tlut slot {}", idx);
    auto& slot = g_gxState.loadedTluts[idx];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const auto newFormat = static_cast<GXTlutFmt>(reader.read<u32>());
    const u16 newNumEntries = reader.read<u16>();
    const u32 newTlutObjId = reader.read<u32>();
    const u32 newTlutDataVersion = reader.read<u32>();
    const u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (slot.data != newData || slot.format != newFormat || slot.numEntries != newNumEntries ||
        slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion || slot.flags != newFlags) {
      if (slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion) {
        texture::invalidate_bindings();
      }
      slot.data = newData;
      slot.format = newFormat;
      slot.numEntries = newNumEntries;
      slot.tlutObjId = newTlutObjId;
      slot.tlutDataVersion = newTlutDataVersion;
      slot.flags = newFlags;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX2_SET_POLYGON_OFFSET) {
    const f32 frontOffset = reader.read<f32>();
    const f32 frontScale = reader.read<f32>();
    const f32 backOffset = reader.read<f32>();
    const f32 backScale = reader.read<f32>();
    const f32 clamp = reader.read<f32>();
    if (g_gxState.frontOffset != frontOffset || g_gxState.frontScale != frontScale ||
        g_gxState.backOffset != backOffset || g_gxState.backScale != backScale || g_gxState.clamp != clamp) {
      g_gxState.frontOffset = frontOffset;
      g_gxState.frontScale = frontScale;
      g_gxState.backOffset = backOffset;
      g_gxState.backScale = backScale;
      g_gxState.clamp = clamp;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_INVALIDATE_TEX_ALL) {
    texture::invalidate_sources();
  } else if (subCmd == GX_AURORA_LOAD_COPY_SRC) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    g_gxState.texCopySrc = {left, top, width, height};
  } else if (subCmd == GX_AURORA_LOAD_COPY_DST) {
    g_gxState.texCopyDstWidth = reader.read<u32>();
    g_gxState.texCopyDstHeight = reader.read<u32>();
    g_gxState.texCopyFmt = static_cast<GXTexFmt>(reader.read<u32>());
    reader.skip(1); // mipmap is not implemented, but remains part of the command payload
    g_gxState.texCopyDstWide = true;
  } else if (subCmd == GX_AURORA_LOAD_COPY_DEST) {
    g_gxState.texCopyDest = reinterpret_cast<const void*>(reader.read<u64>());
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_PEEKS) {
    readback::handle_capture_peeks(reader);
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_COPIES) {
    readback::handle_capture_copies(reader);
  } else if (subCmd == GX_AURORA_BEGIN_OFFSCREEN) {
    const u32 width = reader.read<u32>();
    const u32 height = reader.read<u32>();
    if (gfx::has_render_pass()) gfx::begin_offscreen(width, height);
  } else if (subCmd == GX_AURORA_END_OFFSCREEN) {
    if (gfx::has_render_pass()) gfx::end_offscreen();
  } else if (subCmd == GX_AURORA_DESTROY_TEXOBJ) {
    evict_texture_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_TLUT) {
    evict_tlut_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_COPY_TEX) {
    evict_copy_texture(reinterpret_cast<const void*>(reader.read<u64>()));
  } else if (subCmd == GX_AURORA_DRAW_SIZED) {
    const u8 cmd = reader.read<u8>();
    const u32 byteLen = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    if (byteLen != 0) {
      u32 vtxSize;
      if (g_gxState.lastVtxFmt == fmt) {
        vtxSize = g_gxState.lastVtxSize;
      } else {
        vtxSize = calc_vtx_size(fmt);
      }
      AURORA_ASSERT(vtxSize != 0 && byteLen % vtxSize == 0,
                    "GX_AURORA_DRAW_SIZED: {} bytes is not a whole number of size-{} vertices", byteLen, vtxSize);
      u32 vtxCount = byteLen / vtxSize;
      AURORA_ASSERT(vtxCount <= 0xFFFF, "GX_AURORA_DRAW_SIZED: too many vertices ({})", vtxCount);
      draw_prim(prim, fmt, static_cast<u16>(vtxCount), reader);
    }
  } else if (subCmd == GX_AURORA_DRAW_INDEXED) {
    ZoneScopedN("DRAW_INDEXED");
    const u8 cmd = reader.read<u8>();
    const u16 vtxCount = reader.read<u16>();
    const u32 indexCount = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    AURORA_ASSERT(prim == GX_TRIANGLES, "GX_AURORA_DRAW_INDEXED: primitive must be GX_TRIANGLES, got {}",
                  static_cast<u32>(prim));
    const size_t idxBytes = static_cast<size_t>(indexCount) * sizeof(u16);
    u32 vtxSize;
    if (g_gxState.lastVtxFmt == fmt) {
      vtxSize = g_gxState.lastVtxSize;
    } else {
      vtxSize = calc_vtx_size(fmt);
    }
    const u32 totalVtxBytes = vtxCount * vtxSize;
    const bool render = gfx::has_render_pass();
    if (render && !prepare_draw_staging(totalVtxBytes, idxBytes)) {
      reader.skip(idxBytes);
      reader.skip(totalVtxBytes);
      return reader;
    }
    const auto indexData = reader.take(idxBytes);
    const auto vertexData = reader.take(totalVtxBytes);
    if (indexCount && g_gxState.boundingBox.active) measure_draw(prim, fmt, vertexData, vtxSize, indexData);
    if (indexCount && g_gxState.coplanar.tracked) measure_depth_plane(prim, fmt, vertexData, vtxSize, indexData);
    if (!render) return reader;
    // Index data is always host-endian; push it to the GPU buffer as-is
    const gfx::Range idxRange = gfx::push_indices(indexData.data(), indexData.size(), 4);
    const gfx::Range vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), 4);
    if (indexCount != 0) {
      push_gx_draw(prim, fmt, vtxCount, vertexData.data(), vertRange, idxRange, indexCount, indexData.data());
    }
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_PUSH) {
    auto label = reader.read_string();
    gfx::push_debug_group(std::move(label));
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_POP) {
    pop_debug_group();
  } else if (subCmd == GX_AURORA_DEBUG_MARKER_INSERT) {
    auto label = reader.read_string();
    gfx::insert_debug_marker(std::move(label));
  }

  else {
    Log.error("Unknown Aurora subcommand: {:04X}", subCmd);
  }
  return reader;
}

std::span<const u16> static_indices() noexcept { return index_patterns().indices; }

void clear_draw_cache() noexcept {
  sDrawCache.bindGeneration = 0;
  sDrawCache.uniformRange = {};
  sDrawCache.owned = false;
  sDrawCache.direct = false;
  sDrawCache.fogRange = {};
  sDrawCache.hasFogRange = false;
  sDrawCache.uberConfigs.clear();
}

void clear_draw_pipelines() noexcept {
  sDrawCache.pipeline = nullptr;
  sDrawCache.pipelines.clear();
}

void clear_staged_arrays() noexcept {
  for (auto& array : g_gxState.arrays) {
    array.cachedRange = {};
  }
  sStagedArrays.clear();
}

} // namespace aurora::gx::fifo
