#include "frame_interpolation.hpp"

#include "../internal.hpp"
#include "aurora/aurora.h"
#include "aurora/gfx.h"
#include "../gfx/recording.hpp"
#include "scene_motion.hpp"
#include "turning_drum.hpp"

// Guest matrices really do carry NaN/Inf, and the isfinite guards here keep them
// out of the matching. Built without fast math, see cmake/aurora_gx.cmake.
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "frame_interpolation.cpp must be compiled with -fno-finite-math-only; its NaN filtering is load-bearing for memory safety (see comment above)."
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace aurora::gx {
namespace detail {
std::atomic_uint32_t g_frameInterpolationFps{0};
std::atomic_bool g_frameInterpolationRecording{false};
} // namespace detail

thread_local std::span<const uint32_t> g_blendedBlocks;
thread_local std::span<const uint32_t> g_blendedVertices;
thread_local std::span<const WGPUBindGroup> g_blendedTextures;

namespace {
// Diagnostics for aurora_get_frame_interpolation_diagnostics. Individually atomic:
// one writer, and a torn read is harmless for an overlay.
std::atomic_uint32_t s_diagCandidates{0};
std::atomic_uint32_t s_diagMatchable{0};
std::atomic_uint32_t s_diagMatches{0};
// Matched draws whose pair the motion gate rejected, so every picture repeats their end pose.
std::atomic_uint32_t s_diagFrozen{0};
std::atomic_uint32_t s_diagFrozenMoved{0};
std::atomic_uint32_t s_diagFrozenTurned{0};
// Matched draws interpolated along the camera-rotation arc.
std::atomic_uint32_t s_diagArc{0};
// Parts blended along a turn of more than 90 degrees.
std::atomic_uint32_t s_diagSpinning{0};
// Draws whose textures, lights or colours change as well.
std::atomic_uint32_t s_diagChanged{0};
// 2D draws that move, draws found by the place of their matrix, and draws without a predecessor that move along with
// what is around them.
std::atomic_uint32_t s_diagFlat{0};
std::atomic_uint32_t s_diagPlaced{0};
std::atomic_uint32_t s_diagCarried{0};
// Particles that move, and those that are new.
std::atomic_uint32_t s_diagQuads{0};
std::atomic_uint32_t s_diagNewQuads{0};
std::atomic_uint64_t s_diagCuts{0};
std::atomic_uint32_t s_diagPictures{0};
std::atomic_uint64_t s_diagFramesSealed{0};
std::atomic_uint64_t s_diagFramesLowMatch{0};
std::atomic_uint64_t s_diagFramesLate{0};
// Persistent worker pool for the per-draw interpolation tasks. libc++ has no
// parallel execution policies, so without it the seal loop runs serially. Leaked.
class InterpolationWorkerPool {
public:
  static InterpolationWorkerPool& instance() {
    static InterpolationWorkerPool* pool = new InterpolationWorkerPool();
    return *pool;
  }

  // a single producer keeps fn alive until finish. tickets continue across jobs so a late
  // worker can never claim a chunk of the next job with the previous job's end.
  template <typename Fn>
  void start(size_t count, const Fn& fn) {
    const auto base = m_end.load(std::memory_order_relaxed);
    m_invoke = [base, &fn](uint64_t begin, uint64_t end) { fn(begin - base, end - base); };
    m_end.store(base + count, std::memory_order_release);
    m_end.notify_all();
  }

  void finish() {
    const auto end = m_end.load(std::memory_order_relaxed);
    consume(end);
    // wait only for claimed work. give the last chunks a chance to finish before yielding.
    unsigned spins = 0;
    while (m_done.load(std::memory_order_acquire) != end) {
      if (++spins == 2048) {
        spins = 0;
        std::this_thread::yield();
      }
    }
    m_invoke = nullptr;
  }

private:
  static constexpr uint64_t kChunk = 16;

  InterpolationWorkerPool() {
    const unsigned hardware = std::thread::hardware_concurrency();
    const unsigned helpers = hardware > 2 ? std::min(hardware - 1, 6u) : 0;
    m_workers.reserve(helpers);
    for (unsigned i = 0; i < helpers; ++i) {
      m_workers.emplace_back([this] { worker_loop(); });
    }
  }

  void consume(uint64_t end) {
    auto begin = m_next.load(std::memory_order_relaxed);
    while (begin < end) {
      const auto limit = std::min(begin + kChunk, end);
      if (!m_next.compare_exchange_weak(begin, limit, std::memory_order_relaxed)) continue;
      m_invoke(begin, limit);
      // finish acquires the release sequence before replacing the callback or reusing its data.
      m_done.fetch_add(limit - begin, std::memory_order_release);
      begin = m_next.load(std::memory_order_relaxed);
    }
  }

  void worker_loop() {
    uint64_t end = 0;
    while (true) {
      m_end.wait(end, std::memory_order_relaxed);
      end = m_end.load(std::memory_order_acquire);
      consume(end);
    }
  }

  std::vector<std::thread> m_workers;
  std::function<void(uint64_t, uint64_t)> m_invoke;
  alignas(64) std::atomic_uint64_t m_end{0};
  alignas(64) std::atomic_uint64_t m_next{0};
  alignas(64) std::atomic_uint64_t m_done{0};
};
struct FrameTransformSnapshot {
  struct IndexedMatrices {
    std::array<Mat3x4<float>, MaxPnMtx> position{};
    std::array<Mat3x4<float>, MaxPnMtx> normal{};
    // Content hash of each used slot's position/normal pair. A mesh split across draws
    // repeats bone matrices byte for byte, so the seal can pair slots across draws.
    std::array<HashType, MaxPnMtx> slotHash{};
  };
  Mat3x4<float> position{};
  std::unique_ptr<IndexedMatrices> indexedMatrices;
  HashType viewportIdentity = 0;
  Mat4x4<float> projection{};
  Mat3x4<float> normal{};
  uint16_t usedMatrixMask = 1;
};

struct FrameTransformEntry {
  FrameInterpolationDrawIdentity identity;
  // Where its (first) matrix was loaded from, 0 if that is not known, and how many draws used it before.
  uint64_t source = 0;
  uint32_t sourceDraw = 0;
  bool flat = false;
  bool owned = false;
  bool frozenDepth = false;
  bool fillsView = false;
  bool followsCamera = false;
  // The guest keeps a picture of it.
  bool kept = false;
  // The draw's vertices with those merged into it, and whether it takes part in the vote on the camera's movement.
  uint32_t vertices = 0;
  bool solid = false;
  uint8_t confidence = 0;
  bool relative = false;
  FrameTransformSnapshot transform;
  // Constant-velocity prediction of a non-indexed transform, so repeated meshes match
  // on where they will be. Not for indexed draws: PNMTXIDX slot identity pairs those.
  Mat3x4<float> predictedPosition{};
  // units per retrace. with no confidence a sprite's step can only confirm the next one.
  std::array<float, 3> velocity{};
  float travelSquared = 0.f;
  float turnSquared = 0.f;
  WGPUBindGroup textures = nullptr;
};

// What the search for predecessors reads of every draw. An entry is too large to look into each of them for it.
struct DrawSummary {
  // The hashes that look-alikes share, and those of one material.
  HashType look = 0;
  // The first of them as it was before anybody knew which picture the draw belongs to (note_interpolation_copy).
  HashType drawn = 0;
  HashType stable = 0;
  HashType texture = 0;
  uint64_t source = 0;
  bool flat = false;
  bool owned = false;
  bool kept = false;
  bool solid = false;
  bool indexed = false;
  // Its only matrix is that of the view.
  bool attached = false;
};

// The draws of a frame that share a hash, in the order they were drawn. The groups are numbered in that order as well.
class DrawGroups {
public:
  static constexpr uint32_t None = UINT32_MAX;

  // `accepts` tells by its number whether a draw takes part.
  template <typename Accepts>
  void build(const std::vector<DrawSummary>& draws, HashType DrawSummary::* key, const Accepts& accepts) {
    m_groups.clear();
    m_numbers.clear();
    m_slots.assign(std::bit_ceil(draws.size() * 2 + 1), None);
    for (uint32_t draw = 0; draw < draws.size(); ++draw) {
      if (!accepts(draw)) {
        m_numbers.push_back(None);
        continue;
      }
      auto& number = m_slots[slot_of(draws[draw].*key)];
      if (number == None) {
        number = static_cast<uint32_t>(m_groups.size());
        m_groups.push_back({.key = draws[draw].*key});
      }
      ++m_groups[number].count;
      m_numbers.push_back(number);
    }
    uint32_t begin = 0;
    for (auto& group : m_groups) {
      group.end = begin;
      begin += group.count;
    }
    m_draws.resize(begin);
    for (uint32_t draw = 0; draw < m_numbers.size(); ++draw) {
      if (m_numbers[draw] != None) {
        m_draws[m_groups[m_numbers[draw]].end++] = draw;
      }
    }
  }
  [[nodiscard]] uint32_t find(HashType key) const noexcept { return m_slots[slot_of(key)]; }
  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(m_groups.size()); }
  [[nodiscard]] HashType key(uint32_t number) const noexcept { return m_groups[number].key; }
  [[nodiscard]] std::span<const uint32_t> operator[](uint32_t number) const noexcept {
    const auto& group = m_groups[number];
    return std::span{m_draws}.subspan(group.end - group.count, group.count);
  }

private:
  struct Group {
    HashType key = 0;
    uint32_t count = 0;
    uint32_t end = 0;
  };
  // Where the number of that group is, or belongs. At least half of the slots are empty.
  [[nodiscard]] size_t slot_of(HashType key) const noexcept {
    const size_t mask = m_slots.size() - 1;
    size_t slot = static_cast<size_t>(key) & mask;
    while (m_slots[slot] != None && m_groups[m_slots[slot]].key != key) {
      slot = (slot + 1) & mask;
    }
    return slot;
  }

  std::vector<Group> m_groups;
  std::vector<uint32_t> m_slots = std::vector<uint32_t>(1, None);
  std::vector<uint32_t> m_numbers;
  std::vector<uint32_t> m_draws;
};

struct Quaternion {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 1.0f;
};

// The uniform block of a recorded draw.
struct RecordedBlock {
  // In RecordedBlocks::bytes, and in the frame's staging.
  uint32_t offset = 0;
  uint32_t stagedOffset = 0;
  uint32_t size = 0;
  uint16_t projectionOffset = 0;
  uint16_t positionOffset = 0;
  uint16_t normalOffset = 0;
  uint16_t currentMatrix = 0;
  // In RecordedBlocks::fields, and the first of its steps in RecordedBlocks::textureSteps.
  uint32_t fields = 0;
  uint32_t textureSteps = 0;
  // tracked quads and direct commands share the vertex snapshot
  uint32_t firstQuad = 0;
  uint32_t quads = 0;
  uint32_t vertices = 0;
  uint32_t stagedVertices = 0;
  uint32_t vertexStride = 0;
  uint32_t directBytes = 0;
  uint32_t firstCommand = 0;
  uint32_t commands = 0;
  AttrConfig position{};
};

struct VertexCommand {
  GXPrimitive primitive;
  uint16_t count;
  bool operator==(const VertexCommand&) const = default;
};

// The corners of a quad as the camera sees them.
using Corners = std::array<std::array<float, 3>, 4>;

struct RecordedQuad {
  // Of its object and the view.
  HashType key = 0;
  uint32_t draw = 0;
  bool billboard = false;
  Corners corners{};
};

// The blocks of a frame's draws, number for number like their transforms. In ordinary memory: the frame's staging is
// write-combined and very slow to read.
struct RecordedBlocks {
  std::vector<RecordedBlock> draws;
  ByteBuffer bytes;
  std::vector<BlendedFields> fields;
  // NaN where the draw has no known predecessor.
  std::vector<float> textureSteps;
  std::vector<RecordedQuad> quads;
  std::vector<VertexCommand> commands;
  ByteBuffer vertices;

  void clear() noexcept {
    draws.clear();
    bytes.clear();
    fields.clear();
    textureSteps.clear();
    quads.clear();
    commands.clear();
    vertices.clear();
  }
  std::span<float> steps_of(const RecordedBlock& block) {
    return std::span{textureSteps}.subspan(block.textureSteps,
                                           fields[block.fields].textureMatricesUsed * FieldBlender::StepsPerMatrix);
  }
};

// cpu-skinned meshes keep the same indices and rewrite the indexed arrays.
struct SkinLayout {
  u32 positions = 0;
  u32 normals = 0;
  u32 positionStride = 0;
  u32 normalStride = 0;
  u32 normalOffset = 0;
  u32 bytes = 0;
  bool interleaved = false;
  bool littleEndian = false;

  bool operator==(const SkinLayout&) const = default;
};
struct VertexSnapshot {
  std::vector<uint8_t> bytes;
  SkinLayout layout;
  InterpolatedVertices replay;
  u32 positionStart = 0;
  u32 normalStart = 0;
  HashType look = 0;
  size_t draw = 0;
  // the draw of the previous frame that its matrix blends from.
  size_t partner = SIZE_MAX;
};
std::unordered_map<HashType, VertexSnapshot> s_previousVertices, s_currentVertices;
size_t s_snapshotBytes = 0;
u32 s_skinCount = 0;

std::vector<FrameTransformEntry> s_previousFrameTransforms;
std::vector<FrameTransformEntry> s_currentFrameTransforms;
// Number for number like the transforms.
std::vector<DrawSummary> s_previousDraws;
std::vector<DrawSummary> s_currentDraws;
// first unprotected draw still in the framebuffer.
size_t s_firstSinceCopy = 0;
struct PendingPatch {
  const void* dest = nullptr;
  GXTexFmt format = GX_TF_I4;
  u32 stride = 0;
  u32 height = 0;
  size_t end = 0;
};
PendingPatch s_pendingPatch;
// The first draw since the framebuffer was cleared, and the pictures that the frame put away until then.
size_t s_firstOfPicture = 0;
std::vector<HashType> s_pictures;
bool s_needsNativePose = false;
std::atomic_bool s_paneHandover{false};
DrawGroups s_previousLooks;
// By how they were drawn, if the frame had several pictures.
DrawGroups s_previouslyDrawn;
const DrawGroups* s_skinLooks = &s_previousLooks;
DrawGroups s_currentLooks;
// The number that each look had when it was last drawn. scenery_views goes through the looks in the order of this map,
// which decides between cameras that explain a frame equally well.
std::unordered_map<HashType, uint32_t> s_lookOrder;

// Free list for the indexed-matrix snapshots; per-draw heap allocation was the
// hottest cost in this path. Unused slots keep stale data, consumers mask first.
std::vector<std::unique_ptr<FrameTransformSnapshot::IndexedMatrices>> s_indexedMatricesPool;
constexpr size_t kMaximumPooledIndexedMatrices = 4096;

std::unique_ptr<FrameTransformSnapshot::IndexedMatrices> acquire_indexed_matrices() {
  if (s_indexedMatricesPool.empty()) {
    return std::make_unique<FrameTransformSnapshot::IndexedMatrices>();
  }
  auto block = std::move(s_indexedMatricesPool.back());
  s_indexedMatricesPool.pop_back();
  return block;
}

void recycle_transform_entries(std::vector<FrameTransformEntry>& entries, std::vector<DrawSummary>& draws) noexcept {
  for (auto& entry : entries) {
    if (entry.transform.indexedMatrices &&
        s_indexedMatricesPool.size() < kMaximumPooledIndexedMatrices) {
      s_indexedMatricesPool.push_back(std::move(entry.transform.indexedMatrices));
    }
  }
  entries.clear();
  draws.clear();
}

// The blocks of the frame being recorded, and those of the one before.
RecordedBlocks s_blocks;
RecordedBlocks s_previousBlocks;

// Hands the frame that just sealed to the next frame's matching and returns
// the retiring one's matrix blocks to the pool.
void retire_frame_transforms() noexcept {
  s_previousVertices.swap(s_currentVertices);
  s_previousFrameTransforms.swap(s_currentFrameTransforms);
  s_previousDraws.swap(s_currentDraws);
  recycle_transform_entries(s_currentFrameTransforms, s_currentDraws);
  std::swap(s_previousBlocks, s_blocks);
}

// What scenery_views found out about single draws, for find_cameras to vote with once more.
struct KnownMotion {
  size_t partner = 0;
  CameraMotionVote::Known motion;
};
std::vector<KnownMotion> s_knownMotions;
// Where a draw's is in there, or UINT32_MAX. Empty until scenery_views was asked.
std::vector<uint32_t> s_knownMotionOf;

uint32_t s_perspectiveCandidates = 0;
// Candidates that also existed last frame. Freshly spawned effects have no partner
// by definition, so counting them measured spawn churn instead of matcher health.
uint32_t s_perspectiveMatchable = 0;
uint32_t s_perspectiveMatches = 0;
uint32_t s_previousInterpolationFps = 0;
bool s_frameOpen = false;

constexpr float kMinimumScale = 1.0e-5f;
// Within one retrace. See maximum_translation.
constexpr float kMaximumTranslationPerRetrace = 1500.0f;
uint32_t s_stepRetraces = 1;

// The same for the 2D layers, whose screen is 608 to 832 units wide.
constexpr float kMaximumFlatTranslationPerRetrace = 160.0f;

// How far something can have gone since the previous frame. What went further was put elsewhere.
float maximum_translation(bool flat = false) noexcept {
  return (flat ? kMaximumFlatTranslationPerRetrace : kMaximumTranslationPerRetrace) *
         static_cast<float>(s_stepRetraces);
}
// Cosines of half the angle between two rotations: 90 degrees, from where on a part counts as spinning, and 168, from
// where on there is no telling which way it went.
constexpr float kMinimumQuaternionDot = 0.70710678f;
constexpr float kMinimumSpinDot = 0.10452846f;
// Up to this one (52 degrees) the straight way between two quaternions is as good as the arc.
constexpr float kStraightQuaternionDot = 0.9f;
// The largest cosine between two axes of a basis that counts as square, well above what float rounding leaves.
constexpr float kSquareSkew = 1.0e-5f;
constexpr size_t kNoPreparedPair = std::numeric_limits<size_t>::max();

HashType combine_identity(HashType first, HashType second) noexcept {
  return xxh3_hash(second, first);
}

HashType stable_identity(const FrameInterpolationDrawIdentity& identity) noexcept {
  return combine_identity(combine_identity(identity.pipeline, identity.texture),
                          identity.matrixTopology);
}

float dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

float distance_squared(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  const std::array<float, 3> delta{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  return dot3(delta, delta);
}

std::array<float, 3> cross3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return {
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
  };
}

Quaternion quaternion_from_rotation(const std::array<std::array<float, 3>, 3>& m) noexcept {
  Quaternion q;
  const float trace = m[0][0] + m[1][1] + m[2][2];
  if (trace > 0.0f) {
    const float s = std::sqrt(trace + 1.0f) * 2.0f;
    q.w = 0.25f * s;
    q.x = (m[2][1] - m[1][2]) / s;
    q.y = (m[0][2] - m[2][0]) / s;
    q.z = (m[1][0] - m[0][1]) / s;
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const float s = std::sqrt(1.0f + m[0][0] - m[1][1] - m[2][2]) * 2.0f;
    q.w = (m[2][1] - m[1][2]) / s;
    q.x = 0.25f * s;
    q.y = (m[0][1] + m[1][0]) / s;
    q.z = (m[0][2] + m[2][0]) / s;
  } else if (m[1][1] > m[2][2]) {
    const float s = std::sqrt(1.0f + m[1][1] - m[0][0] - m[2][2]) * 2.0f;
    q.w = (m[0][2] - m[2][0]) / s;
    q.x = (m[0][1] + m[1][0]) / s;
    q.y = 0.25f * s;
    q.z = (m[1][2] + m[2][1]) / s;
  } else {
    const float s = std::sqrt(1.0f + m[2][2] - m[0][0] - m[1][1]) * 2.0f;
    q.w = (m[1][0] - m[0][1]) / s;
    q.x = (m[0][2] + m[2][0]) / s;
    q.y = (m[1][2] + m[2][1]) / s;
    q.z = 0.25f * s;
  }
  return q;
}

bool decompose_affine(const Mat3x4<float>& matrix, std::array<std::array<float, 3>, 3>& rotation,
                      std::array<float, 3>& scale, std::array<float, 3>& translation,
                      Quaternion& quaternion, float& skew) noexcept {
  const std::array<Vec4<float>, 3> rows{matrix.m0, matrix.m1, matrix.m2};
  // V*T*R*S puts non-uniform model scale on the columns, so scale must be read off the
  // columns; row extraction misreads R*S as shear whenever the rotation tilts an axis.
  for (size_t row = 0; row < 3; ++row) {
    translation[row] = rows[row].w();
    if (!std::isfinite(translation[row])) {
      return false;
    }
  }
  for (size_t column = 0; column < 3; ++column) {
    const float x = rows[0][column];
    const float y = rows[1][column];
    const float z = rows[2][column];
    scale[column] = std::sqrt(x * x + y * y + z * z);
    if (!std::isfinite(scale[column]) || scale[column] < kMinimumScale) {
      return false;
    }
    rotation[0][column] = x / scale[column];
    rotation[1][column] = y / scale[column];
    rotation[2][column] = z / scale[column];
  }

  const auto rotationColumn = [&rotation](size_t column) noexcept {
    return std::array<float, 3>{rotation[0][column], rotation[1][column], rotation[2][column]};
  };
  skew = std::max({std::abs(dot3(rotationColumn(0), rotationColumn(1))),
                   std::abs(dot3(rotationColumn(0), rotationColumn(2))),
                   std::abs(dot3(rotationColumn(1), rotationColumn(2)))});
  if (skew > 0.05f) {
    return false;
  }

  const float determinant = dot3(rotation[0], cross3(rotation[1], rotation[2]));
  if (!std::isfinite(determinant) || std::abs(std::abs(determinant) - 1.0f) > 0.1f) {
    return false;
  }
  if (determinant < 0.0f) {
    scale[0] = -scale[0];
    for (size_t row = 0; row < 3; ++row) {
      rotation[row][0] = -rotation[row][0];
    }
  }

  quaternion = quaternion_from_rotation(rotation);
  return std::isfinite(quaternion.x) && std::isfinite(quaternion.y) && std::isfinite(quaternion.z) &&
         std::isfinite(quaternion.w);
}

std::array<std::array<float, 3>, 3> rotation_from_quaternion(const Quaternion& q) noexcept {
  const float xx = q.x * q.x;
  const float yy = q.y * q.y;
  const float zz = q.z * q.z;
  const float xy = q.x * q.y;
  const float xz = q.x * q.z;
  const float yz = q.y * q.z;
  const float wx = q.w * q.x;
  const float wy = q.w * q.y;
  const float wz = q.w * q.z;
  return {{
      {{1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy)}},
      {{2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx)}},
      {{2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy)}},
  }};
}

using Rotation3 = std::array<std::array<float, 3>, 3>;

// What is left of a basis without its rotation: the scale, and the skew of a matrix that isn't quite square.
Rotation3 stretch_of(const Mat3x4<float>& matrix, Quaternion q) noexcept {
  const float length = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  const Rotation3 rotation = rotation_from_quaternion({q.x / length, q.y / length, q.z / length, q.w / length});
  Rotation3 stretch{};
  for (size_t row = 0; row < 3; ++row) {
    for (size_t column = 0; column < 3; ++column) {
      stretch[row][column] = rotation[0][row] * matrix.m0[column] + rotation[1][row] * matrix.m1[column] +
                             rotation[2][row] * matrix.m2[column];
    }
  }
  return stretch;
}

// Translation change left over once the rotation change between two transforms is taken out:
// residual = t_cur - (R_cur * R_prev^T) * t_prev. Model-view matrices bake in the camera, so a
// static object far from a turning camera sweeps a long way in view space (distance times the turn
// angle) while its residual is only the camera's own movement. `delta` receives R_cur * R_prev^T.
float rotation_compensated_residual(const Rotation3& previousRotation, const Rotation3& currentRotation,
                                    const std::array<float, 3>& previousTranslation,
                                    const std::array<float, 3>& currentTranslation, Quaternion& delta,
                                    std::array<float, 3>& residual) noexcept {
  Rotation3 deltaRotation{};
  for (size_t row = 0; row < 3; ++row) {
    for (size_t column = 0; column < 3; ++column) {
      deltaRotation[row][column] = currentRotation[row][0] * previousRotation[column][0] +
                                   currentRotation[row][1] * previousRotation[column][1] +
                                   currentRotation[row][2] * previousRotation[column][2];
    }
  }
  // decompose_affine flips each side's first column independently for a mirrored matrix, so a
  // handedness change between frames leaves an improper delta with no meaningful rotation.
  const float determinant = dot3(deltaRotation[0], cross3(deltaRotation[1], deltaRotation[2]));
  if (!std::isfinite(determinant) || determinant <= 0.0f) {
    return std::numeric_limits<float>::infinity();
  }
  delta = quaternion_from_rotation(deltaRotation);
  const float length = std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z + delta.w * delta.w);
  if (!std::isfinite(length) || length < kMinimumScale) {
    return std::numeric_limits<float>::infinity();
  }
  const float sign = delta.w < 0.0f ? -1.0f : 1.0f;
  delta = {delta.x * sign / length, delta.y * sign / length, delta.z * sign / length, delta.w * sign / length};
  // Measure the residual with the normalized rotation the arc evaluation uses, not the slightly
  // non-orthogonal matrix, so the arc lands exactly on the current translation at weight 1.
  const Rotation3 rotation = rotation_from_quaternion(delta);
  float squared = 0.0f;
  for (size_t row = 0; row < 3; ++row) {
    const float rotated = rotation[row][0] * previousTranslation[0] + rotation[row][1] * previousTranslation[1] +
                          rotation[row][2] * previousTranslation[2];
    residual[row] = currentTranslation[row] - rotated;
    squared += residual[row] * residual[row];
  }
  return squared;
}

float travel_limit(float previousZ, float currentZ) noexcept {
  if (previousZ < 0.f && currentZ < 0.f) {
    return std::max(-previousZ, -currentZ) * static_cast<float>(s_stepRetraces);
  }
  return maximum_translation();
}

enum class MotionSpace { World, Screen, Carried };

float travel_limit_squared(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                           MotionSpace space = MotionSpace::World) noexcept {
  // a carried pose comes from accepted camera or attachment motion
  if (space == MotionSpace::Carried) return std::numeric_limits<float>::max();
  const float limit = space == MotionSpace::Screen ? maximum_translation(true)
                                                    : travel_limit(previous.m2.w(), current.m2.w());
  return limit * limit;
}

// The plain gate on the translation change. Draw matching keeps using it: candidates are ranked by
// raw distance, so letting a camera sweep through there could pair the wrong identical instance.
bool within_raw_motion_gate(const Mat3x4<float>& previous, const Mat3x4<float>& current) noexcept {
  const float dx = current.m0.w() - previous.m0.w();
  const float dy = current.m1.w() - previous.m1.w();
  const float dz = current.m2.w() - previous.m2.w();
  return dx * dx + dy * dy + dz * dz <= travel_limit_squared(previous, current);
}

// At least two axes keep a usable scale: a flattened matrix (a shadow projected onto the ground)
// still blends sensibly, while one collapsed to a point (an object hidden by zero scale) must snap.
bool blendable_degenerate(const Mat3x4<float>& matrix) noexcept {
  const std::array<Vec4<float>, 3> rows{matrix.m0, matrix.m1, matrix.m2};
  int usable = 0;
  for (size_t column = 0; column < 3; ++column) {
    const float x = rows[0][column];
    const float y = rows[1][column];
    const float z = rows[2][column];
    const float scale = std::sqrt(x * x + y * y + z * z);
    usable += std::isfinite(scale) && scale >= kMinimumScale ? 1 : 0;
  }
  return usable >= 2;
}

// The teleport gate: a pair is interpolable when either its raw translation change or its
// rotation-compensated one stays under maximum_translation(). Without the compensation, every
// distant object froze into duplicate frames whenever the camera turned quickly.
bool within_motion_gate(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                        MotionSpace space = MotionSpace::World) noexcept {
  const float gate = travel_limit_squared(previous, current, space);
  const float dx = current.m0.w() - previous.m0.w();
  const float dy = current.m1.w() - previous.m1.w();
  const float dz = current.m2.w() - previous.m2.w();
  const float raw = dx * dx + dy * dy + dz * dz;
  if (raw <= gate) {
    return true;
  }
  if (!std::isfinite(raw)) {
    return false;
  }
  Rotation3 previousRotation{};
  Rotation3 currentRotation{};
  std::array<float, 3> previousScale{};
  std::array<float, 3> currentScale{};
  std::array<float, 3> previousTranslation{};
  std::array<float, 3> currentTranslation{};
  Quaternion previousQuaternion{};
  Quaternion currentQuaternion{};
  float skew = 0.f;
  if (!decompose_affine(previous, previousRotation, previousScale, previousTranslation, previousQuaternion, skew) ||
      !decompose_affine(current, currentRotation, currentScale, currentTranslation, currentQuaternion, skew)) {
    return false;
  }
  Quaternion delta{};
  std::array<float, 3> residual{};
  const float compensated = rotation_compensated_residual(previousRotation, currentRotation, previousTranslation,
                                                          currentTranslation, delta, residual);
  return compensated <= gate;
}

struct PreparedAffinePair {
  Mat3x4<float> previous{};
  Mat3x4<float> current{};
  std::array<float, 3> previousScale{};
  std::array<float, 3> currentScale{};
  std::array<float, 3> previousTranslation{};
  std::array<float, 3> currentTranslation{};
  Quaternion previousQuaternion{};
  Quaternion currentQuaternion{};
  // Translation follows the rotation change (an arc around the camera) plus a linear residual,
  // used when that explains the motion better than a straight line (see rotation_compensated_residual).
  Quaternion deltaQuaternion{};
  std::array<float, 3> residual{};
  bool arc = false;
  // A camera of low precision isn't quite square. Far from the origin the skew moves everything, so it stays in.
  bool skewed = false;
  Rotation3 previousStretch{};
  Rotation3 currentStretch{};
  bool linear = false;
  // A linear pair whose basis turned past 90 degrees, or whose mesh has such a bone: blending
  // would fold the mesh, so only the translation is blended and the basis is the current one.
  // A rigid pair that turned as far spins, as a wheel does at speed. It is blended along the turn.
  bool turned = false;
  float quaternionDot = 1.0f;
  bool identical = false;
  bool valid = false;
  // Why an invalid pair was rejected (diagnostics only).
  enum class Reject : uint8_t { None, Moved, Malformed } reject = Reject::None;
};

PreparedAffinePair prepare_indexed_pair(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                                         MotionSpace space = MotionSpace::World) noexcept;

struct DrawChanges {
  bool block = false;
  bool comparable = false;
  bool spins = false;
  bool vertices = false;
};

struct PreparedTransformInterpolation {
  size_t nonIndexedPairOffset = kNoPreparedPair;
  // One for each palette slot. Only a draw with a palette has them.
  std::span<size_t> indexedPairOffsets;
  // Previous-frame entry the projection interpolates from. For a draw that borrowed
  // its matrices from a sibling, that is the sibling's partner.
  size_t previousProjectionEntry = kNoPreparedPair;
  bool indexedValid = false;
  bool reset = false;
  std::optional<DrawChanges> changes;
};

bool same_matrix(const Mat3x4<float>& a, const Mat3x4<float>& b) noexcept { return same_bits(a, b); }

bool same_basis(const Mat3x4<float>& a, const Mat3x4<float>& b) noexcept {
  constexpr size_t Size = 3 * sizeof(float);
  return std::memcmp(&a.m0, &b.m0, Size) == 0 && std::memcmp(&a.m1, &b.m1, Size) == 0 &&
         std::memcmp(&a.m2, &b.m2, Size) == 0;
}

// A matrix as decompose_affine takes it apart.
struct DecomposedPose {
  Rotation3 rotation{};
  std::array<float, 3> scale{};
  std::array<float, 3> translation{};
  Quaternion quaternion{};
  float skew = 0.0f;
  bool valid = false;
};

DecomposedPose decompose(const Mat3x4<float>& matrix) noexcept {
  DecomposedPose pose;
  pose.valid = decompose_affine(matrix, pose.rotation, pose.scale, pose.translation, pose.quaternion, pose.skew);
  return pose;
}

// The matrices of a frame's draws taken apart, as far as something asked for them. Number for number like their
// transforms, two each: the position matrix and the normal matrix.
struct DecomposedPoses {
  std::vector<DecomposedPose> poses;
  std::vector<uint8_t> known;

  void reset(size_t draws) {
    poses.resize(draws * 2);
    known.assign(draws * 2, 0);
  }
  // `parts` are those of `like`. A matrix with the same basis has them too, all but the translation.
  static void fill(DecomposedPose& pose, const Mat3x4<float>& matrix, const Mat3x4<float>& like,
                   const DecomposedPose& parts) noexcept {
    const std::array<float, 3> translation{matrix.m0.w(), matrix.m1.w(), matrix.m2.w()};
    if (parts.valid && same_basis(matrix, like) &&
        std::ranges::all_of(translation, [](float value) { return std::isfinite(value); })) {
      pose = parts;
      pose.translation = translation;
    } else {
      pose = decompose(matrix);
    }
  }
  // several draws can inherit one predecessor. keep misses private to the caller.
  const DecomposedPose& previous(size_t number, const Mat3x4<float>& matrix, DecomposedPose& scratch,
                                 const Mat3x4<float>* like = nullptr, const DecomposedPose* parts = nullptr) const noexcept {
    if (known[number]) return poses[number];
    if (like) fill(scratch, matrix, *like, *parts);
    else scratch = decompose(matrix);
    return scratch;
  }
  const DecomposedPose& record(size_t number, const Mat3x4<float>& matrix, const Mat3x4<float>& like,
                               const DecomposedPose& parts) noexcept {
    fill(poses[number], matrix, like, parts);
    known[number] = 1;
    return poses[number];
  }
};
// This frame's are the previous ones of the next.
DecomposedPoses s_poses;
DecomposedPoses s_previousPoses;

// For two matrices that are not the same.
PreparedAffinePair prepare_affine_pair(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                                       const DecomposedPose& before, const DecomposedPose& after,
                                       MotionSpace space) noexcept {
  PreparedAffinePair pair{.previous = previous, .current = current};
  if (!before.valid || !after.valid) {
    // Sheared or flattened matrices (projected shadows, squashed effects) have no rigid
    // decomposition. Blend their coefficients like palette matrices instead of freezing them, but
    // let a matrix collapsed to a point (hidden) snap rather than shrink and drift from picture to picture.
    if (blendable_degenerate(previous) && blendable_degenerate(current)) {
      auto linearPair = prepare_indexed_pair(previous, current, space);
      // Only skinned bones keep their current basis when turned.
      linearPair.turned = false;
      return linearPair;
    }
    pair.reject = PreparedAffinePair::Reject::Malformed;
    return pair;
  }
  pair.previousScale = before.scale;
  pair.currentScale = after.scale;
  pair.previousTranslation = before.translation;
  pair.currentTranslation = after.translation;
  pair.previousQuaternion = before.quaternion;
  pair.currentQuaternion = after.quaternion;

  float translationDeltaSquared = 0.0f;
  for (size_t i = 0; i < 3; ++i) {
    const float delta = pair.currentTranslation[i] - pair.previousTranslation[i];
    translationDeltaSquared += delta * delta;
  }
  if (!std::isfinite(translationDeltaSquared)) {
    pair.reject = PreparedAffinePair::Reject::Malformed;
    return pair;
  }
  float quaternionDot = pair.previousQuaternion.x * pair.currentQuaternion.x +
                        pair.previousQuaternion.y * pair.currentQuaternion.y +
                        pair.previousQuaternion.z * pair.currentQuaternion.z +
                        pair.previousQuaternion.w * pair.currentQuaternion.w;
  if (!std::isfinite(quaternionDot)) {
    pair.reject = PreparedAffinePair::Reject::Malformed;
    return pair;
  }
  if (quaternionDot < 0.0f) {
    pair.currentQuaternion.x = -pair.currentQuaternion.x;
    pair.currentQuaternion.y = -pair.currentQuaternion.y;
    pair.currentQuaternion.z = -pair.currentQuaternion.z;
    pair.currentQuaternion.w = -pair.currentQuaternion.w;
    quaternionDot = -quaternionDot;
  }
  pair.quaternionDot = quaternionDot;
  // Unless the whole view does (see finalize_frame_interpolation), what turns that far does it in place.
  pair.turned = quaternionDot < kMinimumQuaternionDot;
  const float gate = travel_limit_squared(previous, current, space);
  // Pick whichever motion model explains the change better: a straight line, or the rotation
  // change carrying the translation around the camera plus a small residual. A turning camera makes
  // the second one fit static scenery almost exactly; an object spinning in place keeps the first.
  // Nothing is better than a translation that stays, as that of a normal matrix does.
  const float residualSquared =
      pair.turned || translationDeltaSquared == 0.0f
          ? std::numeric_limits<float>::infinity()
          : rotation_compensated_residual(before.rotation, after.rotation, pair.previousTranslation,
                                          pair.currentTranslation, pair.deltaQuaternion, pair.residual);
  if (!pair.turned && std::isfinite(residualSquared) && residualSquared < translationDeltaSquared) {
    if (residualSquared > gate) {
      pair.reject = PreparedAffinePair::Reject::Moved;
      return pair;
    }
    // Something that spins while it flies can fit a little better by chance, and would swing out of its way.
    // Only what the turn explains for the most part follows it.
    float sweptSquared = 0.0f;
    for (size_t i = 0; i < 3; ++i) {
      const float swept = pair.currentTranslation[i] - pair.residual[i] - pair.previousTranslation[i];
      sweptSquared += swept * swept;
    }
    pair.arc = residualSquared * 4.0f < sweptSquared;
  } else if (translationDeltaSquared > gate) {
    pair.reject = PreparedAffinePair::Reject::Moved;
    return pair;
  }
  if (std::max(before.skew, after.skew) > kSquareSkew) {
    pair.skewed = true;
    pair.previousStretch = stretch_of(previous, pair.previousQuaternion);
    pair.currentStretch = stretch_of(current, pair.currentQuaternion);
  }
  pair.valid = true;
  return pair;
}

PreparedAffinePair prepare_affine_pair(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                                       MotionSpace space = MotionSpace::World) noexcept {
  if (same_matrix(previous, current)) {
    return {.previous = previous, .current = current, .identical = true, .valid = true};
  }
  return prepare_affine_pair(previous, current, decompose(previous), decompose(current), space);
}

// the position and normal share the position's decomposition when their bases match.
void prepare_rigid_pair(size_t partner, size_t draw, MotionSpace space, PreparedAffinePair* out,
                        const PreparedAffinePair* last) noexcept {
  const auto& from = s_previousFrameTransforms[partner].transform;
  const auto& to = s_currentFrameTransforms[draw].transform;
  if (last && same_matrix(last[0].current, to.position) && same_matrix(last[0].previous, from.position) &&
      same_matrix(last[1].current, to.normal) && same_matrix(last[1].previous, from.normal)) {
    out[0] = last[0];
    out[1] = last[1];
    return;
  }
  const bool samePosition = same_matrix(from.position, to.position);
  const bool sameNormal = same_matrix(from.normal, to.normal);
  if (samePosition) out[0] = {.previous = from.position, .current = to.position, .identical = true, .valid = true};
  if (sameNormal) out[1] = {.previous = from.normal, .current = to.normal, .identical = true, .valid = true};
  if (samePosition && sameNormal) return;
  DecomposedPose position;
  const auto& before = s_previousPoses.previous(partner * 2, from.position, position);
  const auto& after = s_poses.record(draw * 2, to.position, from.position, before);
  if (!samePosition) out[0] = prepare_affine_pair(from.position, to.position, before, after, space);
  if (!sameNormal) {
    DecomposedPose normal;
    out[1] = prepare_affine_pair(from.normal, to.normal,
                                 s_previousPoses.previous(partner * 2 + 1, from.normal, normal, &from.position, &before),
                                 s_poses.record(draw * 2 + 1, to.normal, to.position, after), space);
  }
}

// Indexed matrices are final palette transforms, so interpolate coefficients instead
// of decomposing: ((1-t)M0 + tM1)v keeps a shared mesh boundary shared.
PreparedAffinePair prepare_indexed_pair(const Mat3x4<float>& previous,
                                        const Mat3x4<float>& current, MotionSpace space) noexcept {
  PreparedAffinePair pair{
      .previous = previous,
      .current = current,
      .linear = true,
  };
  if (std::memcmp(&previous, &current, sizeof(current)) == 0) {
    pair.identical = true;
    pair.valid = true;
    return pair;
  }

  const std::array<Vec4<float>, 3> previousRows{previous.m0, previous.m1, previous.m2};
  const std::array<Vec4<float>, 3> currentRows{current.m0, current.m1, current.m2};
  for (size_t row = 0; row < 3; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      if (!std::isfinite(previousRows[row][column]) ||
          !std::isfinite(currentRows[row][column])) {
        pair.reject = PreparedAffinePair::Reject::Malformed;
        return pair;
      }
    }
  }

  if (!within_motion_gate(previous, current, space)) {
    pair.reject = PreparedAffinePair::Reject::Moved;
    return pair;
  }
  // Same 90 degree bound as the rigid quaternion gate. For an orthogonal basis the cosines
  // between matching unit columns sum to 1 + 2cos(angle); a sheared or flattened basis only
  // counts as turned when a column reverses.
  std::array<std::array<float, 3>, 3> before{};
  std::array<std::array<float, 3>, 3> after{};
  std::array<float, 3> beforeLength{};
  std::array<float, 3> afterLength{};
  float beforeLongest = 0.0f;
  float afterLongest = 0.0f;
  for (size_t column = 0; column < 3; ++column) {
    before[column] = {previous.m0[column], previous.m1[column], previous.m2[column]};
    after[column] = {current.m0[column], current.m1[column], current.m2[column]};
    beforeLength[column] = std::sqrt(dot3(before[column], before[column]));
    afterLength[column] = std::sqrt(dot3(after[column], after[column]));
    beforeLongest = std::max(beforeLongest, beforeLength[column]);
    afterLongest = std::max(afterLongest, afterLength[column]);
  }
  // A column much shorter than the rest of its basis can swing through zero without the basis
  // turning.
  const float beforeUsable = std::max(kMinimumScale, beforeLongest * 0.1f);
  const float afterUsable = std::max(kMinimumScale, afterLongest * 0.1f);
  float cosineSum = 0.0f;
  size_t usableColumns = 0;
  bool columnReversed = false;
  for (size_t column = 0; column < 3; ++column) {
    if (beforeLength[column] < kMinimumScale || afterLength[column] < kMinimumScale) {
      continue;
    }
    const float cosine = dot3(before[column], after[column]) / (beforeLength[column] * afterLength[column]);
    cosineSum += cosine;
    ++usableColumns;
    columnReversed = columnReversed || (cosine < 0.0f && beforeLength[column] >= beforeUsable &&
                                        afterLength[column] >= afterUsable);
  }
  const auto orthogonal = [](const std::array<std::array<float, 3>, 3>& basis,
                             const std::array<float, 3>& lengths) noexcept {
    constexpr float kMaximumCosine = 0.05f;
    for (size_t first = 0; first < 3; ++first) {
      const size_t second = (first + 1) % 3;
      if (std::abs(dot3(basis[first], basis[second])) > kMaximumCosine * lengths[first] * lengths[second]) {
        return false;
      }
    }
    return true;
  };
  pair.turned = columnReversed || (usableColumns == 3 && cosineSum < 1.0f &&
                                   orthogonal(before, beforeLength) && orthogonal(after, afterLength));
  pair.valid = true;
  return pair;
}

bool evaluate_affine_pair(const PreparedAffinePair& pair, float weight,
                          Mat3x4<float>& output) noexcept {
  if (!pair.valid || pair.identical) {
    output = pair.current;
    return pair.valid;
  }

  if (pair.linear) {
    const std::array<const Vec4<float>*, 3> previousRows{
        &pair.previous.m0, &pair.previous.m1, &pair.previous.m2};
    const std::array<const Vec4<float>*, 3> currentRows{
        &pair.current.m0, &pair.current.m1, &pair.current.m2};
    const std::array<Vec4<float>*, 3> outputRows{&output.m0, &output.m1, &output.m2};
    for (size_t row = 0; row < 3; ++row) {
      for (size_t column = 0; column < 4; ++column) {
        const float before = (*previousRows[row])[column];
        const float after = (*currentRows[row])[column];
        (*outputRows[row])[column] =
            pair.turned && column < 3 ? after : before + (after - before) * weight;
      }
    }
    return true;
  }

  if (pair.turned && pair.quaternionDot < kMinimumSpinDot) {
    output = pair.current;
    for (const auto& [row, axis] : {std::pair{&output.m0, 0}, std::pair{&output.m1, 1}, std::pair{&output.m2, 2}}) {
      row->w() =
          pair.previousTranslation[axis] + (pair.currentTranslation[axis] - pair.previousTranslation[axis]) * weight;
    }
    return true;
  }

  // Most transforms turn little between two frames, so the normalized straight way is stable and
  // skips the transcendentals. The spinning parts need the arc to turn evenly.
  float previousWeight = 1.0f - weight;
  float currentWeight = weight;
  if (pair.quaternionDot < kStraightQuaternionDot) {
    const float angle = std::acos(pair.quaternionDot);
    const float sine = std::sin(angle);
    previousWeight = std::sin(angle * (1.0f - weight)) / sine;
    currentWeight = std::sin(angle * weight) / sine;
  }
  Quaternion interpolated{
      pair.previousQuaternion.x * previousWeight + pair.currentQuaternion.x * currentWeight,
      pair.previousQuaternion.y * previousWeight + pair.currentQuaternion.y * currentWeight,
      pair.previousQuaternion.z * previousWeight + pair.currentQuaternion.z * currentWeight,
      pair.previousQuaternion.w * previousWeight + pair.currentQuaternion.w * currentWeight,
  };
  const float quaternionLength = std::sqrt(interpolated.x * interpolated.x +
                                           interpolated.y * interpolated.y +
                                           interpolated.z * interpolated.z +
                                           interpolated.w * interpolated.w);
  if (!std::isfinite(quaternionLength) || quaternionLength < kMinimumScale) {
    output = pair.current;
    return false;
  }
  interpolated.x /= quaternionLength;
  interpolated.y /= quaternionLength;
  interpolated.z /= quaternionLength;
  interpolated.w /= quaternionLength;

  const auto interpolatedRotation = rotation_from_quaternion(interpolated);
  std::array<float, 3> interpolatedScale{};
  std::array<float, 3> interpolatedTranslation{};
  for (size_t i = 0; i < 3; ++i) {
    interpolatedScale[i] = pair.previousScale[i] +
                           (pair.currentScale[i] - pair.previousScale[i]) * weight;
    // What shrinks is gone at some point, and does not come out of the other side.
    if (weight > 1.0f && interpolatedScale[i] * pair.currentScale[i] < 0.0f) {
      interpolatedScale[i] = 0.0f;
    }
    interpolatedTranslation[i] =
        pair.previousTranslation[i] +
        (pair.currentTranslation[i] - pair.previousTranslation[i]) * weight;
  }
  if (pair.arc) {
    // Carry the previous translation through the same fraction of the rotation change, then add
    // the matching fraction of the residual; at weight 1 this lands exactly on the current one.
    Quaternion partial{
        pair.deltaQuaternion.x * weight,
        pair.deltaQuaternion.y * weight,
        pair.deltaQuaternion.z * weight,
        (1.0f - weight) + pair.deltaQuaternion.w * weight,
    };
    const float partialLength =
        std::sqrt(partial.x * partial.x + partial.y * partial.y + partial.z * partial.z + partial.w * partial.w);
    if (std::isfinite(partialLength) && partialLength >= kMinimumScale) {
      partial.x /= partialLength;
      partial.y /= partialLength;
      partial.z /= partialLength;
      partial.w /= partialLength;
      const auto partialRotation = rotation_from_quaternion(partial);
      for (size_t i = 0; i < 3; ++i) {
        interpolatedTranslation[i] = partialRotation[i][0] * pair.previousTranslation[0] +
                                     partialRotation[i][1] * pair.previousTranslation[1] +
                                     partialRotation[i][2] * pair.previousTranslation[2] +
                                     pair.residual[i] * weight;
      }
    }
  }
  if (pair.skewed) {
    const std::array<Vec4<float>*, 3> rows{&output.m0, &output.m1, &output.m2};
    for (size_t column = 0; column < 3; ++column) {
      std::array<float, 3> stretch{};
      for (size_t i = 0; i < 3; ++i) {
        const float before = pair.previousStretch[i][column];
        const float after = pair.currentStretch[i][column];
        stretch[i] = before + (after - before) * weight;
        if (i == column && weight > 1.0f && stretch[i] * after < 0.0f) {
          stretch[i] = 0.0f;
        }
      }
      for (size_t row = 0; row < 3; ++row) {
        (*rows[row])[column] = dot3(interpolatedRotation[row], stretch);
      }
    }
    for (size_t row = 0; row < 3; ++row) {
      rows[row]->w() = interpolatedTranslation[row];
    }
    return true;
  }
  // Column scale mirrors decompose_affine: the reconstruction is R*S, with
  // each scale component applied down its column.
  output = {
      {interpolatedRotation[0][0] * interpolatedScale[0],
       interpolatedRotation[0][1] * interpolatedScale[1],
       interpolatedRotation[0][2] * interpolatedScale[2], interpolatedTranslation[0]},
      {interpolatedRotation[1][0] * interpolatedScale[0],
       interpolatedRotation[1][1] * interpolatedScale[1],
       interpolatedRotation[1][2] * interpolatedScale[2], interpolatedTranslation[1]},
      {interpolatedRotation[2][0] * interpolatedScale[0],
       interpolatedRotation[2][1] * interpolatedScale[1],
       interpolatedRotation[2][2] * interpolatedScale[2], interpolatedTranslation[2]},
  };
  return true;
}

bool interpolate_affine_impl(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                             float weight, Mat3x4<float>& output) noexcept {
  return evaluate_affine_pair(prepare_affine_pair(previous, current), weight, output);
}

Mat4x4<float> interpolate_projection(const Mat4x4<float>& previous, const Mat4x4<float>& current,
                                     float weight) noexcept {
  Mat4x4<float> result = current;
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      const float before = previous[row][column];
      const float after = current[row][column];
      if (std::isfinite(before) && std::isfinite(after)) {
        result[row][column] = before + (after - before) * weight;
      }
    }
  }
  return result;
}
} // namespace

bool interpolate_transform(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                           float weight, Mat3x4<float>& output) noexcept {
  return interpolate_affine_impl(previous, current, std::clamp(weight, 0.0f, 1.0f), output);
}

bool interpolate_transform_midpoint(const Mat3x4<float>& previous, const Mat3x4<float>& current,
                                    Mat3x4<float>& output) noexcept {
  return interpolate_transform(previous, current, 0.5f, output);
}

bool interpolate_indexed_transform(const Mat3x4<float>& previous,
                                   const Mat3x4<float>& current, float weight,
                                   Mat3x4<float>& output) noexcept {
  return evaluate_affine_pair(prepare_indexed_pair(previous, current),
                              std::clamp(weight, 0.0f, 1.0f), output);
}

float transform_match_distance_squared(const Mat3x4<float>& previous,
                                       const Mat3x4<float>& current) noexcept {
  // Translation dominates in game units; the 3x3 part only breaks ties between
  // repeated meshes at the same origin.
  double distance = 0.0;
  const std::array<Vec4<float>, 3> previousRows{previous.m0, previous.m1, previous.m2};
  const std::array<Vec4<float>, 3> currentRows{current.m0, current.m1, current.m2};
  for (size_t row = 0; row < 3; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      const double delta = static_cast<double>(currentRows[row][column]) - previousRows[row][column];
      distance += delta * delta;
    }
  }
  if (!std::isfinite(distance) || distance > std::numeric_limits<float>::max()) {
    return std::numeric_limits<float>::infinity();
  }
  return static_cast<float>(distance);
}

namespace {
// 2*current - previous. Not a valid rigid transform, but it is only a matching
// reference and its one-frame error stays far below instance spacing.
Mat3x4<float> extrapolate_transform(const Mat3x4<float>& previous,
                                    const Mat3x4<float>& current) noexcept {
  Mat3x4<float> predicted{};
  const std::array<const Vec4<float>*, 3> previousRows{&previous.m0, &previous.m1, &previous.m2};
  const std::array<const Vec4<float>*, 3> currentRows{&current.m0, &current.m1, &current.m2};
  const std::array<Vec4<float>*, 3> predictedRows{&predicted.m0, &predicted.m1, &predicted.m2};
  for (size_t row = 0; row < 3; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      (*predictedRows[row])[column] =
          2.0f * (*currentRows[row])[column] - (*previousRows[row])[column];
    }
  }
  return predicted;
}
} // namespace

float snapshot_match_distance_squared(const FrameTransformEntry& previousEntry,
                                      const FrameTransformSnapshot& current) noexcept {
  const FrameTransformSnapshot& previous = previousEntry.transform;
  if (static_cast<bool>(previous.indexedMatrices) != static_cast<bool>(current.indexedMatrices)) {
    return std::numeric_limits<float>::infinity();
  }
  if (!current.indexedMatrices) {
    // Match against the predicted position, falling back to the last known one for
    // entries with no motion history.
    const Mat3x4<float>& reference =
        previousEntry.confidence ? previousEntry.predictedPosition : previous.position;
    return transform_match_distance_squared(reference, current.position);
  }

  if (previous.usedMatrixMask == 0 || current.usedMatrixMask == 0) {
    return std::numeric_limits<float>::infinity();
  }

  // PNMTXIDX is an absolute palette slot baked into the vertices, so nearest matching
  // swaps joint histories. A changed mask has no safe correspondence: leave the draw.
  if (previous.usedMatrixMask != current.usedMatrixMask) {
    return std::numeric_limits<float>::infinity();
  }

  double distance = 0.0;
  size_t matchedMatrices = 0;
  for (size_t currentIndex = 0; currentIndex < MaxPnMtx; ++currentIndex) {
    if ((current.usedMatrixMask & (1u << currentIndex)) == 0) {
      continue;
    }
    const float matrixDistance = transform_match_distance_squared(
        previous.indexedMatrices->position[currentIndex],
        current.indexedMatrices->position[currentIndex]);
    if (!std::isfinite(matrixDistance)) {
      return std::numeric_limits<float>::infinity();
    }
    distance += matrixDistance;
    ++matchedMatrices;
  }
  if (matchedMatrices == 0 || !std::isfinite(distance) ||
      distance > std::numeric_limits<float>::max()) {
    return std::numeric_limits<float>::infinity();
  }
  return static_cast<float>(distance / static_cast<double>(matchedMatrices));
}

FrameInterpolationDrawIdentity make_interpolation_draw_identity(HashType geometry, HashType pipeline,
                                                                HashType texture,
                                                                HashType matrixTopology) noexcept {
  // A texture animation must not move a draw's history onto a look-alike that showed that
  // frame last time, so the texture only breaks ties (see finalize_frame_interpolation).
  return {
      .combined = xxh3_hash(geometry, xxh3_hash(matrixTopology, pipeline)),
      .pipeline = pipeline,
      .texture = texture,
      .matrixTopology = matrixTopology,
      .shape = xxh3_hash(geometry, matrixTopology),
  };
}

void set_frame_interpolation_fps(uint32_t targetFps) noexcept {
  if (targetFps != DisplayRate && targetFps < LowestInterpolationFps) {
    targetFps = 0;
  }
  detail::g_frameInterpolationFps.store(std::min(targetFps, HighestInterpolationFps), std::memory_order_release);
  // A reconfiguration starts a fresh diagnostic window.
  s_diagFramesSealed.store(0, std::memory_order_relaxed);
  s_diagFramesLowMatch.store(0, std::memory_order_relaxed);
  s_diagFramesLate.store(0, std::memory_order_relaxed);
  s_diagCuts.store(0, std::memory_order_relaxed);
}

void report_producer_paced(bool paced) noexcept {
  if (!paced) {
    s_diagFramesLate.fetch_add(1, std::memory_order_relaxed);
  }
}

void set_step_retraces(uint32_t retraces) noexcept { s_stepRetraces = std::max(retraces, 1u); }

void begin_frame_interpolation(bool recording) noexcept {
  s_currentVertices.clear();
  s_snapshotBytes = 0;
  s_skinCount = 0;
  const uint32_t targetFps = frame_interpolation_fps();
  if (!recording || s_frameOpen || targetFps != s_previousInterpolationFps) {
    recycle_transform_entries(s_previousFrameTransforms, s_previousDraws);
    s_previousVertices.clear();
    s_previousInterpolationFps = targetFps;
  }
  s_frameOpen = recording && targetFps != 0;
  detail::g_frameInterpolationRecording.store(recording && targetFps != 0, std::memory_order_release);
  // Normally empty (finalize swapped and recycled); an aborted frame can leave
  // entries behind, whose matrix blocks go back to the pool here.
  for (const auto& draw : s_currentDraws) {
    if (!draw.owned) {
      s_lookOrder.try_emplace(draw.look);
    }
  }
  recycle_transform_entries(s_currentFrameTransforms, s_currentDraws);
  s_previousLooks.build(s_previousDraws, &DrawSummary::look,
                        [](uint32_t draw) { return !s_previousDraws[draw].owned && !s_previousDraws[draw].kept; });
  // Looks that are gone stay in there until they are too many, so that a stable scene does not allocate.
  if (s_lookOrder.size() > s_previousDraws.size() + 256) {
    s_lookOrder.clear();
  }
  s_blocks.clear();
  s_knownMotionOf.clear();
  s_firstSinceCopy = 0;
  s_pendingPatch = {};
  s_firstOfPicture = 0;
  s_skinLooks = s_pictures.empty() ? &s_previousLooks : nullptr;
  s_pictures.clear();
  s_needsNativePose = false;
  // A matrix that stays loaded gives its draws the same numbers in every frame.
  for (auto& source : g_gxState.pnMtxSources) {
    source.draws = 0;
  }
  s_perspectiveCandidates = 0;
  s_perspectiveMatchable = 0;
  s_perspectiveMatches = 0;
}

namespace {
// Where a palette slot's matrix was in the previous frame, as far as another draw with the same matrix tells.
struct ResolvedSlot {
  const Mat3x4<float>* position = nullptr;
  const Mat3x4<float>* normal = nullptr;
  // Which matrix it is, among those that are resolved.
  uint32_t bone = 0;
};

size_t first_slot(uint16_t mask) noexcept { return static_cast<size_t>(std::countr_zero(mask)); }

// Whether two poses can belong to one object that moved, and was not put elsewhere.
bool moved_on(const FrameTransformSnapshot& previous, const FrameTransformSnapshot& current) noexcept {
  if (static_cast<bool>(previous.indexedMatrices) != static_cast<bool>(current.indexedMatrices)) {
    return false;
  }
  if (!current.indexedMatrices) {
    return within_motion_gate(previous.position, current.position);
  }
  if (previous.usedMatrixMask != current.usedMatrixMask || current.usedMatrixMask == 0) {
    return false;
  }
  const size_t slot = first_slot(current.usedMatrixMask);
  return within_motion_gate(previous.indexedMatrices->position[slot], current.indexedMatrices->position[slot]);
}

// Whether one of two draws of the scene is an effect of that kind, and the other has a place of its own. They are not
// the same, however alike they look.
bool different_spaces(const FrameTransformEntry& previous, const FrameTransformEntry& current) noexcept {
  return !current.flat && !previous.transform.indexedMatrices && !current.transform.indexedMatrices &&
         in_view_space(previous.transform.position) != in_view_space(current.transform.position);
}

// Whether a draw can be what another one was in the previous frame.
bool continues(const FrameTransformEntry& previous, const FrameTransformEntry& current) noexcept {
  if (!current.flat) {
    return !different_spaces(previous, current) && moved_on(previous.transform, current.transform);
  }
  if (previous.transform.indexedMatrices || current.transform.indexedMatrices) {
    return false;
  }
  const auto& from = previous.transform.position;
  const auto& to = current.transform.position;
  const float dx = to.m0.w() - from.m0.w();
  const float dy = to.m1.w() - from.m1.w();
  const float dz = to.m2.w() - from.m2.w();
  return dx * dx + dy * dy + dz * dz <= maximum_translation(true) * maximum_translation(true);
}

// Whether a matrix has a name (object_matrix), and not just a place in memory.
bool has_name(uint64_t source) noexcept { return (source & ObjectMatrix) != 0; }

// Whether two draws are known not to belong to the same object.
bool different_objects(const DrawSummary& previous, const DrawSummary& current) noexcept {
  return (has_name(previous.source) && has_name(current.source) && previous.source != current.source) ||
         (!current.flat && !previous.indexed && !current.indexed && previous.attached != current.attached);
}

// A draw whose matrix has a name or a known place in memory.
struct PlacedDraw {
  HashType group = 0;
  uint64_t source = 0;
  size_t draw = 0;

  auto operator<=>(const PlacedDraw&) const = default;
};

enum class Sources : uint8_t { Names, Places, Any };

// Lists such draws without a partner, in the order of their group and that name or place.
template <typename GroupOf>
void list_placed_draws(const std::vector<DrawSummary>& draws, const std::vector<FrameTransformEntry>& entries,
                       const std::vector<uint8_t>& matched, bool flat, Sources sources, const GroupOf& groupOf,
                       std::vector<PlacedDraw>& placed) {
  placed.clear();
  for (size_t i = 0; i < draws.size(); ++i) {
    const auto& draw = draws[i];
    if (draw.source != 0 && draw.flat == flat && !draw.kept && matched[i] == 0 &&
        (sources == Sources::Any || has_name(draw.source) == (sources == Sources::Names))) {
      placed.push_back({.group = groupOf(entries[i]), .source = draw.source, .draw = i});
    }
  }
  std::ranges::sort(placed);
}

// Pairs the draws of the scene whose matrices have the same name, and that look alike as far as `groupOf` tells. An
// object that is drawn several times is so in the same order. One that was put elsewhere has no past.
template <typename GroupOf, typename Accept, typename Reject>
void pair_objects(const std::vector<uint8_t>& currentMatched, const std::vector<uint8_t>& previousMatched,
                  const GroupOf& groupOf, const Accept& accept, const Reject& reject) {
  static std::vector<PlacedDraw> current;
  static std::vector<PlacedDraw> previous;
  list_placed_draws(s_currentDraws, s_currentFrameTransforms, currentMatched, false, Sources::Names, groupOf, current);
  if (current.empty()) {
    return;
  }
  list_placed_draws(s_previousDraws, s_previousFrameTransforms, previousMatched, false, Sources::Names, groupOf,
                    previous);
  const auto key = [](const PlacedDraw& draw) { return std::pair{draw.group, draw.source}; };
  for (size_t c = 0, p = 0; c < current.size() && p < previous.size();) {
    if (key(current[c]) < key(previous[p])) {
      ++c;
    } else if (key(previous[p]) < key(current[c])) {
      ++p;
    } else {
      if (continues(s_previousFrameTransforms[previous[p].draw], s_currentFrameTransforms[current[c].draw])) {
        accept(previous[p].draw, current[c].draw);
      } else {
        reject(previous[p].draw, current[c].draw);
      }
      ++c;
      ++p;
    }
  }
}

// Pairs the 2D draws. A pane of a layout has its matrix in the same place for as long as it exists, whatever it shows.
template <typename Accept>
void pair_panes(const std::vector<uint8_t>& currentMatched, const Accept& accept) {
  static std::vector<PlacedDraw> current;
  static std::vector<PlacedDraw> previous;
  // Nothing is matched yet, so the last frame's list still holds, if that frame does.
  previous.swap(current);
  if (s_previousDraws.empty()) {
    previous.clear();
  }
  const auto number = [](const FrameTransformEntry& entry) {
    return combine_identity(xxh3_hash(entry.sourceDraw), entry.transform.viewportIdentity);
  };
  list_placed_draws(s_currentDraws, s_currentFrameTransforms, currentMatched, true, Sources::Any, number, current);
  const auto same = [](const PlacedDraw& a, const PlacedDraw& b) { return a.group == b.group && a.source == b.source; };
  const auto before = [](const PlacedDraw& a, const PlacedDraw& b) {
    return a.group != b.group ? a.group < b.group : a.source < b.source;
  };
  // Several draws from one place, as from the stack, say nothing.
  const auto alone = [&same](const std::vector<PlacedDraw>& draws, size_t i) {
    return (i == 0 || !same(draws[i - 1], draws[i])) && (i + 1 == draws.size() || !same(draws[i], draws[i + 1]));
  };
  for (size_t c = 0, p = 0; c < current.size() && p < previous.size();) {
    if (before(current[c], previous[p])) {
      ++c;
    } else if (before(previous[p], current[c])) {
      ++p;
    } else {
      if (alone(current, c) && alone(previous, p) &&
          continues(s_previousFrameTransforms[previous[p].draw], s_currentFrameTransforms[current[c].draw])) {
        accept(previous[p].draw, current[c].draw);
      }
      ++c;
      ++p;
    }
  }
}

// A pane of a drum (turning_drum.hpp) that turned so far since the previous frame that its panes handed on their
// pictures.
struct HandedPane {
  static constexpr uint32_t None = UINT32_MAX;

  uint32_t draw = 0;
  // The same pane in the previous frame, whose picture it shows until then.
  uint32_t before = 0;
  // The picture that goes from the upper pane to the lower one: who had it in the previous frame, and who has it now.
  uint32_t giver = None;
  uint32_t taker = None;
  bool upper = false;
  // How tall a fully open side is, and how far this pane is off the middle of its side at most.
  float height = 0.f;
  float beside = 0.f;
  DrumTurn turn;
};
std::vector<HandedPane> s_handedPanes;

// Whether a 2D draw is not turned.
bool upright(const Mat3x4<float>& pose) noexcept {
  const float limit = 1e-4f * pose.m0.x();
  return pose.m0.x() > 0.f && std::abs(pose.m0.y()) <= limit && std::abs(pose.m1.x()) <= limit;
}

// pair changing textures by the pane that hands them over.
void find_turning_drums(std::vector<size_t>& partners) {
  struct Pane {
    uint32_t draw = 0;
    uint32_t before = 0;
  };
  static std::vector<Pane> panes;
  static std::vector<Pane> changed;
  s_handedPanes.clear();
  panes.clear();
  changed.clear();
  for (size_t draw = 0; draw < s_currentFrameTransforms.size(); ++draw) {
    const auto& entry = s_currentFrameTransforms[draw];
    if (!entry.flat || entry.owned || entry.source == 0 || partners[draw] >= s_previousFrameTransforms.size()) {
      continue;
    }
    const auto& before = s_previousFrameTransforms[partners[draw]];
    if (before.source != entry.source || before.sourceDraw != entry.sourceDraw ||
        before.identity.combined != entry.identity.combined || entry.transform.indexedMatrices ||
        before.transform.indexedMatrices || !upright(entry.transform.position) || !upright(before.transform.position)) {
      continue;
    }
    const Pane pane{.draw = static_cast<uint32_t>(draw), .before = static_cast<uint32_t>(partners[draw])};
    panes.push_back(pane);
    if (before.identity.texture != entry.identity.texture) {
      changed.push_back(pane);
    }
  }
  const auto now = [](const Pane& pane) -> const Mat3x4<float>& {
    return s_currentFrameTransforms[pane.draw].transform.position;
  };
  const auto then = [](const Pane& pane) -> const Mat3x4<float>& {
    return s_previousFrameTransforms[pane.before].transform.position;
  };
  // One above the other.
  const auto same_column = [](const Mat3x4<float>& a, const Mat3x4<float>& b) {
    return std::abs(a.m0.w() - b.m0.w()) <= 0.5f && std::abs(a.m0.x() - b.m0.x()) <= 0.01f * a.m0.x();
  };
  const auto sides_of = [](const Mat3x4<float>& upper, const Mat3x4<float>& lower, float height) {
    return DrumSides{.upper = {.open = upper.m1.y() / height, .middle = upper.m1.w()},
                     .lower = {.open = lower.m1.y() / height, .middle = lower.m1.w()}};
  };
  for (const auto& one : changed) {
    for (const auto& other : panes) {
      const bool isAbove = now(one).m1.w() > now(other).m1.w();
      const auto& upper = isAbove ? one : other;
      const auto& lower = isAbove ? other : one;
      const auto& upperNow = s_currentFrameTransforms[upper.draw];
      const auto& lowerNow = s_currentFrameTransforms[lower.draw];
      if (upper.draw == lower.draw || partners[upper.draw] == SIZE_MAX || partners[lower.draw] == SIZE_MAX ||
          upperNow.identity.combined != lowerNow.identity.combined || !same_column(now(upper), now(lower)) ||
          !same_column(then(upper), then(lower)) || !(now(upper).m1.w() > now(lower).m1.w()) ||
          !(then(upper).m1.w() > then(lower).m1.w())) {
        continue;
      }
      // How tall a fully open side is. A picture is square then: other panes above each other are not.
      const float height = std::hypot(now(upper).m1.y(), now(lower).m1.y());
      if (!(std::abs(height - now(upper).m0.x()) <= 0.04f * height)) {
        continue;
      }
      const auto before = sides_of(then(upper), then(lower), height);
      const auto after = sides_of(now(upper), now(lower), height);
      if (!DrumTurn::fit(before) || !DrumTurn::fit(after)) {
        continue;
      }
      // One of the two may show the same as before, if two pictures in a row are alike. It may also have turned farther
      // than that, past pictures that nobody knows.
      const auto& upperBefore = s_previousFrameTransforms[upper.before];
      const auto& lowerBefore = s_previousFrameTransforms[lower.before];
      const bool handsOn = upperBefore.identity.texture == lowerNow.identity.texture;
      if (!handsOn && (upperBefore.identity.texture == upperNow.identity.texture ||
                       lowerBefore.identity.texture == lowerNow.identity.texture)) {
        continue;
      }
      const auto turn = handsOn ? DrumTurn::between(before, after) : std::nullopt;
      // What lies on a side goes with it, such as the background of its picture.
      const auto lies_on = [&](const Pane& pane, const Pane& side) {
        const auto close = [height](const Mat3x4<float>& a, const Mat3x4<float>& b, float distance) {
          return std::abs(a.m1.y() - b.m1.y()) <= 0.01f * height && std::abs(a.m1.w() - b.m1.w()) <= distance / 4.f;
        };
        return s_currentFrameTransforms[pane.draw].transform.viewportIdentity ==
                   s_currentFrameTransforms[side.draw].transform.viewportIdentity &&
               same_column(now(pane), now(side)) && same_column(then(pane), then(side)) &&
               close(now(pane), now(side), now(upper).m1.w() - now(lower).m1.w()) &&
               close(then(pane), then(side), then(upper).m1.w() - then(lower).m1.w());
      };
      const size_t first = s_handedPanes.size();
      for (const auto& pane : panes) {
        const bool onUpper = lies_on(pane, upper);
        if (!onUpper && !lies_on(pane, lower)) {
          continue;
        }
        partners[pane.draw] = SIZE_MAX;
        if (!turn) {
          continue;
        }
        const auto& side = onUpper ? upper : lower;
        // It is off the middle by most where the other side is fully open.
        const float otherBefore = onUpper ? before.lower.open : before.upper.open;
        const float otherAfter = onUpper ? after.lower.open : after.upper.open;
        const float other = std::max(otherBefore, otherAfter);
        const float off =
            otherAfter >= otherBefore ? now(pane).m1.w() - now(side).m1.w() : then(pane).m1.w() - then(side).m1.w();
        constexpr float Closed = 0.05f;
        s_handedPanes.push_back({
            .draw = pane.draw,
            .before = pane.before,
            .upper = onUpper,
            .height = height,
            .beside = other > Closed ? off / other : 0.f,
            .turn = *turn,
        });
      }
      const auto handed = std::span{s_handedPanes}.subspan(first);
      for (auto& giver : handed) {
        const auto& given = s_previousFrameTransforms[giver.before].identity;
        const auto taker = std::ranges::find_if(handed, [&](const HandedPane& pane) {
          const auto& taken = s_currentFrameTransforms[pane.draw].identity;
          return !pane.upper && pane.taker == HandedPane::None && taken.combined == given.combined &&
                 taken.texture == given.texture;
        });
        if (giver.upper && taker != handed.end()) {
          giver.giver = taker->giver = giver.before;
          giver.taker = taker->taker = taker->draw;
        }
      }
    }
  }
}

// How the camera of a view moved since the previous frame, as the scenery tells.
struct ViewCamera {
  // Two cameras may share a viewport, as in the award ceremony. Their projections are not the same.
  HashType viewport = 0;
  Mat4x4<float> projection{};
  // Among the cameras of its viewport.
  uint32_t number = 0;
  CameraMotionVote vote;
  // From the new view to the one before. Empty without scenery.
  std::optional<Affine> toPrevious;
  std::optional<Affine> toCurrent;
  // A draw of the previous frame that this camera saw.
  size_t previousEntry = kNoPreparedPair;
  // How far the camera went.
  double step = 0.0;
  // The camera was put elsewhere, and nothing between here and there was ever to be seen. Of the views before the
  // pairing: hardly anything in the picture was in the previous one.
  bool cut = false;
};
std::vector<ViewCamera> s_cameras;
std::vector<ViewCamera> s_previousCameras;

bool same_projection(const Mat4x4<float>& a, const Mat4x4<float>& b) noexcept { return same_bits(a, b); }

// The camera that a draw was seen by. Its own if the scenery tells how that one moved, or else another one of the view.
const ViewCamera* camera_of(const FrameTransformSnapshot& transform) noexcept {
  if (s_cameras.size() == 1) {
    const auto& camera = s_cameras.front();
    return camera.viewport == transform.viewportIdentity ? &camera : nullptr;
  }
  const ViewCamera* found = nullptr;
  for (const auto& camera : s_cameras) {
    if (camera.viewport != transform.viewportIdentity) {
      continue;
    }
    if (camera.toPrevious && same_projection(camera.projection, transform.projection)) {
      return &camera;
    }
    if (found == nullptr || (camera.toPrevious && !found->toPrevious)) {
      found = &camera;
    }
  }
  return found;
}

// estimate the view from unambiguous scenery before assigning repeated instances. `before` has the number of each look
// in the previous frame.
std::vector<ViewCamera> scenery_views(std::span<const uint32_t> before) {
  std::vector<ViewCamera> views;
  s_knownMotions.clear();
  s_knownMotionOf.assign(s_currentDraws.size(), UINT32_MAX);
  for (const auto& [key, number] : s_lookOrder) {
    // what is left of an earlier frame does not count
    if (number >= s_currentLooks.size() || s_currentLooks.key(number) != key) continue;
    if (before[number] == DrawGroups::None) continue;
    const auto group = s_currentLooks[number];
    const auto previousGroup = s_previousLooks[before[number]];
    if (group.size() != 1 || previousGroup.size() != 1) continue;
    const auto& draw = s_currentDraws[group.front()];
    if (!draw.solid || draw.flat || draw.kept || draw.indexed) continue;
    const auto& previousDraw = s_previousDraws[previousGroup.front()];
    if (!previousDraw.solid || previousDraw.indexed || different_objects(previousDraw, draw)) continue;
    const auto& now = s_currentFrameTransforms[group.front()];
    const auto& old = s_previousFrameTransforms[previousGroup.front()];
    const auto& t = now.transform;
    auto view = std::ranges::find_if(views, [&](const ViewCamera& v) {
      return v.viewport == t.viewportIdentity && same_projection(v.projection, t.projection);
    });
    if (view == views.end()) {
      views.push_back(
          {.viewport = t.viewportIdentity, .projection = t.projection, .previousEntry = previousGroup.front()});
      view = views.end() - 1;
    }
    s_knownMotionOf[group.front()] = static_cast<uint32_t>(s_knownMotions.size());
    auto& known = s_knownMotions.emplace_back(KnownMotion{.partner = previousGroup.front()});
    view->vote.add(old.transform.position, t.position, now.vertices, &known.motion);
  }
  for (auto& view : views) {
    CameraMotionVote::Support support;
    view.toPrevious = view.vote.decide(1, &support);
    if (support.votes < 2) view.toPrevious.reset();
    if (!view.toPrevious) continue;
    view.toCurrent = view.toPrevious->inverse();
    view.cut = looks_elsewhere(view.projection, *view.toPrevious);
  }
  return views;
}

// inherit motion only along an uninterrupted chain of validated poses
void continue_track(FrameTransformEntry& now, const FrameTransformEntry& old, const ViewCamera* camera) {
  const auto& from = old.transform.position;
  const auto& to = now.transform.position;
  if (!now.flat && !within_raw_motion_gate(from, to)) return;
  now.predictedPosition = extrapolate_transform(from, to);
  now.relative = camera && camera->toCurrent && same_projection(camera->projection, now.transform.projection) &&
                 same_projection(old.transform.projection,
                                 s_previousFrameTransforms[camera->previousEntry].transform.projection);
  const auto origin = now.relative ? camera->toCurrent->origin_after(from)
                                   : std::array<double, 3>{from.m0.w(), from.m1.w(), from.m2.w()};
  const std::array<double, 3> current{to.m0.w(), to.m1.w(), to.m2.w()};
  double error = 0., speed = 0.;
  std::array<float, 3> carried{};
  for (size_t i = 0; i < 3; ++i) {
    carried[i] = old.velocity[i];
    if (now.relative) {
      const auto& row = camera->toCurrent->rows[i];
      carried[i] = static_cast<float>(row[0] * old.velocity[0] + row[1] * old.velocity[1] + row[2] * old.velocity[2]);
    }
    now.velocity[i] = static_cast<float>((current[i] - origin[i]) / s_stepRetraces);
    const double change = now.velocity[i] - carried[i];
    error += change * change;
    speed += carried[i] * carried[i];
  }
  const double depth = std::abs(to.m2.w());
  const bool steady = old.confidence && old.relative == now.relative &&
                      error <= 0.0625 * speed + 1e-6 * depth * depth;
  now.confidence = steady ? 2 : 1;
  if (steady) {
    for (size_t i = 0; i < 3; ++i) now.velocity[i] = std::lerp(now.velocity[i], carried[i], 0.25f);
  }
}

std::array<float, 3> move_point(const std::array<float, 3>& point, const Affine& motion) noexcept {
  std::array<float, 3> result;
  for (size_t axis = 0; axis < 3; ++axis) {
    const auto& row = motion.rows[axis];
    result[axis] = static_cast<float>(row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3]);
  }
  return result;
}

// all matching passes use the same predicted position, even when the frame rate changes. asking again changes nothing
void predict_track(const std::vector<ViewCamera>& views, FrameTransformEntry& old) {
  if (!old.confidence) return;
  const auto& transform = old.transform;
  const auto& p = transform.position;
  std::array<float, 3> place{p.m0.w(), p.m1.w(), p.m2.w()};
  for (size_t i = 0; i < 3; ++i) place[i] += old.velocity[i] * s_stepRetraces;
  if (old.relative) {
    const auto view = std::ranges::find_if(views, [&](const ViewCamera& v) {
      return v.toCurrent && v.viewport == transform.viewportIdentity &&
             same_projection(s_previousFrameTransforms[v.previousEntry].transform.projection, transform.projection);
    });
    if (view == views.end()) return;
    place = move_point(place, *view->toCurrent);
  }
  old.predictedPosition.m0.w() = place[0];
  old.predictedPosition.m1.w() = place[1];
  old.predictedPosition.m2.w() = place[2];
}

// Where a draw of the previous frame is by now if it stood still, and if it went on as before.
std::array<std::array<float, 3>, 2> expected_places(const std::vector<ViewCamera>& views, FrameTransformEntry& old) {
  const auto place_of = [](const Mat3x4<float>& pose) { return std::array{pose.m0.w(), pose.m1.w(), pose.m2.w()}; };
  auto still = place_of(old.transform.position);
  const auto view = std::ranges::find_if(views, [&](const ViewCamera& v) {
    return v.toCurrent && v.viewport == old.transform.viewportIdentity &&
           same_projection(s_previousFrameTransforms[v.previousEntry].transform.projection, old.transform.projection);
  });
  if (view != views.end()) still = move_point(still, *view->toCurrent);
  if (!old.confidence) return {still, still};
  predict_track(views, old);
  return {still, place_of(old.predictedPosition)};
}

// A game may fill a new buffer of matrices every frame. When one look-alike less is drawn, the others all move up a
// place there: they seem to have jumped to where another one was.
bool places_moved_on(const std::vector<ViewCamera>& views, std::span<const std::pair<size_t, size_t>> pairs,
                     std::span<const PlacedDraw> previous) {
  constexpr float Closer = 8.f * 8.f;
  constexpr size_t MaxInstances = 256;
  static std::vector<std::array<std::array<float, 3>, 2>> expected;
  // a palette has no single position to predict
  if (previous.size() < 2 || previous.size() > MaxInstances || s_previousDraws[previous.front().draw].indexed) {
    return false;
  }
  expected.clear();
  size_t jumped = 0;
  for (const auto& [from, to] : pairs) {
    const auto& pose = s_currentFrameTransforms[to].transform.position;
    const std::array<float, 3> place{pose.m0.w(), pose.m1.w(), pose.m2.w()};
    const auto distance_to = [&place](const std::array<std::array<float, 3>, 2>& places) {
      return std::min(distance_squared(places[0], place), distance_squared(places[1], place));
    };
    const float distance = distance_to(expected_places(views, s_previousFrameTransforms[from]));
    const float tolerance = 0.01f * place[2];
    if (!(distance > tolerance * tolerance)) continue;
    if (expected.empty()) {
      for (const auto& old : previous) {
        expected.push_back(expected_places(views, s_previousFrameTransforms[old.draw]));
      }
    }
    jumped += std::ranges::any_of(expected, [&](const auto& other) { return distance_to(other) * Closer < distance; });
    if (jumped * 2 > pairs.size()) return true;
  }
  return false;
}

// pair look-alikes by the locations of their matrices
template <typename Accept>
void pair_nearest_places(const std::vector<ViewCamera>& views, std::span<const PlacedDraw> current,
                         std::span<const PlacedDraw> previous, const Accept& accept) {
  const auto ambiguous = [](std::span<const PlacedDraw> draws) {
    return std::ranges::adjacent_find(draws, {}, &PlacedDraw::source) != draws.end();
  };
  if (current.empty() || previous.empty() || ambiguous(current) || ambiguous(previous)) {
    return;
  }
  // when a whole buffer moves, its nearest ends can belong to different parts
  const bool shifted = current.front().source != previous.front().source &&
                       std::ranges::equal(current, previous, [&](const PlacedDraw& a, const PlacedDraw& b) {
                         return a.source - current.front().source == b.source - previous.front().source;
                       });
  const auto isolated = [](std::span<const PlacedDraw> draws, const PlacedDraw& draw, uint64_t shift) {
    const auto i = &draw - draws.data();
    return (i == 0 || shift < draw.source - draws[i - 1].source) &&
           (i + 1 == std::ssize(draws) || shift < draws[i + 1].source - draw.source);
  };
  const auto nearest = [](std::span<const PlacedDraw> draws, uint64_t source) -> const PlacedDraw* {
    const auto after = std::ranges::lower_bound(draws, source, {}, &PlacedDraw::source);
    if (after == draws.begin()) {
      return &*after;
    }
    const auto before = after - 1;
    if (after == draws.end()) {
      return &*before;
    }
    const uint64_t up = after->source - source;
    const uint64_t down = source - before->source;
    return up == down ? nullptr : up < down ? &*after : &*before;
  };
  static std::vector<std::pair<size_t, size_t>> pairs;
  pairs.clear();
  for (const auto& draw : current) {
    const auto* partner = nearest(previous, draw.source);
    if (partner == nullptr || nearest(current, partner->source) != &draw) {
      continue;
    }
    if (shifted && draw.source != partner->source && &draw - current.data() != partner - previous.data()) {
      continue;
    }
    const auto [low, high] = std::minmax(draw.source, partner->source);
    if (isolated(current, draw, high - low) && isolated(previous, *partner, high - low) &&
        continues(s_previousFrameTransforms[partner->draw], s_currentFrameTransforms[draw.draw])) {
      pairs.emplace_back(partner->draw, draw.draw);
    }
  }
  if (places_moved_on(views, pairs, previous)) return;
  for (const auto& [from, to] : pairs) accept(from, to);
}

bool outside_view(const Mat4x4<float>& lens, const std::array<double, 3>& place) noexcept {
  const auto clip = [&](const Vec4<float>& row) {
    return row[0] * place[0] + row[1] * place[1] + row[2] * place[2] + row[3];
  };
  const auto w = clip(lens.m3);
  return std::abs(clip(lens.m0)) > w || std::abs(clip(lens.m1)) > w;
}

void pair_scenery(const std::vector<ViewCamera>& views, std::span<const uint32_t> current,
                  std::span<const uint32_t> previous, std::vector<uint8_t>& currentMatched,
                  std::vector<uint8_t>& previousMatched, std::vector<size_t>& partners) {
  constexpr size_t MaxInstances = 256;
  if (current.empty() || current.size() > MaxInstances || previous.size() > MaxInstances) return;
  // one or two arrivals are no group
  if (previous.empty() && current.size() < 3) return;
  const auto& look = s_currentDraws[current.front()];
  if (look.flat || look.indexed) return;
  const auto unfit = [&look](const std::vector<DrawSummary>& draws, const std::vector<uint8_t>& matched) {
    return [&draws, &matched, &look](uint32_t index) {
      const auto& draw = draws[index];
      return matched[index] || draw.indexed || has_name(draw.source) || draw.texture != look.texture || draw.attached;
    };
  };
  if (std::ranges::any_of(current, unfit(s_currentDraws, currentMatched)) ||
      std::ranges::any_of(previous, unfit(s_previousDraws, previousMatched))) return;
  const auto& first = s_currentFrameTransforms[current.front()];
  const auto view = std::ranges::find_if(views, [&](const ViewCamera& v) {
    return v.viewport == first.transform.viewportIdentity && same_projection(v.projection, first.transform.projection);
  });
  if (view == views.end() || !view->toPrevious || view->cut) return;
  const auto& oldLens = s_previousFrameTransforms[view->previousEntry].transform.projection;
  struct Known {
    std::array<double, 3> place;
    double tolerance;
    bool tracked;
  };
  std::array<Known, MaxInstances> known;
  for (size_t j = 0; j < previous.size(); ++j) {
    auto& old = s_previousFrameTransforms[previous[j]];
    if (!same_projection(oldLens, old.transform.projection)) return;
    const bool tracking = old.relative && old.confidence == 2;
    if (tracking) predict_track(views, old);
    const auto& reference = tracking ? old.predictedPosition : old.transform.position;
    known[j] = {{reference.m0.w(), reference.m1.w(), reference.m2.w()},
                tracking && old.travelSquared > 1e-6f ? 0.01 : 0.001,
                tracking};
  }
  std::array<size_t, MaxInstances> matches;
  std::array<bool, MaxInstances> used{};
  std::array<bool, MaxInstances> arrivals{};
  std::array<bool, MaxInstances> tracked{};
  size_t count = 0;
  for (size_t i = 0; i < current.size(); ++i) {
    const auto& e = s_currentFrameTransforms[current[i]];
    if (!same_projection(view->projection, e.transform.projection)) return;
    const auto& pose = e.transform.position;
    const std::array<double, 3> fixed = view->toPrevious->origin_after(pose);
    const std::array<double, 3> seen{pose.m0.w(), pose.m1.w(), pose.m2.w()};
    const double depth = std::abs(fixed[2]);
    matches[i] = SIZE_MAX;
    for (size_t j = 0; j < previous.size(); ++j) {
      const auto& old = known[j];
      const auto& place = old.tracked ? seen : fixed;
      const double tolerance = old.tolerance * depth;
      const double dx = place[0] - old.place[0];
      // nearly all of them are too far away in one direction already
      if (std::abs(dx) > tolerance * 1.001) continue;
      const double dy = place[1] - old.place[1];
      const double dz = place[2] - old.place[2];
      if (!(dx * dx + dy * dy + dz * dz < tolerance * tolerance)) continue;
      if (matches[i] != SIZE_MAX || used[j]) return;
      matches[i] = previous[j];
      tracked[i] = old.tracked;
      used[j] = true;
      ++count;
    }
    if (matches[i] == SIZE_MAX) {
      arrivals[i] = outside_view(oldLens, fixed);
      if (previous.empty() && !arrivals[i]) return;
    }
  }
  if (previous.empty()) {
    // a whole group can enter the view at once
    for (const auto index : current) s_currentFrameTransforms[index].followsCamera = true;
    return;
  }
  const bool groupAgrees = count * 3 >= 2 * std::max(current.size(), previous.size());
  // reserve edge crossings, but leave moving objects for the ordinary matching passes
  for (size_t i = 0; i < current.size(); ++i) {
    if (!groupAgrees && !tracked[i]) continue;
    auto& e = s_currentFrameTransforms[current[i]];
    if (matches[i] == SIZE_MAX) {
      if (!arrivals[i]) continue;
      e.followsCamera = true;
    }
    if (matches[i] != SIZE_MAX) previousMatched[matches[i]] = 1;
    partners[current[i]] = matches[i];
    currentMatched[current[i]] = 1;
  }
  if (!groupAgrees) return;
  const auto& forward = view->toCurrent;
  for (size_t j = 0; j < previous.size(); ++j) {
    const auto& pose = s_previousFrameTransforms[previous[j]].transform.position;
    if (!used[j] && forward && outside_view(view->projection, forward->origin_after(pose))) {
      previousMatched[previous[j]] = 1;
    }
  }
}

// A field of grass comes in batches, each with the matrices of several tufts, and other tufts in every frame. Batches
// look alike, but where the matrices were tells that the tufts stand still, whatever batch they were in.
void pair_standing_palettes(const std::vector<ViewCamera>& views, std::vector<uint8_t>& currentMatched,
                            std::vector<uint8_t>& previousMatched, std::vector<size_t>& partners) {
  constexpr size_t MaxPlaces = 4096;
  if (std::ranges::none_of(views, [](const ViewCamera& view) { return view.toPrevious && !view.cut; })) return;
  static DrawGroups currentPalettes;
  static DrawGroups previousPalettes;
  currentPalettes.build(s_currentDraws, &DrawSummary::stable, [&](uint32_t draw) {
    const auto& now = s_currentDraws[draw];
    return now.indexed && !now.flat && !now.owned && currentMatched[draw] == 0;
  });
  if (currentPalettes.size() == 0) return;
  previousPalettes.build(s_previousDraws, &DrawSummary::stable, [&](uint32_t draw) {
    const auto& old = s_previousDraws[draw];
    return old.indexed && !old.flat && !old.owned && !old.kept && previousMatched[draw] == 0;
  });
  struct Place {
    std::array<float, 3> at;
    // which of its group
    uint32_t number;
    uint32_t slot;
  };
  static std::vector<Place> places;
  // how many matrices each of a group has in the slots they were in
  static std::vector<uint32_t> inPlace;
  for (uint32_t number = 0; number < currentPalettes.size(); ++number) {
    const uint32_t known = previousPalettes.find(currentPalettes.key(number));
    if (known == DrawGroups::None) continue;
    const auto previous = previousPalettes[known];
    places.clear();
    for (uint32_t which = 0; which < previous.size() && places.size() <= MaxPlaces; ++which) {
      const auto& old = s_previousFrameTransforms[previous[which]].transform;
      for (uint32_t mask = old.usedMatrixMask; mask != 0; mask &= mask - 1) {
        const auto slot = static_cast<uint32_t>(std::countr_zero(mask));
        const auto& pose = old.indexedMatrices->position[slot];
        const std::array at{pose.m0.w(), pose.m1.w(), pose.m2.w()};
        if (std::ranges::all_of(at, [](float value) { return std::isfinite(value); })) places.push_back({at, which, slot});
      }
    }
    if (places.empty() || places.size() > MaxPlaces) continue;
    std::ranges::sort(places, {}, [](const Place& place) { return place.at[0]; });
    bool regrouped = false;
    // which of them had no more than a few in their old places
    static std::vector<uint32_t> strangers;
    strangers.clear();
    for (const uint32_t draw : currentPalettes[number]) {
      auto& entry = s_currentFrameTransforms[draw];
      const auto& now = entry.transform;
      const auto view = std::ranges::find_if(views, [&](const ViewCamera& v) {
        return v.viewport == now.viewportIdentity && same_projection(v.projection, now.projection);
      });
      if (view == views.end() || !view->toPrevious || view->cut) continue;
      uint32_t slots = 0;
      uint32_t standing = 0;
      inPlace.assign(previous.size(), 0);
      for (uint32_t mask = now.usedMatrixMask; mask != 0; mask &= mask - 1) {
        const auto slot = static_cast<uint32_t>(std::countr_zero(mask));
        const auto was = view->toPrevious->origin_after(now.indexedMatrices->position[slot]);
        const double tolerance = 0.001 * std::abs(was[2]);
        ++slots;
        if (!std::isfinite(was[0]) || !std::isfinite(tolerance)) continue;
        const auto left = [](const Place& place) { return double{place.at[0]}; };
        bool stands = false;
        for (auto place = std::ranges::lower_bound(places, was[0] - tolerance, {}, left);
             place != places.end() && place->at[0] <= was[0] + tolerance; ++place) {
          if (std::abs(place->at[1] - was[1]) > tolerance || std::abs(place->at[2] - was[2]) > tolerance) continue;
          stands = true;
          inPlace[place->number] += place->slot == slot ? 1u : 0u;
        }
        standing += stands ? 1u : 0u;
      }
      if (standing * 2 <= slots) {
        if (standing != 0) strangers.push_back(draw);
        continue;
      }
      // A body that only moves an arm has all that stands in the slots it was in. It is the same draw.
      uint32_t same = UINT32_MAX;
      bool body = false;
      for (uint32_t which = 0; which < previous.size(); ++which) {
        if (inPlace[which] < standing) continue;
        body = true;
        const uint32_t old = previous[which];
        if (previousMatched[old] != 0 || different_objects(s_previousDraws[old], s_currentDraws[draw]) ||
            s_previousFrameTransforms[old].transform.usedMatrixMask != now.usedMatrixMask) continue;
        const HashType look = s_previousDraws[old].look;
        if (look == s_currentDraws[draw].look) {
          // shared roots cannot tell two moving limbs apart
          if (same != UINT32_MAX && s_previousDraws[same].look == look) {
            same = UINT32_MAX;
            break;
          }
          same = old;
          continue;
        }
        // another mesh of the same body keeps its own past
        if (same == UINT32_MAX && s_currentLooks.find(look) == DrawGroups::None) same = old;
      }
      if (same != UINT32_MAX) {
        partners[draw] = same;
        previousMatched[same] = 1;
        currentMatched[draw] = 1;
      } else if (!body) {
        entry.followsCamera = true;
        currentMatched[draw] = 1;
        regrouped = true;
      }
    }
    // the rest of a field that was dealt out anew has no past either, only tufts that weren't there
    for (const uint32_t draw : strangers) {
      if (!regrouped) break;
      s_currentFrameTransforms[draw].followsCamera = true;
      currentMatched[draw] = 1;
    }
  }
}

// A draw of a crowd of look-alikes. Those of the previous frame are where they are expected by now.
struct CrowdDraw {
  Mat3x4<float> pose{};
  HashType texture = 0;
  uint32_t draw = 0;
};

// Those of a crowd that are still looked at, in the order of their place on the axis of the search. Every value has an
// array of its own, so that the compiler can compare several draws at once.
struct CrowdLane {
  static constexpr size_t Block = 64;

  std::array<std::vector<float>, 3> place;
  // the square of how far off its expected place it can be, infinity if that is not known
  std::vector<float> stray;
  std::vector<uint32_t> draw;
  // Where it is in its crowd.
  std::vector<uint32_t> number;

  [[nodiscard]] size_t size() const noexcept { return draw.size(); }
  void resize(size_t size) {
    for (auto& axis : place) axis.resize(size);
    stray.resize(size);
    draw.resize(size);
    number.resize(size);
  }
  void drop_matched(const std::vector<uint8_t>& matched) {
    size_t kept = 0;
    for (size_t i = 0; i < draw.size(); ++i) {
      const bool keep = matched[draw[i]] == 0;
      for (auto& axis : place) axis[kept] = axis[i];
      stray[kept] = stray[i];
      draw[kept] = draw[i];
      number[kept] = number[i];
      kept += keep ? 1 : 0;
    }
    resize(kept);
  }
  // Marks which draws of a block are not known to be too far from there, or gone. False if there are none.
  bool mark_close(size_t begin, size_t count, const std::array<float, 3>& from, float tooFar, bool settled,
                  std::array<uint32_t, Block>& marks) const noexcept {
    const float* x = place[0].data() + begin;
    const float* y = place[1].data() + begin;
    const float* z = place[2].data() + begin;
    const float* gone = stray.data() + begin;
    const auto [fromX, fromY, fromZ] = from;
    const uint32_t anywhere = settled ? 0 : 1;
    uint32_t any = 0;
    for (size_t i = 0; i < count; ++i) {
      const float dx = fromX - x[i];
      const float dy = fromY - y[i];
      const float dz = fromZ - z[i];
      const float off = dx * dx + dy * dy + dz * dz;
      // A NaN is not known to be anything.
      const uint32_t mark = static_cast<uint32_t>(!(off > tooFar)) &
                            (anywhere | static_cast<uint32_t>(!(off > gone[i])));
      marks[i] = mark;
      any |= mark;
    }
    return any != 0;
  }
};

// transform_match_distance_squared, but only as exact as a float, for the compiler to vectorize.
float rough_match_distance_squared(const Mat3x4<float>& previous, const Mat3x4<float>& current) noexcept {
  std::array<float, 4> sums{};
  for (size_t column = 0; column < 4; ++column) {
    const float x = current.m0[column] - previous.m0[column];
    const float y = current.m1[column] - previous.m1[column];
    const float z = current.m2[column] - previous.m2[column];
    sums[column] = x * x + y * y + z * z;
  }
  return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

// A number that sorts like that finite place.
uint32_t sortable(float place) noexcept {
  const auto bits = std::bit_cast<uint32_t>(place == 0.f ? 0.f : place);
  return (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
}

// What is known to move is about where it was expected, even if it turned back, or gone.
double stray_limit(const FrameTransformEntry& previous, double nearby) noexcept {
  if (!previous.confidence) return std::numeric_limits<double>::infinity();
  return std::max(nearby, 2.0 * std::sqrt(dot3(previous.velocity, previous.velocity)) * s_stepRetraces);
}

bool is_gone(const FrameTransformEntry& previous, const FrameTransformEntry& current, double nearby) noexcept {
  const auto& expected = previous.predictedPosition;
  const auto& found = current.transform.position;
  const std::array<float, 3> off{found.m0.w() - expected.m0.w(), found.m1.w() - expected.m1.w(),
                                 found.m2.w() - expected.m2.w()};
  return std::sqrt(dot3(off, off)) > stray_limit(previous, nearby);
}

// Pairs those of two groups of look-alikes that have no partner yet.
void match_look_alikes(const std::vector<ViewCamera>& views, std::span<const uint32_t> currentGroup,
                       std::span<const uint32_t> previousGroup, bool allowOrderedFallback,
                       std::vector<uint8_t>& currentMatched, std::vector<uint8_t>& previousMatched,
                       std::vector<size_t>& partners) {
  // Up to this many pairs are simply all compared, and up to this many are listed without a look at their places.
  constexpr size_t AllPairsLimit = 1024;
  constexpr size_t UnplacedPairsLimit = 64;
  // Bounds the comparisons for indexed groups, which have no single translation to search by.
  constexpr size_t MaximumAssignmentEdges = 16384;
  // Bounds a step of the search for the others. Only a swarm in one place reaches it, which is the CPU-deformed shape
  // the ordered fallback exists for.
  constexpr size_t MaximumStepEdges = 65536;
  constexpr size_t MaximumStepPairs = 4 * MaximumStepEdges;
  constexpr double Everywhere = std::numeric_limits<double>::infinity();

  static std::vector<uint32_t> currentAlone;
  static std::vector<uint32_t> previousAlone;
  const auto list_alone = [](std::span<const uint32_t> group, const std::vector<uint8_t>& matched,
                             std::vector<uint32_t>& alone) {
    alone.clear();
    for (const uint32_t draw : group) {
      if (!matched[draw]) alone.push_back(draw);
    }
    return !alone.empty();
  };
  if (!list_alone(currentGroup, currentMatched, currentAlone) ||
      !list_alone(previousGroup, previousMatched, previousAlone)) {
    return;
  }
  const auto pair = [&](uint32_t previous, uint32_t current) {
    partners[current] = previous;
    previousMatched[previous] = 1;
    currentMatched[current] = 1;
  };

  // even a lone sprite can be a replacement. check its motion once the camera is known.
  if (previousAlone.size() == 1 && currentAlone.size() == 1) {
    if (!different_objects(s_previousDraws[previousAlone.front()], s_currentDraws[currentAlone.front()])) {
      pair(previousAlone.front(), currentAlone.front());
    }
    return;
  }

  const auto orderedFallback = [&] {
    // a changed batch size shifts draw indices across unrelated objects
    if (!allowOrderedFallback || previousAlone.size() != currentAlone.size()) {
      return;
    }
    for (size_t i = 0; i < currentAlone.size(); ++i) {
      // Submission order shifts when the transparent sort reorders or culling drops an
      // instance; leave over-gate pairs unmatched so they snap instead of sweeping.
      if (different_objects(s_previousDraws[previousAlone[i]], s_currentDraws[currentAlone[i]])) {
        continue;
      }
      const auto& previousEntry = s_previousFrameTransforms[previousAlone[i]];
      const auto& currentEntry = s_currentFrameTransforms[currentAlone[i]];
      if (currentEntry.flat ? !continues(previousEntry, currentEntry)
                            : !previousEntry.transform.indexedMatrices && !currentEntry.transform.indexedMatrices &&
                                  !within_raw_motion_gate(previousEntry.transform.position,
                                                          currentEntry.transform.position)) {
        continue;
      }
      pair(previousAlone[i], currentAlone[i]);
    }
  };

  const size_t allPairs = previousAlone.size() * currentAlone.size();
  const auto indexed = [](const std::vector<DrawSummary>& draws) {
    return [&draws](uint32_t draw) { return draws[draw].indexed; };
  };
  const bool anyIndexed = std::ranges::any_of(currentAlone, indexed(s_currentDraws)) ||
                          std::ranges::any_of(previousAlone, indexed(s_previousDraws));
  const bool searches = !anyIndexed && allPairs > AllPairsLimit;
  if (!searches && allPairs > MaximumAssignmentEdges) {
    orderedFallback();
    return;
  }

  // Previous entries are matched against their predicted position, so look for them there
  // (see snapshot_match_distance_squared), along the axis that spreads them the most.
  static std::vector<CrowdDraw> currentCrowd;
  static std::vector<CrowdDraw> previousCrowd;
  currentCrowd.clear();
  previousCrowd.clear();
  for (const uint32_t draw : currentAlone) {
    currentCrowd.push_back({.pose = s_currentFrameTransforms[draw].transform.position,
                            .texture = s_currentDraws[draw].texture,
                            .draw = draw});
  }
  for (const uint32_t draw : previousAlone) {
    auto& entry = s_previousFrameTransforms[draw];
    predict_track(views, entry);
    previousCrowd.push_back({.pose = entry.confidence ? entry.predictedPosition : entry.transform.position,
                             .texture = s_previousDraws[draw].texture,
                             .draw = draw});
  }
  const bool placed = !anyIndexed && allPairs > UnplacedPairsLimit;
  const auto place = [placed](const CrowdDraw& draw) {
    return placed ? std::array{draw.pose.m0.w(), draw.pose.m1.w(), draw.pose.m2.w()} : std::array<float, 3>{};
  };
  size_t axis = 0;
  double spread = 0.0;
  if (placed) {
    std::array<double, 3> low{Everywhere, Everywhere, Everywhere};
    std::array<double, 3> high{-Everywhere, -Everywhere, -Everywhere};
    for (const auto& old : previousCrowd) {
      const auto at = place(old);
      for (size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(at[i])) continue;
        low[i] = std::min(low[i], static_cast<double>(at[i]));
        high[i] = std::max(high[i], static_cast<double>(at[i]));
      }
    }
    for (size_t i = 0; i < 3; ++i) {
      if (high[i] - low[i] > spread) {
        spread = high[i] - low[i];
        axis = i;
      }
    }
  }
  static CrowdLane currentLane;
  static CrowdLane previousLane;
  // Without those that are nowhere on that axis.
  const auto line_up = [&](const std::vector<CrowdDraw>& crowd, CrowdLane& lane) {
    static std::vector<uint64_t> order;
    order.clear();
    for (uint32_t i = 0; i < crowd.size(); ++i) {
      const float at = place(crowd[i])[axis];
      if (std::isfinite(at)) order.push_back(uint64_t{sortable(at)} << 32 | i);
    }
    if (placed) std::sort(order.begin(), order.end());
    lane.resize(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
      const auto number = static_cast<uint32_t>(order[i]);
      const auto at = place(crowd[number]);
      for (size_t j = 0; j < 3; ++j) lane.place[j][i] = at[j];
      lane.stray[i] = std::numeric_limits<float>::infinity();
      lane.draw[i] = crowd[number].draw;
      lane.number[i] = number;
    }
    return !order.empty();
  };
  if (!line_up(currentCrowd, currentLane) || !line_up(previousCrowd, previousLane)) {
    return;
  }
  const double spacing = spread / static_cast<double>(previousLane.size());
  const double nearby = spacing * 4.0;
  if (searches) {
    for (size_t i = 0; i < previousLane.size(); ++i) {
      const double limit = stray_limit(s_previousFrameTransforms[previousLane.draw[i]], nearby);
      previousLane.stray[i] = static_cast<float>(limit * limit * 1.001);
    }
  }
  const size_t most = std::min(currentAlone.size(), previousAlone.size());
  const auto mostFound = [&](size_t pairs) { return searches && pairs * 2 >= most; };

  // Those that a step still looks at.
  static CrowdLane waiting;
  static CrowdLane available;
  // The pairs that a step found, and their order: the bits of the distance, whether the textures differ, and which of
  // the pairs it is.
  static std::vector<uint64_t> edges;
  static std::vector<uint64_t> nearestFirst;
  constexpr uint64_t OtherTexture = uint64_t{1} << 31;
  static_assert(MaximumStepEdges + 1 < OtherTexture);
  const auto pair_key = [](uint32_t previous, uint32_t current) { return uint64_t{current} << 32 | previous; };
  // The draws of a lane that are within reach of a place. It only moves on, as those places are in order as well.
  struct Window {
    size_t begin = 0;
    size_t end = 0;

    void move_to(const std::vector<float>& places, double at, double reach) noexcept {
      while (begin < places.size() && places[begin] < at - reach) ++begin;
      while (end < places.size() && places[end] <= at + reach) ++end;
    }
  };
  // Lists the pairs of draws still alone whose distance is in that range. False if there are too many.
  const auto gather = [&](float nearer, double reach, bool sameTextureOnly, bool settled) {
    edges.clear();
    nearestFirst.clear();
    // The distance has the translation in it. A little more for how it was rounded.
    const double window = reach * 1.001;
    const float farthest = static_cast<float>(reach * reach);
    const float tooFar = farthest * 1.001f + 1e-37f;
    const auto& places = waiting.place[axis];
    // The limits count all pairs within the window, also those with a previous draw that has a partner. The edges
    // are only too many if another such pair comes after them, by the order of the draws and then of the lane.
    uint64_t lastPair = 0;
    if (waiting.size() * previousLane.size() > MaximumStepEdges) {
      size_t pairs = 0;
      Window all;
      for (size_t w = 0; w < waiting.size(); ++w) {
        all.move_to(previousLane.place[axis], places[w], window);
        if (all.begin == all.end) continue;
        pairs += all.end - all.begin;
        if (pairs > MaximumStepPairs) return false;
        lastPair = std::max(lastPair, pair_key(previousLane.draw[all.end - 1], waiting.draw[w]));
      }
    }
    Window looked;
    std::array<uint32_t, CrowdLane::Block> marks;
    for (size_t w = 0; w < waiting.size(); ++w) {
      looked.move_to(available.place[axis], places[w], window);
      const std::array<float, 3> from{waiting.place[0][w], waiting.place[1][w], waiting.place[2][w]};
      const auto& now = currentCrowd[waiting.number[w]];
      const auto& currentEntry = s_currentFrameTransforms[now.draw];
      for (size_t begin = looked.begin; begin < looked.end; begin += CrowdLane::Block) {
        const size_t count = std::min(CrowdLane::Block, looked.end - begin);
        if (!available.mark_close(begin, count, from, tooFar, settled, marks)) continue;
        for (size_t i = 0; i < count; ++i) {
          if (marks[i] == 0) continue;
          const auto& old = previousCrowd[available.number[begin + i]];
          const bool sameTexture = old.texture == now.texture;
          if (sameTextureOnly && !sameTexture) continue;
          if (!anyIndexed && rough_match_distance_squared(old.pose, now.pose) > tooFar) continue;
          const auto& previousEntry = s_previousFrameTransforms[old.draw];
          const float distance = anyIndexed ? snapshot_match_distance_squared(previousEntry, currentEntry.transform)
                                            : transform_match_distance_squared(old.pose, now.pose);
          if (!std::isfinite(distance) || distance <= nearer || distance > farthest) continue;
          if (settled && is_gone(previousEntry, currentEntry, nearby)) continue;
          // Drop pairs past the translation gate (`<=` also drops a NaN delta): they can only
          // render as a snap, and matching them steals a neighbor's true partner.
          if (!currentEntry.flat && !previousEntry.transform.indexedMatrices &&
              !currentEntry.transform.indexedMatrices &&
              !within_raw_motion_gate(previousEntry.transform.position, currentEntry.transform.position)) {
            continue;
          }
          if (different_objects(s_previousDraws[old.draw], s_currentDraws[now.draw]) ||
              (currentEntry.flat && !continues(previousEntry, currentEntry))) {
            continue;
          }
          nearestFirst.push_back(uint64_t{std::bit_cast<uint32_t>(distance)} << 32 |
                                 (sameTexture ? 0 : OtherTexture) | edges.size());
          edges.push_back(pair_key(old.draw, now.draw));
          if (edges.size() > MaximumStepEdges + 1) return false;
        }
      }
    }
    return edges.size() <= MaximumStepEdges || std::ranges::find(edges, lastPair) != edges.end();
  };

  // Draws that are closer together than this are listed at once, as the square of a step would be no normal float.
  const bool steps = spread > (searches ? 0.0 : 1e-12);
  static std::vector<uint64_t> ties;
  struct Assignment {
    size_t pairs = 0;
    double cost = 0.0;
    bool sameTextures = true;
    bool tooMany = false;
  };
  // Pairs the nearest draws first. Nearly all of them are close to where they are expected, so look there, and
  // further away only for those that are left. Gives up once it costs as much as `worth`.
  const auto assign = [&](bool sameTextureFirst, double worth) {
    Assignment done;
    for (int pass = sameTextureFirst ? 0 : 1; pass < 2; ++pass) {
      waiting = currentLane;
      available = previousLane;
      size_t dropped = 0;
      float nearer = -1.f;
      double reach = steps ? spacing / 16.0 : Everywhere;
      while (done.pairs < most) {
        if (dropped != done.pairs) {
          waiting.drop_matched(currentMatched);
          available.drop_matched(previousMatched);
          dropped = done.pairs;
        }
        if (!gather(nearer, reach, pass == 0, reach > nearby && mostFound(done.pairs))) {
          done.tooMany = true;
          return done;
        }
        std::sort(nearestFirst.begin(), nearestFirst.end());
        for (size_t i = 0; i < nearestFirst.size();) {
          const uint64_t rank = nearestFirst[i] / OtherTexture;
          // Co-located layers tie on distance; keep each on the texture it had, and those in the order of their draws.
          ties.clear();
          for (; i < nearestFirst.size() && nearestFirst[i] / OtherTexture == rank; ++i) {
            const uint64_t edge = edges[nearestFirst[i] % OtherTexture];
            if (!previousMatched[static_cast<uint32_t>(edge)] && !currentMatched[edge >> 32]) ties.push_back(edge);
          }
          if (ties.size() > 1) std::sort(ties.begin(), ties.end());
          for (const uint64_t edge : ties) {
            const auto previous = static_cast<uint32_t>(edge);
            const auto current = static_cast<uint32_t>(edge >> 32);
            if (previousMatched[previous] || currentMatched[current]) continue;
            pair(previous, current);
            done.cost += std::bit_cast<float>(static_cast<uint32_t>(rank >> 1));
            done.sameTextures = done.sameTextures && (rank & 1) == 0;
            ++done.pairs;
            if (done.cost >= worth || done.pairs == most) return done;
          }
        }
        if (reach == Everywhere) break;
        nearer = static_cast<float>(reach * reach);
        reach = reach < spread ? reach * 4.0 : Everywhere;
      }
    }
    return done;
  };
  const auto unassign = [&] {
    for (const uint32_t current : currentAlone) {
      if (currentMatched[current]) {
        previousMatched[partners[current]] = 0;
        currentMatched[current] = 0;
        partners[current] = SIZE_MAX;
      }
    }
  };
  const auto nearest = assign(false, Everywhere);
  if (nearest.tooMany) {
    unassign();
    orderedFallback();
    return;
  }
  // Nearest-first lets a flashing look-alike keep its own history, but look-alikes that keep
  // their textures are told apart better by texture when that explains the motion with less.
  // Draws left over after the texture pass must pair as nearest-first paired them.
  // Where nearest-first kept all textures, the texture pass would only repeat it.
  if (!nearest.sameTextures) {
    static std::vector<size_t> nearestPrevious;
    nearestPrevious.clear();
    for (const uint32_t current : currentAlone) {
      nearestPrevious.push_back(partners[current]);
    }
    unassign();
    const auto textured = assign(true, nearest.cost);
    bool better = !textured.tooMany && textured.pairs >= nearest.pairs && textured.cost < nearest.cost;
    for (size_t i = 0; i < currentAlone.size() && better; ++i) {
      const uint32_t current = currentAlone[i];
      better = !currentMatched[current] || partners[current] == nearestPrevious[i] ||
               s_previousDraws[partners[current]].texture == s_currentDraws[current].texture;
    }
    if (!better) {
      unassign();
      for (size_t i = 0; i < currentAlone.size(); ++i) {
        if (nearestPrevious[i] != SIZE_MAX) pair(static_cast<uint32_t>(nearestPrevious[i]), currentAlone[i]);
      }
    }
  }
  if (mostFound(nearest.pairs)) {
    // What is left is new, and no later guess may pair it with what is gone.
    for (const uint32_t current : currentAlone) {
      if (!has_name(s_currentDraws[current].source)) currentMatched[current] = 1;
    }
  }
}

// Finds out for each draw which one of the previous frame it was, or SIZE_MAX.
void find_partners(std::vector<size_t>& partners) {
  // Frame-persistent matching scratch: sized to the frame's draw count, so a
  // stable scene performs no matching allocations at all after warm-up.
  static std::vector<uint8_t> previousMatched;
  static std::vector<uint8_t> currentMatched;
  partners.assign(s_currentDraws.size(), SIZE_MAX);
  previousMatched.assign(s_previousDraws.size(), 0);
  // A draw that the guest keeps a picture of has no past.
  currentMatched.clear();
  for (const auto& draw : s_currentDraws) {
    currentMatched.push_back(draw.kept ? 1 : 0);
  }
  s_currentLooks.build(s_currentDraws, &DrawSummary::look, [](uint32_t draw) { return !s_currentDraws[draw].owned; });
  // The number of each look in the previous frame.
  static std::vector<uint32_t> before;
  before.clear();
  for (uint32_t number = 0; number < s_currentLooks.size(); ++number) {
    const HashType key = s_currentLooks.key(number);
    s_lookOrder[key] = number;
    before.push_back(s_previousLooks.find(key));
  }

  uint32_t placedDraws = 0;
  const auto accept = [&](size_t previousIndex, size_t currentIndex) {
    partners[currentIndex] = previousIndex;
    previousMatched[previousIndex] = 1;
    currentMatched[currentIndex] = 1;
    ++placedDraws;
  };
  const auto reject = [&](size_t previousIndex, size_t currentIndex) {
    previousMatched[previousIndex] = 1;
    currentMatched[currentIndex] = 1;
  };
  static std::vector<PlacedDraw> currentPlaced;
  static std::vector<PlacedDraw> previousPlaced;
  // First what the names of the matrices tell, or their places in memory. A draw that has no look-alike needs no
  // telling by its place.
  const auto look = [](const FrameTransformEntry& entry) { return entry.identity.combined; };
  const auto shape = [](const FrameTransformEntry& entry) {
    return combine_identity(entry.identity.shape, entry.transform.viewportIdentity);
  };
  pair_panes(currentMatched, accept);
  pair_objects(currentMatched, previousMatched, look, accept, reject);
  const auto views = frame_interpolation_active() ? scenery_views(before) : std::vector<ViewCamera>{};
  // Lists the draws that are known by a place in memory. False if that tells nothing: there are none, or several with
  // one place.
  const auto list_places = [](std::span<const uint32_t> group, const std::vector<DrawSummary>& draws,
                              const std::vector<uint8_t>& matched, std::vector<PlacedDraw>& placed) {
    placed.clear();
    for (const uint32_t index : group) {
      const uint64_t source = draws[index].source;
      if (source != 0 && !has_name(source) && matched[index] == 0) {
        if (!placed.empty() && placed.back().source == source) return false;
        placed.push_back({.source = source, .draw = index});
      }
    }
    std::ranges::sort(placed, {}, &PlacedDraw::source);
    return !placed.empty();
  };
  // Draws of the scene whose look is new.
  static std::vector<uint32_t> newLooks;
  newLooks.clear();
  pair_standing_palettes(views, currentMatched, previousMatched, partners);
  // The groups have no draws in common, so each is done before the next one.
  for (uint32_t number = 0; number < s_currentLooks.size(); ++number) {
    const auto current = s_currentLooks[number];
    if (before[number] == DrawGroups::None) {
      pair_scenery(views, current, {}, currentMatched, previousMatched, partners);
      for (const uint32_t draw : current) {
        if (!s_currentDraws[draw].flat) newLooks.push_back(draw);
      }
      continue;
    }
    const auto previous = s_previousLooks[before[number]];
    if (current.size() + previous.size() > 2) {
      pair_scenery(views, current, previous, currentMatched, previousMatched, partners);
      if (list_places(current, s_currentDraws, currentMatched, currentPlaced) &&
          list_places(previous, s_previousDraws, previousMatched, previousPlaced)) {
        pair_nearest_places(views, currentPlaced, previousPlaced, accept);
      }
    }
    match_look_alikes(views, current, previous, false, currentMatched, previousMatched, partners);
  }
  // An object that changes its material (a star, a fade) is still the same.
  pair_objects(currentMatched, previousMatched, shape, accept, reject);
  list_placed_draws(s_currentDraws, s_currentFrameTransforms, currentMatched, false, Sources::Places, shape,
                    currentPlaced);
  previousPlaced.clear();
  if (!currentPlaced.empty()) {
    list_placed_draws(s_previousDraws, s_previousFrameTransforms, previousMatched, false, Sources::Places, shape,
                      previousPlaced);
  }
  for (size_t c = 0, p = 0; c < currentPlaced.size() && p < previousPlaced.size();) {
    const HashType group = std::max(currentPlaced[c].group, previousPlaced[p].group);
    const auto run = [group](const std::vector<PlacedDraw>& placed, size_t& at) {
      while (at < placed.size() && placed[at].group < group) {
        ++at;
      }
      const size_t begin = at;
      while (at < placed.size() && placed[at].group == group) {
        ++at;
      }
      return std::span{placed}.subspan(begin, at - begin);
    };
    const auto currentRun = run(currentPlaced, c);
    const auto previousRun = run(previousPlaced, p);
    pair_nearest_places(views, currentRun, previousRun, accept);
  }
  // And so is one that changes its geometry, for another level of detail or an animation of its vertices. Any draw with
  // its matrix knows where it was.
  const auto view = [](const FrameTransformEntry& entry) { return entry.transform.viewportIdentity; };
  list_placed_draws(s_currentDraws, s_currentFrameTransforms, currentMatched, false, Sources::Names, view,
                    currentPlaced);
  if (!currentPlaced.empty()) {
    static std::vector<uint8_t> none;
    none.assign(s_previousDraws.size(), 0);
    list_placed_draws(s_previousDraws, s_previousFrameTransforms, none, false, Sources::Names, view, previousPlaced);
  }
  for (const auto& draw : currentPlaced) {
    const auto place = [](const PlacedDraw& placed) { return std::pair{placed.group, placed.source}; };
    for (const auto& known : std::ranges::equal_range(previousPlaced, place(draw), {}, place)) {
      const auto& old = s_previousFrameTransforms[known.draw];
      if (old.transform.indexedMatrices || !continues(old, s_currentFrameTransforms[draw.draw])) {
        continue;
      }
      partners[draw.draw] = known.draw;
      currentMatched[draw.draw] = 1;
      ++placedDraws;
      break;
    }
  }
  s_diagPlaced.store(placedDraws, std::memory_order_relaxed);

  // The rest by their material alone.
  static DrawGroups currentStable;
  static DrawGroups previousStable;
  currentStable.build(s_currentDraws, &DrawSummary::stable, [](uint32_t draw) {
    return !s_currentDraws[draw].flat && !s_currentDraws[draw].owned && currentMatched[draw] == 0;
  });
  if (currentStable.size() != 0 || !newLooks.empty()) {
    previousStable.build(s_previousDraws, &DrawSummary::stable, [](uint32_t draw) {
      return !s_previousDraws[draw].flat && !s_previousDraws[draw].owned && !s_previousDraws[draw].kept;
    });
  }
  for (uint32_t number = 0; number < currentStable.size(); ++number) {
    const uint32_t known = previousStable.find(currentStable.key(number));
    if (known != DrawGroups::None) {
      match_look_alikes(views, currentStable[number], previousStable[known], true, currentMatched, previousMatched,
                        partners);
    }
  }

  s_perspectiveCandidates = static_cast<uint32_t>(
      std::ranges::count_if(s_currentDraws, [](const DrawSummary& draw) { return !draw.flat && !draw.owned; }));
  s_perspectiveMatchable =
      s_perspectiveCandidates - static_cast<uint32_t>(std::ranges::count_if(newLooks, [](uint32_t draw) {
        return previousStable.find(s_currentDraws[draw].stable) == DrawGroups::None;
      }));
}

void find_cameras(const std::vector<size_t>& partners) {
  // A camera that is followed changes its speed gradually. A cannon starts within a frame, with 500 units per retrace.
  constexpr double LargestGrowth = 3.0;
  const double largestStart = 450.0 * s_stepRetraces;
  s_previousCameras.swap(s_cameras);
  if (s_previousFrameTransforms.empty()) s_previousCameras.clear();
  s_cameras.clear();
  for (size_t i = 0; i < s_currentFrameTransforms.size(); ++i) {
    if (s_currentDraws[i].flat || partners[i] >= s_previousFrameTransforms.size()) {
      continue;
    }
    const auto& entry = s_currentFrameTransforms[i];
    const auto& current = entry.transform;
    const auto& previous = s_previousFrameTransforms[partners[i]].transform;
    auto camera = std::ranges::find_if(s_cameras, [&current](const ViewCamera& known) {
      return known.viewport == current.viewportIdentity && same_projection(known.projection, current.projection);
    });
    if (camera == s_cameras.end()) {
      const auto number = std::ranges::count(s_cameras, current.viewportIdentity, &ViewCamera::viewport);
      s_cameras.push_back({.viewport = current.viewportIdentity,
                           .projection = current.projection,
                           .number = static_cast<uint32_t>(number),
                           .previousEntry = partners[i]});
      camera = s_cameras.end() - 1;
    }
    if (entry.solid && !current.indexedMatrices && !previous.indexedMatrices) {
      const uint32_t number = s_knownMotionOf.empty() ? UINT32_MAX : s_knownMotionOf[i];
      const bool known = number != UINT32_MAX && s_knownMotions[number].partner == partners[i];
      camera->vote.add(previous.position, current.position, entry.vertices,
                       known ? &s_knownMotions[number].motion : nullptr);
    }
  }
  for (auto& camera : s_cameras) {
    CameraMotionVote::Support support;
    camera.toPrevious = camera.vote.decide(1, &support);
    if (!camera.toPrevious) continue;
    if (support.votes >= 2) camera.toCurrent = camera.toPrevious->inverse();
    const auto& rows = camera.toPrevious->rows;
    camera.step = std::hypot(rows[0][3], rows[1][3], rows[2][3]);
    const auto before = std::ranges::find_if(s_previousCameras, [&camera](const ViewCamera& known) {
      return known.viewport == camera.viewport && known.number == camera.number;
    });
    const bool known = before != s_previousCameras.end() && before->toPrevious;
    // model origins can coincide with the camera, so depth alone cannot bound the step
    const double floor = known ? before->step * LargestGrowth + largestStart : maximum_translation();
    // a pan can cross more of the view than a sudden step into it
    const double travel = std::hypot(rows[0][3] * 0.25, rows[1][3] * 0.25, rows[2][3]);
    camera.cut = (camera.step > floor && travel > support.depth * 0.06 * s_stepRetraces) ||
                 looks_elsewhere(camera.projection, *camera.toPrevious);
    if (camera.cut) {
      s_diagCuts.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

// a matrix can be reused for a different sprite, even at the same address
bool replacement_sprite(size_t draw, std::span<const size_t> partners) noexcept {
  const auto sprite = [](const FrameTransformEntry& entry) {
    return !entry.solid && (entry.vertices == 4 || entry.vertices == 6) && !entry.transform.indexedMatrices &&
           !has_name(entry.source) && !entry.fillsView && entry.transform.position.m2.w() < 0.f;
  };
  auto& now = s_currentFrameTransforms[draw];
  if (!sprite(now)) return false;
  const auto& old = s_previousFrameTransforms[partners[draw]];
  if (!sprite(old)) return false;

  const auto& from = old.transform.position;
  const auto& to = now.transform.position;
  const auto& lens = old.transform.projection;
  // allow an eighth of the view per retrace to start, then follow the measured velocity
  const auto on_track = [&](const std::array<double, 3>& at, bool moving) {
    const double reach = (moving || old.confidence ? 0.125 : 0.25) * s_stepRetraces;
    const double step = moving ? s_stepRetraces : 0.;
    const double x = from.m0.w() + step * old.velocity[0];
    const double y = from.m1.w() + step * old.velocity[1];
    const double z = from.m2.w() + step * old.velocity[2];
    if (!(z < 0. && at[2] < 0.)) return false;
    const double dx = lens.m0.x() * (at[0] * z - x * at[2]);
    const double dy = lens.m1.y() * (at[1] * z - y * at[2]);
    const double limit = reach * z * at[2];
    return dx * dx + dy * dy <= limit * limit;
  };
  const std::array<double, 3> seen{to.m0.w(), to.m1.w(), to.m2.w()};
  if (on_track(seen, false) || (!old.relative && on_track(seen, true))) return false;
  const auto* camera = camera_of(now.transform);
  if (camera && camera->cut) return false;
  if (camera && camera->toPrevious && same_projection(camera->projection, now.transform.projection) &&
      same_projection(s_previousFrameTransforms[camera->previousEntry].transform.projection, lens)) {
    const auto world = camera->toPrevious->origin_after(to);
    if (on_track(world, false) || (old.relative && on_track(world, true))) return false;
  }
  // a glow drawn with a model can start as fast as the model does
  const auto moves_with = [&](size_t other) {
    const auto& part = s_currentDraws[other];
    if (partners[other] == SIZE_MAX || part.flat || part.indexed || (!part.solid && !has_name(part.source))) {
      return false;
    }
    const auto together = [](const FrameTransformSnapshot& a, const FrameTransformSnapshot& b) {
      return a.viewportIdentity == b.viewportIdentity && same_projection(a.projection, b.projection) &&
             a.position.m0.w() == b.position.m0.w() && a.position.m1.w() == b.position.m1.w() &&
             a.position.m2.w() == b.position.m2.w();
    };
    return together(now.transform, s_currentFrameTransforms[other].transform) &&
           together(old.transform, s_previousFrameTransforms[partners[other]].transform);
  };
  if ((draw && moves_with(draw - 1)) || (draw + 1 < partners.size() && moves_with(draw + 1))) return false;

  // a second step can confirm a fast projectile. never use this guess to assign a partner.
  continue_track(now, old, camera);
  now.confidence = 0;
  now.followsCamera = true;
  return true;
}

// a looping animation can jump back to an equivalent pose in a single step
bool animation_reset(FrameTransformEntry& now, const FrameTransformEntry& old, const Affine& toPrevious) noexcept {
  const auto raw = Affine::from(now.transform.position);
  const auto pose = toPrevious.after(raw);
  const auto before = Affine::from(old.transform.position);
  double travel = 0., turn = 0., size = 0.;
  for (size_t i = 0; i < 3; ++i) {
    const auto delta = pose.rows[i][3] - before.rows[i][3];
    travel += delta * delta;
    for (size_t j = 0; j < 3; ++j) {
      const auto axis = before.rows[i][j];
      const auto change = pose.rows[i][j] - axis;
      turn += change * change;
      size += axis * axis;
    }
  }
  const auto depth = std::max(1., std::abs(before.rows[2][3]));
  now.travelSquared = static_cast<float>(travel / (depth * depth));
  now.turnSquared = size > 0. ? static_cast<float>(turn / size) : 0.f;
  // require slow prior motion and a large jump after removing the camera
  const auto jumped = [](float previous, float current, float minimum) {
    return previous > 1e-10f && current > minimum && current > 64.f * 64.f * previous;
  };
  const bool traveled = jumped(old.travelSquared, now.travelSquared, 1.f / 9.f);
  const bool turned = jumped(old.turnSquared, now.turnSquared, 1.f / 6.f);
  if (!traveled && !turned) return false;
  double rawTravel = 0., rawTurn = 0.;
  for (size_t i = 0; i < 3; ++i) {
    const auto fixed = raw.rows[i][3] - before.rows[i][3];
    rawTravel += fixed * fixed;
    for (size_t j = 0; j < 3; ++j) {
      const auto rawChange = raw.rows[i][j] - before.rows[i][j];
      rawTurn += rawChange * rawChange;
    }
  }
  return (traveled && rawTravel > depth * depth / 9.) || (turned && rawTurn > size / 6.);
}

constexpr uint32_t NoQuad = UINT32_MAX;
// For each quad of the frame the same object's in the previous one, or NoQuad.
std::vector<uint32_t> s_previousQuads;

std::array<float, 3> middle_of(const Corners& corners) noexcept {
  std::array<float, 3> middle{};
  for (const auto& corner : corners) {
    for (size_t axis = 0; axis < 3; ++axis) {
      middle[axis] += corner[axis] * 0.25f;
    }
  }
  return middle;
}


Corners move_quad(Corners corners, const Affine& motion, bool billboard) noexcept {
  if (!billboard || std::ranges::any_of(corners, [&](const auto& c) { return c[2] != corners[0][2]; })) {
    for (auto& corner : corners) corner = move_point(corner, motion);
    return corners;
  }
  // a flat sprite keeps facing the camera
  const auto at = middle_of(corners);
  for (size_t axis = 0; axis < 3; ++axis) {
    const auto& row = motion.rows[axis];
    const auto delta = static_cast<float>(row[0] * at[0] + row[1] * at[1] + row[2] * at[2] + row[3] - at[axis]);
    for (auto& corner : corners) corner[axis] += delta;
  }
  return corners;
}

struct QuadKey {
  HashType key = 0;
  uint32_t quad = 0;
  uint32_t nearest = NoQuad;
  float error = std::numeric_limits<float>::max();
  bool used = false;
  bool sameTexture = false;
  float location = 0.f;

  void consider(uint32_t index, float score, bool same) noexcept {
    if (nearest == NoQuad || (same != sameTexture ? same : score < error)) {
      sameTexture = same;
      nearest = index;
      error = score;
    }
  }
};

void pair_billboards(std::span<QuadKey> current, std::span<QuadKey> previous) {
  // search a bounded neighborhood around both the view and world positions
  constexpr size_t Radius = 48;
  size_t axis = 0;
  const auto location = [&](const Corners& corners) {
    const float value = middle_of(corners)[axis];
    return std::isfinite(value) ? value : 0.f;
  };
  if (previous.size() > 2 * Radius) {
    auto low = middle_of(s_previousBlocks.quads[previous.front().quad].corners);
    auto high = low;
    for (const auto& old : previous) {
      const auto center = middle_of(s_previousBlocks.quads[old.quad].corners);
      for (size_t i = 0; i < 3; ++i) {
        low[i] = std::min(low[i], center[i]);
        high[i] = std::max(high[i], center[i]);
      }
    }
    for (size_t i = 1; i < 3; ++i) {
      if (high[i] - low[i] > high[axis] - low[axis]) axis = i;
    }
    for (auto& old : previous) old.location = location(s_previousBlocks.quads[old.quad].corners);
    std::ranges::sort(previous, {}, [](const QuadKey& old) { return std::pair{old.location, old.quad}; });
  }
  for (uint32_t j = 0; j < current.size(); ++j) {
    auto& now = current[j];
    const auto& quad = s_blocks.quads[now.quad];
    const auto& view = s_currentFrameTransforms[quad.draw].transform;
    const auto* camera = camera_of(view);
    const bool follows =
        camera && camera->toPrevious && !camera->cut && same_projection(camera->projection, view.projection);
    const auto predicted = follows ? move_quad(quad.corners, *camera->toPrevious, true) : quad.corners;
    const float limit = distance_squared(predicted[0], predicted[2]) * 0.25f;
    const auto consider = [&](uint32_t i) {
      auto& old = previous[i];
      const auto& source = s_previousBlocks.quads[old.quad];
      const auto& before = source.corners;
      const bool same = s_previousFrameTransforms[source.draw].identity.texture ==
                        s_currentFrameTransforms[quad.draw].identity.texture;
      if (!same && !follows) return;
      // a sprite may be attached to the view or placed in the world
      float fixed = 0.f, world = 0.f;
      for (size_t k = 0; k < predicted.size(); ++k) {
        fixed += distance_squared(quad.corners[k], before[k]);
        world += distance_squared(predicted[k], before[k]);
      }
      const float error = std::min(fixed, world);
      // the rms corner displacement must be under a quarter of each diagonal
      if (!(error < limit && error < distance_squared(before[0], before[2]) * 0.25f)) return;
      now.consider(i, error, same);
      old.consider(j, error, same);
    };
    const auto window = [&](const Corners& corners) -> size_t {
      if (previous.size() <= 2 * Radius) return 0;
      const size_t at = std::ranges::lower_bound(previous, location(corners), {}, &QuadKey::location) - previous.begin();
      return std::min(at > Radius ? at - Radius : 0, previous.size() - 2 * Radius);
    };
    auto first = window(quad.corners), second = window(predicted);
    if (first > second) std::swap(first, second);
    const auto end = std::min(previous.size(), first + 2 * Radius);
    for (size_t i = first; i < end; ++i) consider(static_cast<uint32_t>(i));
    if (second == first) continue;
    for (size_t i = std::max(end, second); i < second + 2 * Radius; ++i) consider(static_cast<uint32_t>(i));
  }
  // require agreement in both directions when particles appear or disappear
  for (const auto& now : current) {
    if (now.nearest == NoQuad) continue;
    const auto& wanted = previous[now.nearest];
    const auto& best = current[wanted.nearest];
    if (wanted.sameTexture != now.sameTexture || s_blocks.quads[best.quad].corners != s_blocks.quads[now.quad].corners)
      continue;
    // identical layers can shift together when a particle appears ahead of them
    for (auto& old : previous.subspan(now.nearest, std::min(2 * Radius, previous.size() - now.nearest))) {
      if (old.used || old.nearest != wanted.nearest || old.sameTexture != wanted.sameTexture ||
          s_previousBlocks.quads[old.quad].corners != s_previousBlocks.quads[wanted.quad].corners) continue;
      old.used = true;
      s_previousQuads[now.quad] = old.quad;
      break;
    }
  }
}

void pair_quads(std::vector<size_t>& partners) {
  static std::vector<QuadKey> current;
  static std::vector<QuadKey> previous;
  s_previousQuads.assign(s_blocks.quads.size(), NoQuad);
  if (s_blocks.quads.empty() || s_previousBlocks.quads.empty() ||
      s_previousBlocks.draws.size() != s_previousFrameTransforms.size()) {
    return;
  }
  const auto list = [](const std::vector<RecordedQuad>& quads, const std::vector<FrameTransformEntry>& entries,
                       std::vector<QuadKey>& keys, bool isCurrent) {
    keys.clear();
    const RecordedQuad* last = nullptr;
    HashType lastKey = 0;
    for (uint32_t i = 0; i < quads.size(); ++i) {
      const auto& quad = quads[i];
      const auto& entry = entries[quad.draw];
      if (entry.kept) continue;
      auto key = quad.key;
      if (quad.billboard && last != nullptr && last->draw == quad.draw && last->key == quad.key) {
        key = lastKey;
      } else if (quad.billboard) {
        const auto* lens = &entry.transform.projection;
        const auto* camera = isCurrent ? camera_of(entry.transform) : nullptr;
        if (camera && same_projection(camera->projection, *lens)) {
          lens = &s_previousFrameTransforms[camera->previousEntry].transform.projection;
        }
        key = xxh3_hash_s(lens, sizeof(*lens), key);
        last = &quad;
        lastKey = key;
      }
      keys.push_back({.key = key, .quad = i});
    }
    std::ranges::sort(keys, {}, [](const QuadKey& quad) { return std::pair{quad.key, quad.quad}; });
  };
  list(s_blocks.quads, s_currentFrameTransforms, current, true);
  list(s_previousBlocks.quads, s_previousFrameTransforms, previous, false);
  for (size_t c = 0, p = 0; c < current.size() && p < previous.size();) {
    if (current[c].key < previous[p].key) {
      ++c;
    } else if (current[c].key > previous[p].key) {
      ++p;
    } else if (!s_blocks.quads[current[c].quad].billboard) {
      s_previousQuads[current[c++].quad] = previous[p++].quad;
    } else {
      const auto key = current[c].key;
      const auto first = c, start = p;
      while (c < current.size() && current[c].key == key) ++c;
      while (p < previous.size() && previous[p].key == key) ++p;
      pair_billboards(std::span{current}.subspan(first, c - first), std::span{previous}.subspan(start, p - start));
    }
  }
  for (uint32_t i = 0; i < s_blocks.quads.size(); ++i) {
    auto& partner = partners[s_blocks.quads[i].draw];
    if (s_previousQuads[i] != NoQuad && partner == SIZE_MAX) {
      partner = s_previousBlocks.quads[s_previousQuads[i]].draw;
    }
  }
}

// A quad on its way: its middle goes straight on, and the corners turn and grow around it.
Corners blend_corners(const Corners& from, const Corners& to, float weight) noexcept {
  const auto start = middle_of(from);
  const auto end = middle_of(to);
  std::array<std::array<float, 3>, 4> before{};
  std::array<std::array<float, 3>, 4> after{};
  bool turnedAround = false;
  for (size_t corner = 0; corner < before.size(); ++corner) {
    for (size_t axis = 0; axis < 3; ++axis) {
      before[corner][axis] = from[corner][axis] - start[axis];
      after[corner][axis] = to[corner][axis] - end[axis];
    }
    turnedAround = turnedAround || dot3(before[corner], after[corner]) < 0.0f;
  }
  Corners blended{};
  for (size_t corner = 0; corner < before.size(); ++corner) {
    std::array<float, 3> way = after[corner];
    for (size_t axis = 0; axis < 3 && !turnedAround; ++axis) {
      way[axis] = before[corner][axis] + (after[corner][axis] - before[corner][axis]) * weight;
    }
    const float wayLength = std::sqrt(dot3(way, way));
    const float startLength = std::sqrt(dot3(before[corner], before[corner]));
    const float endLength = std::sqrt(dot3(after[corner], after[corner]));
    const float length = std::max(startLength + (endLength - startLength) * weight, 0.0f);
    const float scale = wayLength > kMinimumScale ? length / wayLength : 0.0f;
    for (size_t axis = 0; axis < 3; ++axis) {
      blended[corner][axis] = start[axis] + (end[axis] - start[axis]) * weight + way[axis] * scale;
    }
  }
  return blended;
}

// Whether a draw's transforms differ between the two frames.
bool moves(const FrameTransformSnapshot& current, const PreparedTransformInterpolation& prepared,
           const std::vector<PreparedAffinePair>& pairs) noexcept {
  if (prepared.previousProjectionEntry < s_previousFrameTransforms.size() &&
      !same_projection(s_previousFrameTransforms[prepared.previousProjectionEntry].transform.projection,
                       current.projection)) {
    return true;
  }
  const auto differs = [&](size_t pair) {
    return pair != kNoPreparedPair &&
           ((pairs[pair].valid && !pairs[pair].identical) || (pairs[pair + 1].valid && !pairs[pair + 1].identical));
  };
  return current.indexedMatrices ? std::ranges::any_of(prepared.indexedPairOffsets, differs)
                                 : differs(prepared.nonIndexedPairOffset);
}

template <typename F>
void with_position_type(uint8_t type, F apply) {
  switch (type) {
  case GX_U8: apply(uint8_t{}); break;
  case GX_S8: apply(int8_t{}); break;
  case GX_U16: apply(uint16_t{}); break;
  case GX_S16: apply(int16_t{}); break;
  case GX_F32: apply(float{}); break;
  }
}

template <typename T>
bool direct_motion(const RecordedBlock& block, const RecordedBlock& before, const Affine* camera) {
  const auto* now = s_blocks.vertices.data() + block.vertices + block.position.offset;
  const auto* old = s_previousBlocks.vertices.data() + before.vertices + before.position.offset;
  const float unit = std::is_floating_point_v<T> ? 1.f : std::ldexp(1.f, -block.position.frac);
  using Point = std::array<float, 3>;
  const auto point = [unit](const uint8_t* src) -> Point {
    return {read_bits<T>(src) * unit, read_bits<T>(src + sizeof(T)) * unit, read_bits<T>(src + 2 * sizeof(T)) * unit};
  };
  const auto edge = [](const Point& a, const Point& b) -> Point {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  };
  bool moved = false;
  size_t offset = 0;
  for (const auto& command : std::span{s_blocks.commands}.subspan(block.firstCommand, block.commands)) {
    const auto group = command.primitive == GX_TRIANGLES ? 3u : command.primitive == GX_QUADS ? 4u :
                       command.primitive == GX_LINES ? 2u : command.count;
    for (size_t first = 0; first < command.count; first += group) {
      // a short jump for a whole mesh can still swap two small faces
      const auto count = std::min<size_t>(group, command.count - first);
      const auto start = point(now + offset), previous = point(old + offset);
      Point last = start, prior = previous;
      Point anchor = start, oldAnchor = previous;
      float size = 0.f, oldSize = 0.f, travel = 0.f, world = 0.f;
      for (size_t i = 0; i < count; ++i, offset += block.vertexStride) {
        const auto at = point(now + offset), from = point(old + offset);
        const float delta = distance_squared(at, from);
        if (!std::isfinite(delta)) return false;
        const auto side = edge(at, last), oldSide = edge(from, prior);
        if (dot3(side, oldSide) < 0.f) return false;
        if (i >= 2 && command.primitive != GX_LINESTRIP) {
          const auto normal = cross3(edge(last, anchor), side);
          const auto oldNormal = cross3(edge(prior, oldAnchor), oldSide);
          if (dot3(normal, oldNormal) < 0.f) return false;
        }
        if (command.primitive == GX_TRIANGLESTRIP) {
          anchor = last;
          oldAnchor = prior;
        }
        last = at;
        prior = from;
        size = std::max(size, distance_squared(at, start));
        oldSize = std::max(oldSize, distance_squared(from, previous));
        travel = std::max(travel, delta);
        if (camera) world = std::max(world, distance_squared(move_point(at, *camera), from));
      }
      float limit = 0.25f * std::min(size, oldSize);
      if (command.primitive == GX_POINTS) {
        const float reach = -0.01f * std::max(start[2], previous[2]);
        if (reach <= 0.f) return false;
        limit = reach * reach;
      }
      if (travel > limit && (!camera || world > limit)) return false;
      moved |= travel > 0.f;
    }
  }
  return moved;
}

template <typename T>
void blend_direct(const RecordedBlock& block, const RecordedBlock& before, float weight, size_t destination,
                  gfx::StagedBytes& vertices) {
  const auto* now = s_blocks.vertices.data() + block.vertices;
  const auto* old = s_previousBlocks.vertices.data() + before.vertices;
  std::array<uint8_t, 4096> bytes;
  const size_t chunk = bytes.size() / block.vertexStride * block.vertexStride;
  for (size_t start = 0; start < block.directBytes; start += chunk) {
    const auto length = std::min(chunk, block.directBytes - start);
    std::memcpy(bytes.data(), now + start, length);
    for (size_t i = block.position.offset; i < length; i += block.vertexStride) {
      for (size_t axis = 0; axis < 3; ++axis) {
        const auto offset = i + axis * sizeof(T);
        const float a = read_bits<T>(old + start + offset), b = read_bits<T>(now + start + offset);
        const float value = std::lerp(a, b, weight);
        T encoded;
        if constexpr (std::is_integral_v<T>) {
          // lrint is an instruction everywhere, and nearbyint a slow call without sse4
          encoded = static_cast<T>(std::lrint(std::clamp(value, float(std::numeric_limits<T>::lowest()),
                                                         float(std::numeric_limits<T>::max()))));
        } else {
          encoded = value;
        }
        if constexpr (sizeof(T) > 1) encoded = bswap(encoded);
        std::memcpy(bytes.data() + offset, &encoded, sizeof(encoded));
      }
    }
    vertices.write(destination + start, bytes.data(), length);
  }
}

bool same_direct_layout(const RecordedBlock& block, const RecordedBlock& before) {
  return block.directBytes == before.directBytes && block.vertexStride == before.vertexStride &&
         block.position.offset == before.position.offset && block.position.compType == before.position.compType &&
         block.position.frac == before.position.frac &&
         std::ranges::equal(std::span{s_blocks.commands}.subspan(block.firstCommand, block.commands),
                            std::span{s_previousBlocks.commands}.subspan(before.firstCommand, before.commands));
}

// A draw that looks different between the two frames.
struct BlendedDraw {
  uint32_t draw = 0;
  DrawChanges changes;
  // Leads back from what the camera sees to the numbers in them.
  Mat3x4<float> toVertices{};
};
// The texture matrix of a reflection on a part that spins: it turns as the part itself does.
struct SpinningReflection {
  uint16_t offset = 0;
  PreparedAffinePair pair;
};
// What changes in the block of a draw besides its transforms, found once for all pictures. Several threads may do so
// at once, each with its own and for its own draw.
struct ChangedFields {
  FieldBlender blender;
  FieldBlender::Changes fields;
  std::vector<SpinningReflection> reflections;

  void clear() noexcept {
    blender.clear();
    fields = {};
    reflections.clear();
  }
  // Returns whether there is anything.
  bool compare(size_t draw, size_t partner, bool spins) {
    clear();
    const auto& block = s_blocks.draws[draw];
    const auto& before = s_previousBlocks.draws[partner];
    const auto& description = s_blocks.fields[block.fields];
    const uint8_t* const previousBytes = s_previousBlocks.bytes.data() + before.offset;
    const uint8_t* const currentBytes = s_blocks.bytes.data() + block.offset;
    const bool sameTextures = s_previousFrameTransforms[partner].identity.texture ==
                              s_currentFrameTransforms[draw].identity.texture;
    fields = blender.compare(description, previousBytes, currentBytes, s_previousBlocks.steps_of(before),
                             s_blocks.steps_of(block), !spins, sameTextures);
    const bool rigid = !s_currentFrameTransforms[draw].transform.indexedMatrices;
    for (size_t i = 0; spins && rigid && i < description.textureMatricesUsed; ++i) {
      const auto& matrix = description.textureMatrices[i];
      if (matrix.coordinates) {
        continue;
      }
      Mat3x4<float> from{};
      Mat3x4<float> to{};
      std::memcpy(static_cast<void*>(&from), previousBytes + matrix.offset, sizeof(from));
      std::memcpy(static_cast<void*>(&to), currentBytes + matrix.offset, sizeof(to));
      const auto pair = prepare_affine_pair(from, to);
      if (pair.valid && !pair.identical) {
        reflections.push_back({.offset = matrix.offset, .pair = pair});
      }
    }
    return fields.count != 0 || !reflections.empty();
  }
};

// Whether the bases of a draw's valid transforms turned past 90 degrees.
bool turned(const FrameTransformSnapshot& current, const PreparedTransformInterpolation& prepared,
            const std::vector<PreparedAffinePair>& pairs) noexcept {
  return current.indexedMatrices
             ? std::ranges::any_of(prepared.indexedPairOffsets,
                                   [&](size_t pair) { return pair != kNoPreparedPair && pairs[pair].turned; })
             : pairs[prepared.nonIndexedPairOffset].turned;
}

ChangedFields& field_scratch() {
  static thread_local ChangedFields fields;
  return fields;
}

// Whether the numbers in the blocks of a draw and its partner mean the same.
bool same_block_layout(size_t draw, size_t partner) {
  return s_previousBlocks.draws.size() == s_previousFrameTransforms.size() &&
         partner < s_previousFrameTransforms.size() &&
         s_previousFrameTransforms[partner].identity.pipeline == s_currentFrameTransforms[draw].identity.pipeline &&
         s_previousBlocks.draws[partner].size == s_blocks.draws[draw].size;
}

DrawChanges draw_changes(size_t draw, size_t partner, const PreparedTransformInterpolation& prepared,
                         const std::vector<PreparedAffinePair>& preparedPairs) {
  const auto& entry = s_currentFrameTransforms[draw];
  const auto& current = entry.transform;
  const auto& block = s_blocks.draws[draw];
  DrawChanges moving;
  const bool valid = current.indexedMatrices ? prepared.indexedValid
                     : entry.owned           ? prepared.previousProjectionEntry != kNoPreparedPair
                                             : (prepared.nonIndexedPairOffset != kNoPreparedPair &&
                                                preparedPairs[prepared.nonIndexedPairOffset].valid);
  if (valid && same_block_layout(draw, partner)) {
    const auto& before = s_previousBlocks.draws[partner];
    if (block.commands && !entry.kept && !entry.flat && !current.indexedMatrices &&
        size_t{entry.vertices} * block.vertexStride == block.directBytes &&
        s_previousFrameTransforms[partner].vertices == entry.vertices && same_direct_layout(block, before) &&
        std::memcmp(s_blocks.vertices.data() + block.vertices, s_previousBlocks.vertices.data() + before.vertices,
                    block.directBytes) != 0) {
      const auto* camera = in_view_space(current.position) ? camera_of(current) : nullptr;
      const auto* view = camera && camera->toPrevious && same_projection(camera->projection, current.projection)
                             ? &*camera->toPrevious : nullptr;
      with_position_type(block.position.compType, [&](auto type) {
        moving.vertices = direct_motion<decltype(type)>(block, before, view);
      });
    }
    moving.spins = !entry.owned && turned(current, prepared, preparedPairs);
    moving.comparable = true;
  }
  // without a past its plane can't move along
  if (entry.frozenDepth && !moving.comparable) {
    return moving;
  }
  // a moving transform already needs a block. the writer will compare the rest.
  moving.block = (!(current.indexedMatrices && !prepared.indexedValid) && moves(current, prepared, preparedPairs)) ||
                 (moving.comparable && field_scratch().compare(draw, partner, moving.spins));
  return moving;
}

// `origins` has where each quad was in the previous frame, or where it is if it does not move. Returns whether anything
// differs from the previous frame.
bool write_blended_blocks(std::span<const float> weights, size_t extraPictures, bool changesFrame,
                          const std::vector<size_t>& partners,
                          const std::vector<PreparedTransformInterpolation>& preparedTransforms,
                          const std::vector<PreparedAffinePair>& preparedPairs, const std::vector<Corners>& origins,
                          gfx::StagedBytes& uniforms, size_t alignment, std::vector<uint32_t>& copies,
                          gfx::StagedBytes& vertices, std::vector<uint32_t>& vertexCopies) {
  static std::vector<BlendedDraw> movingDraws;
  movingDraws.clear();
  uint32_t changedDraws = 0;
  const size_t draws = s_blocks.draws.size();
  copies.assign(draws * extraPictures, NoBlendedCopy);
  vertexCopies.assign(s_blocks.vertices.empty() ? 0 : draws * extraPictures, NoBlendedCopy);
  for (size_t draw = 0; draw < draws; ++draw) {
    const auto& entry = s_currentFrameTransforms[draw];
    const auto& current = entry.transform;
    const auto& prepared = preparedTransforms[draw];
    const auto& block = s_blocks.draws[draw];
    BlendedDraw moving{.draw = static_cast<uint32_t>(draw)};
    const size_t partner = partners[draw];
    auto& change = moving.changes;
    change = prepared.changes ? *prepared.changes : draw_changes(draw, partner, prepared, preparedPairs);
    if (entry.owned) {
      const std::span recordedQuads{s_blocks.quads.data() + block.firstQuad, block.quads};
      const bool moved = (!entry.frozenDepth || change.comparable) &&
                         !std::ranges::equal(recordedQuads, std::span{origins}.subspan(block.firstQuad, block.quads),
                                             {}, &RecordedQuad::corners);
      const auto back = moved ? Affine::from(current.position).inverse() : std::nullopt;
      change.vertices = back.has_value();
      if (back) moving.toVertices = back->to_float();
    }
    if (change.vertices && extraPictures) {
      const size_t each = block.commands ? AURORA_ALIGN(size_t{block.directBytes}, size_t{4})
                                         : size_t{block.quads} * 4 * block.vertexStride;
      if (const auto begin = vertices.reserve(each * extraPictures, 4, 0)) {
        for (size_t picture = 0; picture < extraPictures; ++picture) {
          vertexCopies[picture * draws + draw] = static_cast<uint32_t>(*begin + picture * each);
        }
      } else {
        change.vertices = false;
      }
    }
    if (!change.block) {
      if (change.vertices) {
        movingDraws.push_back(moving);
      }
      continue;
    }
    if (extraPictures != 0) {
      const size_t each = AURORA_ALIGN(size_t{block.size}, alignment);
      // The largest block is bound for all of them, so the last one needs that much room behind it. Without room the
      // draw does not move in between.
      const auto begin = uniforms.reserve(each * extraPictures, alignment, MaxUniformSize);
      if (!begin) {
        change.block = false;
        // the next frame still wants to know how its textures moved
        changedDraws += change.comparable && field_scratch().compare(draw, partner, change.spins) ? 1u : 0u;
        if (change.vertices) {
          movingDraws.push_back(moving);
        }
        continue;
      }
      for (size_t picture = 0; picture < extraPictures; ++picture) {
        copies[picture * draws + draw] = static_cast<uint32_t>(*begin + picture * each);
      }
    }
    movingDraws.push_back(moving);
  }

  const auto blend = [&](size_t index, ChangedFields& changes) {
    const auto& moving = movingDraws[index];
    const uint32_t draw = moving.draw;
    const auto& block = s_blocks.draws[draw];
    const auto& current = s_currentFrameTransforms[draw].transform;
    const auto& prepared = preparedTransforms[draw];
    const auto* const projectionBefore =
        prepared.previousProjectionEntry < s_previousFrameTransforms.size()
            ? &s_previousFrameTransforms[prepared.previousProjectionEntry].transform.projection
            : nullptr;
    const auto write_vertices = [&](float weight, size_t offset) {
      if (block.commands) {
        const auto& before = s_previousBlocks.draws[partners[draw]];
        with_position_type(block.position.compType, [&](auto type) {
          blend_direct<decltype(type)>(block, before, weight, offset, vertices);
        });
        return;
      }
      const size_t quadSize = size_t{4} * block.vertexStride;
      std::array<uint8_t, 4 * std::numeric_limits<uint8_t>::max()> quad;
      for (uint32_t i = 0; i < block.quads; ++i) {
        std::memcpy(quad.data(), s_blocks.vertices.data() + block.vertices + i * quadSize, quadSize);
        const auto corners =
            blend_corners(origins[block.firstQuad + i], s_blocks.quads[block.firstQuad + i].corners, weight);
        for (size_t corner = 0; corner < corners.size(); ++corner) {
          const auto& [x, y, z] = corners[corner];
          size_t axis = 0;
          for (const auto* row : {&moving.toVertices.m0, &moving.toVertices.m1, &moving.toVertices.m2}) {
            const float value = row->x() * x + row->y() * y + row->z() * z + row->w();
            const uint32_t bits = bswap(std::bit_cast<uint32_t>(value));
            std::memcpy(quad.data() + corner * block.vertexStride + axis++ * sizeof(bits), &bits, sizeof(bits));
          }
        }
        vertices.write(offset + i * quadSize, quad.data(), quadSize);
      }
    };
    if (moving.changes.vertices) {
      for (size_t picture = 0; picture < extraPictures; ++picture) {
        write_vertices(weights[picture], vertexCopies[picture * draws + draw]);
      }
      if (changesFrame) {
        write_vertices(weights.back(), block.stagedVertices);
      }
    }
    if (!moving.changes.block) {
      return false;
    }
    bool changed = false;
    if (moving.changes.comparable) {
      changed = changes.compare(draw, partners[draw], moving.changes.spins);
    } else {
      changes.clear();
    }
    const uint8_t* const recorded = s_blocks.bytes.data() + block.offset;
    // Complete in ordinary memory first: the staging is written once and in order.
    alignas(16) std::array<uint8_t, MaxUniformSize> scratch;
    std::memcpy(scratch.data(), recorded, block.size);
    // Stages the draw's block as it is at `weight`.
    const auto write_block = [&](float weight, size_t offset) {
      const auto put = [&](size_t field, const auto& value) {
        std::memcpy(scratch.data() + field, &value, sizeof(value));
      };
      if (projectionBefore != nullptr) {
        put(block.projectionOffset, interpolate_projection(*projectionBefore, current.projection, weight));
      }
      const auto write_slot = [&](size_t slot, size_t pair) {
        if (pair == kNoPreparedPair) {
          return;
        }
        Mat3x4<float> position{};
        Mat3x4<float> normal{};
        evaluate_affine_pair(preparedPairs[pair], weight, position);
        evaluate_affine_pair(preparedPairs[pair + 1], weight, normal);
        put(block.positionOffset + slot * sizeof(position), position);
        put(block.normalOffset + slot * sizeof(normal), normal);
      };
      if (!current.indexedMatrices) {
        write_slot(block.currentMatrix, prepared.nonIndexedPairOffset);
      }
      for (size_t slot = 0; current.indexedMatrices && slot < MaxPnMtx; ++slot) {
        if ((current.usedMatrixMask & (1u << slot)) != 0) {
          write_slot(slot, prepared.indexedPairOffsets[slot]);
        }
      }
      for (const auto& reflection : changes.reflections) {
        Mat3x4<float> matrix{};
        evaluate_affine_pair(reflection.pair, weight, matrix);
        put(reflection.offset, matrix);
      }
      changes.blender.write(changes.fields, recorded, weight, scratch.data());
      uniforms.write(offset, scratch.data(), block.size);
    };
    for (size_t picture = 0; picture < extraPictures; ++picture) {
      write_block(weights[picture], copies[picture * draws + draw]);
    }
    if (changesFrame) {
      write_block(weights.back(), block.stagedOffset);
    }
    return changed;
  };
  std::atomic_uint32_t changedBlocks{0};
  const auto write = [&](size_t begin, size_t end) {
    auto& changes = field_scratch();
    uint32_t count = 0;
    for (size_t i = begin; i < end; ++i) count += blend(i, changes);
    if (count) changedBlocks.fetch_add(count, std::memory_order_relaxed);
  };
  // waking the workers has to pay off, and it does so later if each draw only has one block to write
  const bool light = extraPictures + changesFrame == 1 && s_blocks.vertices.empty();
  if (movingDraws.size() < (light ? 128u : 64u)) {
    if (!movingDraws.empty()) write(0, movingDraws.size());
  } else {
    auto& pool = InterpolationWorkerPool::instance();
    pool.start(movingDraws.size(), write);
    pool.finish();
  }
  changedDraws += changedBlocks.load(std::memory_order_relaxed);
  s_diagChanged.store(changedDraws, std::memory_order_relaxed);
  return !movingDraws.empty();
}

// Adds the panes in s_handedPanes to what write_blended_blocks made. Returns whether there are any.
bool write_handed_panes(std::span<const float> weights, size_t extraPictures, bool changesFrame,
                        gfx::StagedBytes& uniforms, size_t alignment, std::vector<uint32_t>& copies,
                        std::vector<WGPUBindGroup>& textures) {
  if (s_handedPanes.empty() || s_previousBlocks.draws.size() != s_previousFrameTransforms.size()) {
    return false;
  }
  static FieldBlender fields;
  fields.clear();
  const size_t draws = s_blocks.draws.size();
  for (const auto& pane : s_handedPanes) {
    const auto& entry = s_currentFrameTransforms[pane.draw];
    const auto& last = s_previousFrameTransforms[pane.before];
    const auto& block = s_blocks.draws[pane.draw];
    const auto& lastBlock = s_previousBlocks.draws[pane.before];
    if (entry.frozenDepth) {
      continue;
    }
    const auto alike = [&](const FrameTransformEntry& other, const RecordedBlock& otherBlock) {
      return other.identity.pipeline == entry.identity.pipeline && otherBlock.size == block.size;
    };
    // Its picture changes its colors on the way from the upper pane to the lower one.
    const bool given = pane.giver != HandedPane::None &&
                       alike(s_previousFrameTransforms[pane.giver], s_previousBlocks.draws[pane.giver]) &&
                       alike(s_currentFrameTransforms[pane.taker], s_blocks.draws[pane.taker]);
    FieldBlender::Changes changes;
    if (given) {
      const auto& from = s_previousBlocks.draws[pane.giver];
      const auto& to = s_blocks.draws[pane.taker];
      changes = fields.compare(s_blocks.fields[to.fields], s_previousBlocks.bytes.data() + from.offset,
                               s_blocks.bytes.data() + to.offset, s_previousBlocks.steps_of(from),
                               s_blocks.steps_of(to), true, true);
    }
    const bool knowsLast = alike(last, lastBlock) && last.textures != nullptr;
    alignas(16) std::array<uint8_t, MaxUniformSize> scratch;
    // Puts the pane as it is at `moment` into the scratch block. Returns the textures of the previous frame if it still
    // has those.
    const auto write_state = [&](float moment) -> WGPUBindGroup {
      const bool handedOn = moment >= pane.turn.handover();
      const RecordedBlock* base = &block;
      const uint8_t* bytes = s_blocks.bytes.data();
      if (!handedOn && pane.upper && given) {
        // The picture that is on its way, as the lower pane has it.
        base = &s_blocks.draws[pane.taker];
      } else if (!handedOn) {
        base = &lastBlock;
        bytes = s_previousBlocks.bytes.data();
      }
      std::memcpy(scratch.data(), bytes + base->offset, block.size);
      if (given && handedOn != pane.upper) {
        fields.write(changes, bytes + base->offset, moment, scratch.data());
      }
      const auto sides = pane.turn.at(moment);
      const auto& side = pane.upper ? sides.upper : sides.lower;
      const auto& other = pane.upper ? sides.lower : sides.upper;
      const auto between = [moment](float from, float to) { return from + (to - from) * moment; };
      Mat3x4<float> position = entry.transform.position;
      position.m0.w() = between(last.transform.position.m0.w(), position.m0.w());
      position.m1.y() = side.open * pane.height;
      position.m1.w() = side.middle + pane.beside * other.open;
      position.m2.w() = between(last.transform.position.m2.w(), position.m2.w());
      std::memcpy(scratch.data() + base->positionOffset + base->currentMatrix * sizeof(position), &position,
                  sizeof(position));
      return !handedOn && last.identity.texture != entry.identity.texture ? last.textures : nullptr;
    };
    // The frame itself has its own textures and no others.
    if (changesFrame) {
      write_state(std::max(weights.back(), pane.turn.handover()));
      uniforms.write(block.stagedOffset, scratch.data(), block.size);
    }
    const size_t each = AURORA_ALIGN(size_t{block.size}, alignment);
    const auto begin =
        extraPictures != 0 ? uniforms.reserve(each * extraPictures, alignment, MaxUniformSize) : std::nullopt;
    if (!begin) {
      continue;
    }
    for (size_t picture = 0; picture < extraPictures; ++picture) {
      const float moment = knowsLast ? weights[picture] : std::max(weights[picture], pane.turn.handover());
      const WGPUBindGroup lastTextures = write_state(moment);
      const size_t offset = *begin + picture * each;
      uniforms.write(offset, scratch.data(), block.size);
      copies[picture * draws + pane.draw] = static_cast<uint32_t>(offset);
      if (lastTextures != nullptr) {
        textures.resize(draws * extraPictures, nullptr);
        textures[picture * draws + pane.draw] = lastTextures;
      }
    }
  }
  return true;
}

void keep_draws(size_t end) noexcept {
  for (; s_firstSinceCopy < end; ++s_firstSinceCopy) {
    s_currentFrameTransforms[s_firstSinceCopy].kept = true;
    s_currentDraws[s_firstSinceCopy].kept = true;
  }
}

void keep_pending_patch() noexcept {
  if (!s_pendingPatch.dest) return;
  keep_draws(s_pendingPatch.end);
  s_pendingPatch = {};
}
} // namespace

bool finalize_frame_interpolation(std::span<const float> weights, gfx::StagedBytes& uniforms, size_t alignment,
                                  std::vector<uint32_t>& blockCopies, gfx::StagedBytes& vertices,
                                  std::vector<uint32_t>& vertexCopies, std::vector<WGPUBindGroup>& textures,
                                  SkinStorage skin) noexcept {
  keep_pending_patch();
  s_handedPanes.clear();
  blockCopies.clear();
  vertexCopies.clear();
  textures.clear();
  // A picture this close to the end of the frame is the frame.
  constexpr float EndWeight = 0.998f;
  const size_t extraPictures = weights.empty() ? 0 : weights.size() - 1;
  std::vector<float> limited;
  if (s_needsNativePose && !weights.empty()) {
    // guest reads must see the real pose, and no earlier picture may run past it.
    limited.assign(weights.begin(), weights.end());
    for (auto& weight : limited) weight = std::min(weight, 1.f);
    limited.back() = 1.f;
    weights = limited;
  }
  const bool changesFrame = !weights.empty() && std::abs(weights.back() - 1.0f) > 1.0f - EndWeight;
  const bool blending = extraPictures != 0 || changesFrame;
  bool moves = false;
  static std::vector<size_t> currentToPrevious;
  find_partners(currentToPrevious);
  if (blending && s_paneHandover.load(std::memory_order_relaxed)) {
    find_turning_drums(currentToPrevious);
  }

  // Interpolation never pauses on match quality: an unmatched draw just renders its
  // end-frame state, while a ratio gate flapped the whole output cadence instead.
  const bool eligible = frame_interpolation_active();
  if (eligible) find_cameras(currentToPrevious);
  s_perspectiveMatches = 0;
  for (size_t i = 0; i < currentToPrevious.size(); ++i) {
    const auto& draw = s_currentDraws[i];
    auto& partner = currentToPrevious[i];
    if (partner == SIZE_MAX || draw.flat) continue;
    if (eligible && !draw.solid && replacement_sprite(i, currentToPrevious)) {
      partner = SIZE_MAX;
      continue;
    }
    ++s_perspectiveMatches;
  }
  // Overlay observability: the live match ratio, and how often the scene sits in
  // low-match territory where most draws look the same in all pictures.
  {
    constexpr uint32_t kLowMatchPercent = 55;
    s_diagCandidates.store(s_perspectiveCandidates, std::memory_order_relaxed);
    s_diagMatchable.store(s_perspectiveMatchable, std::memory_order_relaxed);
    s_diagMatches.store(s_perspectiveMatches, std::memory_order_relaxed);
    s_diagPictures.store(static_cast<uint32_t>(weights.size()), std::memory_order_relaxed);
    if (eligible) {
      s_diagFramesSealed.fetch_add(1, std::memory_order_relaxed);
      if (s_perspectiveMatchable != 0 &&
          s_perspectiveMatches * 100 < s_perspectiveMatchable * kLowMatchPercent) {
        s_diagFramesLowMatch.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  if (!eligible) {
    s_diagFrozen.store(0, std::memory_order_relaxed);
    s_diagFrozenMoved.store(0, std::memory_order_relaxed);
    s_diagFrozenTurned.store(0, std::memory_order_relaxed);
    s_diagArc.store(0, std::memory_order_relaxed);
  }
  s_diagSpinning.store(0, std::memory_order_relaxed);
  s_diagChanged.store(0, std::memory_order_relaxed);
  s_diagFlat.store(0, std::memory_order_relaxed);
  s_diagCarried.store(0, std::memory_order_relaxed);
  s_diagQuads.store(0, std::memory_order_relaxed);
  s_diagNewQuads.store(0, std::memory_order_relaxed);
  s_poses.reset(s_currentFrameTransforms.size());
  if (eligible) {
    // Prepare each matched pair once: every sample of a draw shares the same
    // previous/current matrices. A flat vector keeps the sample tasks parallel.
    static std::vector<PreparedTransformInterpolation> preparedTransforms;
    static std::vector<PreparedAffinePair> preparedPairs;
    preparedTransforms.assign(s_currentFrameTransforms.size(), PreparedTransformInterpolation{});
    size_t usedPairs = 0;
    const auto allocatePair = [&] {
      const auto offset = usedPairs;
      usedPairs += 2;
      if (usedPairs > preparedPairs.size()) preparedPairs.resize(usedPairs);
      return offset;
    };

    uint32_t frozenPairs = 0;
    uint32_t frozenMoved = 0;
    uint32_t frozenTurned = 0;
    uint32_t arcPairs = 0;
    const auto countPair = [&](const PreparedAffinePair& positionPair) {
      frozenPairs += positionPair.valid ? 0u : 1u;
      frozenMoved += positionPair.reject == PreparedAffinePair::Reject::Moved ? 1u : 0u;
      arcPairs += positionPair.valid && positionPair.arc ? 1u : 0u;
    };
    // Each draw has pairs of its own, as some are changed later on.
    const auto appendCopy = [&](size_t known) {
      const size_t pairOffset = allocatePair();
      preparedPairs[pairOffset] = preparedPairs[known];
      preparedPairs[pairOffset + 1] = preparedPairs[known + 1];
      return pairOffset;
    };
    const auto prepareWorld = [&](size_t draw, const ViewCamera* camera, size_t offset, size_t& last) {
      auto& entry = s_currentFrameTransforms[draw];
      const auto& current = entry.transform;
      const size_t partner = currentToPrevious[draw];
      const auto& old = s_previousFrameTransforms[partner];
      auto& prepared = preparedTransforms[draw];
      if (camera && camera->toPrevious && same_projection(camera->projection, current.projection) &&
          !has_name(entry.source) && !in_view_space(current.position) && animation_reset(entry, old, *camera->toPrevious)) {
        entry.followsCamera = true;
        prepared.reset = true;
        return;
      }
      prepared.previousProjectionEntry = partner;
      prepared.nonIndexedPairOffset = offset;
      prepare_rigid_pair(partner, draw, MotionSpace::World, &preparedPairs[offset],
                         last == kNoPreparedPair ? nullptr : &preparedPairs[last]);
      last = offset;
      // only a turned pair can still be frozen by the viewport vote.
      const auto& position = preparedPairs[offset];
      if (position.valid && !position.turned && preparedPairs[offset + 1].valid && !in_view_space(position.current)) {
        continue_track(entry, old, camera);
      }
    };
    const auto appendPreparedPair = [&](const Mat3x4<float>& previousPosition,
                                        const Mat3x4<float>& currentPosition,
                                        const Mat3x4<float>& previousNormal,
                                        const Mat3x4<float>& currentNormal,
                                        bool indexed, MotionSpace space = MotionSpace::World) {
      const size_t pairOffset = allocatePair();
      auto& position = preparedPairs[pairOffset];
      auto& normal = preparedPairs[pairOffset + 1];
      position = indexed ? prepare_indexed_pair(previousPosition, currentPosition, space)
                         : prepare_affine_pair(previousPosition, currentPosition, space);
      countPair(position);
      normal = indexed ? prepare_indexed_pair(previousNormal, currentNormal, space)
                       : prepare_affine_pair(previousNormal, currentNormal, space);
      if (indexed) {
        // Lighting follows whichever way the mesh itself is drawn.
        normal.turned = position.turned;
      }
      return pairOffset;
    };

    // Content-keyed palette pairing: a mesh split across draws repeats bone matrices byte
    // for byte, so a chunk with no partner of its own can borrow a sibling's.
    static std::vector<uint32_t> paletteDraws;
    paletteDraws.clear();

    struct PaletteSlotKey {
      HashType hash = 0;
      uint32_t palette = 0;
      uint32_t slot = 0;
    };
    static std::vector<PaletteSlotKey> paletteSlotKeys;
    static std::vector<ResolvedSlot> resolvedSlots;
    static std::vector<size_t> resolvedProjectionEntry;
    // The first pair that was prepared for each resolved bone.
    static std::vector<size_t> bonePairs;
    paletteSlotKeys.clear();
    bonePairs.clear();
    constexpr size_t MinRigidDraws = 256;
    const bool collectRigid = s_perspectiveMatches >= MinRigidDraws;
    struct RigidDraw {
      size_t draw;
      const ViewCamera* camera;
    };
    static std::vector<RigidDraw> rigidDraws;
    rigidDraws.clear();
    for (size_t draw = 0; (blending || collectRigid) && draw < s_currentDraws.size(); ++draw) {
      const auto& summary = s_currentDraws[draw];
      const auto& transform = s_currentFrameTransforms[draw].transform;
      if (!summary.indexed) {
        if (collectRigid && !summary.kept && !summary.flat && !summary.owned &&
            !s_currentFrameTransforms[draw].fillsView &&
            currentToPrevious[draw] < s_previousFrameTransforms.size()) {
          const auto* camera = camera_of(transform);
          if (!camera || !camera->cut) rigidDraws.push_back({draw, camera});
        }
        continue;
      }
      if (!blending || transform.usedMatrixMask == 0) continue;
      const auto palette = static_cast<uint32_t>(paletteDraws.size());
      paletteDraws.push_back(static_cast<uint32_t>(draw));
      for (uint32_t slot = 0; slot < MaxPnMtx; ++slot) {
        if ((transform.usedMatrixMask & (1u << slot)) == 0) {
          continue;
        }
        paletteSlotKeys.push_back({combine_identity(transform.indexedMatrices->slotHash[slot],
                                                   transform.viewportIdentity), palette, slot});
      }
    }
    static std::vector<size_t> palettePairs;
    palettePairs.assign(paletteDraws.size() * MaxPnMtx, kNoPreparedPair);
    for (size_t palette = 0; palette < paletteDraws.size(); ++palette) {
      preparedTransforms[paletteDraws[palette]].indexedPairOffsets =
          std::span{palettePairs}.subspan(palette * MaxPnMtx, MaxPnMtx);
    }
    // workers own two pair slots and both pose-cache entries for each draw. the producer
    // resolves palettes against the same immutable match list while they work.
    const auto prepareRigid = [&](size_t begin, size_t end) {
      size_t last = kNoPreparedPair;
      for (size_t i = begin; i < end; ++i) {
        const auto& job = rigidDraws[i];
        prepareWorld(job.draw, job.camera, i * 2, last);
        auto& prepared = preparedTransforms[job.draw];
        if (!blending || prepared.reset) continue;
        const auto& position = preparedPairs[i * 2];
        if (position.valid && !position.turned) {
          prepared.changes = draw_changes(job.draw, currentToPrevious[job.draw], prepared, preparedPairs);
        }
      }
    };
    const bool parallel = rigidDraws.size() >= MinRigidDraws;
    if (parallel) {
      usedPairs = rigidDraws.size() * 2;
      if (usedPairs > preparedPairs.size()) preparedPairs.resize(usedPairs);
      InterpolationWorkerPool::instance().start(rigidDraws.size(), prepareRigid);
    }
    resolvedSlots.assign(paletteDraws.size() * MaxPnMtx, ResolvedSlot{});
    resolvedProjectionEntry.assign(paletteDraws.size(), kNoPreparedPair);
    std::sort(paletteSlotKeys.begin(), paletteSlotKeys.end(),
              [](const PaletteSlotKey& lhs, const PaletteSlotKey& rhs) {
                if (lhs.hash != rhs.hash) {
                  return lhs.hash < rhs.hash;
                }
                if (lhs.palette != rhs.palette) {
                  return lhs.palette < rhs.palette;
                }
                return lhs.slot < rhs.slot;
              });

    for (size_t runStart = 0; runStart < paletteSlotKeys.size();) {
      size_t runEnd = runStart + 1;
      while (runEnd < paletteSlotKeys.size() &&
             paletteSlotKeys[runEnd].hash == paletteSlotKeys[runStart].hash) {
        ++runEnd;
      }
      // Where this matrix was last frame, per the draws that did match. Partners that
      // disagree mean no single previous pose, so the coupled unit duplicates.
      const Mat3x4<float>* sourcePosition = nullptr;
      const Mat3x4<float>* sourceNormal = nullptr;
      size_t sourceEntry = kNoPreparedPair;
      HashType sourceHash = 0;
      bool ambiguous = false;
      for (size_t keyIndex = runStart; keyIndex < runEnd && !ambiguous; ++keyIndex) {
        const uint32_t drawIndex = paletteDraws[paletteSlotKeys[keyIndex].palette];
        const size_t previousIndex = currentToPrevious[drawIndex];
        if (previousIndex >= s_previousFrameTransforms.size()) {
          continue;
        }
        const auto& current = s_currentFrameTransforms[drawIndex].transform;
        const auto& previous = s_previousFrameTransforms[previousIndex].transform;
        // A slot index is an absolute palette address, which is why it pairs matched draws
        // and why a changed layout invalidates every slot as a source.
        if (!previous.indexedMatrices || previous.usedMatrixMask != current.usedMatrixMask) {
          continue;
        }
        const uint32_t slot = paletteSlotKeys[keyIndex].slot;
        const HashType candidateHash = previous.indexedMatrices->slotHash[slot];
        if (sourcePosition == nullptr) {
          sourcePosition = &previous.indexedMatrices->position[slot];
          sourceNormal = &previous.indexedMatrices->normal[slot];
          sourceHash = candidateHash;
          sourceEntry = previousIndex;
        } else if (candidateHash != sourceHash) {
          ambiguous = true;
        }
      }
      if (ambiguous || sourcePosition == nullptr) {
        runStart = runEnd;
        continue;
      }
      for (size_t keyIndex = runStart; keyIndex < runEnd; ++keyIndex) {
        const auto& key = paletteSlotKeys[keyIndex];
        resolvedSlots[static_cast<size_t>(key.palette) * MaxPnMtx + key.slot] = {
            sourcePosition, sourceNormal, static_cast<uint32_t>(bonePairs.size())};
        if (resolvedProjectionEntry[key.palette] == kNoPreparedPair) {
          resolvedProjectionEntry[key.palette] = sourceEntry;
        }
      }
      bonePairs.push_back(kNoPreparedPair);
      runStart = runEnd;
    }

    // quad matching only fills missing partners. all scheduled draws already have one.
    pair_quads(currentToPrevious);
    if (parallel) InterpolationWorkerPool::instance().finish();

    // a few spinning parts are normal, but most of a view turning at once means the camera flipped.
    struct ViewTurn {
      HashType viewport = 0;
      uint32_t judged = 0;
      uint32_t turned = 0;

      [[nodiscard]] bool flipped() const noexcept { return turned * 4 > judged * 3; }
    };
    static std::vector<ViewTurn> viewTurns;
    viewTurns.clear();
    const auto viewTurnOfDraw = [&](size_t draw) {
      const HashType viewport = s_currentFrameTransforms[draw].transform.viewportIdentity;
      auto viewTurn = std::find_if(viewTurns.begin(), viewTurns.end(),
                                   [&](const ViewTurn& turn) { return turn.viewport == viewport; });
      if (viewTurn == viewTurns.end()) {
        viewTurn = viewTurns.insert(viewTurns.end(), ViewTurn{.viewport = viewport});
      }
      return viewTurn;
    };

    // Draws that nothing is known about, or that were put elsewhere.
    static std::vector<size_t> strangers;
    strangers.clear();
    uint32_t flatDraws = 0;
    size_t nextPalette = 0;
    size_t lastWorld = kNoPreparedPair;
    size_t lastScreen = kNoPreparedPair;
    for (size_t draw = 0; draw < s_currentFrameTransforms.size(); ++draw) {
      auto& entry = s_currentFrameTransforms[draw];
      const auto& current = entry.transform;
      auto& prepared = preparedTransforms[draw];
      // kept and cut draws still occupy their place in the palette list.
      const size_t palette = current.indexedMatrices && current.usedMatrixMask ? nextPalette++ : kNoPreparedPair;
      if (entry.kept || entry.fillsView || (!blending && (entry.owned || current.indexedMatrices))) {
        continue;
      }
      if (entry.flat && !entry.owned) {
        const size_t partner = currentToPrevious[draw];
        if (partner < s_previousFrameTransforms.size() && continues(s_previousFrameTransforms[partner], entry)) {
          continue_track(entry, s_previousFrameTransforms[partner], nullptr);
          if (!blending) continue;
          prepared.previousProjectionEntry = partner;
          prepared.nonIndexedPairOffset = allocatePair();
          prepare_rigid_pair(partner, draw, MotionSpace::Screen, &preparedPairs[prepared.nonIndexedPairOffset],
                             lastScreen == kNoPreparedPair ? nullptr : &preparedPairs[lastScreen]);
          lastScreen = prepared.nonIndexedPairOffset;
          flatDraws += preparedPairs[prepared.nonIndexedPairOffset].identical ? 0u : 1u;
        }
        continue;
      }
      const auto* camera = entry.flat || prepared.nonIndexedPairOffset != kNoPreparedPair ? nullptr : camera_of(current);
      if (camera != nullptr && camera->cut) {
        continue;
      }
      if (entry.owned) {
        // Its quads move, and not its matrix.
        prepared.previousProjectionEntry =
            currentToPrevious[draw] < s_previousFrameTransforms.size() ? currentToPrevious[draw] : kNoPreparedPair;
        const auto& block = s_blocks.draws[draw];
        if (prepared.previousProjectionEntry == kNoPreparedPair && camera && block.quads &&
            s_blocks.quads[block.firstQuad].billboard && same_projection(camera->projection, current.projection)) {
          prepared.previousProjectionEntry = camera->previousEntry;
        }
        continue;
      }
      if (current.indexedMatrices) {
        if (palette == kNoPreparedPair) {
          continue;
        }
        prepared.previousProjectionEntry = resolvedProjectionEntry[palette];
        // A palette is one deformation unit: interpolating only the resolved slots cracks
        // the mesh, so any unresolved slot duplicates the whole current draw.
        bool allSlotsValid = true;
        for (size_t slot = 0; slot < MaxPnMtx; ++slot) {
          if ((current.usedMatrixMask & (1u << slot)) == 0) {
            continue;
          }
          const auto& resolved = resolvedSlots[static_cast<size_t>(palette) * MaxPnMtx + slot];
          if (resolved.position == nullptr) {
            allSlotsValid = false;
            strangers.push_back(draw);
            break;
          }
          const auto& position = current.indexedMatrices->position[slot];
          const auto& normal = current.indexedMatrices->normal[slot];
          size_t& known = bonePairs[resolved.bone];
          size_t pairOffset;
          if (known != kNoPreparedPair && same_matrix(preparedPairs[known].current, position) &&
              same_matrix(preparedPairs[known + 1].current, normal)) {
            pairOffset = appendCopy(known);
            countPair(preparedPairs[pairOffset]);
          } else {
            known = pairOffset = appendPreparedPair(*resolved.position, position, *resolved.normal, normal, true);
          }
          prepared.indexedPairOffsets[slot] = pairOffset;
          if (!preparedPairs[pairOffset].valid || !preparedPairs[pairOffset + 1].valid) {
            allSlotsValid = false;
            if (preparedPairs[pairOffset].reject == PreparedAffinePair::Reject::Moved) {
              strangers.push_back(draw);
            }
            break;
          }
        }
        prepared.indexedValid = allSlotsValid;
      } else {
        const size_t previousTransformIndex = currentToPrevious[draw];
        if (previousTransformIndex >= s_previousFrameTransforms.size()) {
          strangers.push_back(draw);
          continue;
        }
        if (prepared.nonIndexedPairOffset == kNoPreparedPair && !prepared.reset) {
          prepareWorld(draw, camera, allocatePair(), lastWorld);
        }
        if (prepared.reset) {
          strangers.push_back(draw);
          continue;
        }
        countPair(preparedPairs[prepared.nonIndexedPairOffset]);
        const auto& position = preparedPairs[prepared.nonIndexedPairOffset];
        if (position.valid) {
          const auto viewTurn = viewTurnOfDraw(draw);
          ++viewTurn->judged;
          viewTurn->turned += position.turned ? 1u : 0u;
        }
        if (position.reject == PreparedAffinePair::Reject::Moved) {
          strangers.push_back(draw);
        }
      }
    }
    s_diagFlat.store(flatDraws, std::memory_order_relaxed);
    static std::vector<uint8_t> resetPalettes;
    resetPalettes.assign(paletteDraws.size(), 0);
    const auto preparedPalette = [&](uint32_t palette) -> PreparedTransformInterpolation& {
      return preparedTransforms[paletteDraws[palette]];
    };
    const auto viewTurnOf = [&](uint32_t palette) { return viewTurnOfDraw(paletteDraws[palette]); };
    // A bone is one run of equal slot hashes, shared by every chunk that uses it.
    const auto forEachBone = [&](const auto& visit) {
      for (size_t runStart = 0; runStart < paletteSlotKeys.size();) {
        size_t runEnd = runStart + 1;
        while (runEnd < paletteSlotKeys.size() && paletteSlotKeys[runEnd].hash == paletteSlotKeys[runStart].hash) {
          ++runEnd;
        }
        visit(std::span{paletteSlotKeys.data() + runStart, runEnd - runStart});
        runStart = runEnd;
      }
    };
    forEachBone([&](std::span<const PaletteSlotKey> bone) {
      const auto judged = std::find_if(bone.begin(), bone.end(), [&](const PaletteSlotKey& key) {
        return preparedPalette(key.palette).indexedValid;
      });
      if (judged == bone.end()) {
        return;
      }
      const auto& resolved = resolvedSlots[static_cast<size_t>(judged->palette) * MaxPnMtx + judged->slot];
      const auto& current = s_currentFrameTransforms[paletteDraws[judged->palette]].transform;
      // Bones hidden by zero scale have no orientation to judge.
      if (!blendable_degenerate(*resolved.position) ||
          !blendable_degenerate(current.indexedMatrices->position[judged->slot])) {
        return;
      }
      const auto viewTurn = viewTurnOf(judged->palette);
      ++viewTurn->judged;
      if (!preparedPairs[preparedPalette(judged->palette).indexedPairOffsets[judged->slot]].turned) {
        return;
      }
      ++viewTurn->turned;
      for (const auto& key : bone) {
        if (preparedPalette(key.palette).indexedValid) {
          resetPalettes[key.palette] = 1;
        }
      }
    });
    // Spreads a flag to every chunk joined to a flagged one through a visible bone.
    const auto spreadThroughBones = [&](std::vector<uint8_t>& flags) {
      if (std::ranges::find(flags, 1) == flags.end()) return;
      for (bool spread = true; spread;) {
        spread = false;
        forEachBone([&](std::span<const PaletteSlotKey> bone) {
          // Hidden bones are all alike, so they do not join meshes.
          const auto& front = bone.front();
          if (!blendable_degenerate(
                  s_currentFrameTransforms[paletteDraws[front.palette]].transform.indexedMatrices->position[front.slot]) ||
              std::none_of(bone.begin(), bone.end(), [&](const PaletteSlotKey& key) { return flags[key.palette] != 0; })) {
            return;
          }
          for (const auto& key : bone) {
            if (flags[key.palette] == 0 && preparedPalette(key.palette).indexedValid) {
              flags[key.palette] = 1;
              spread = true;
            }
          }
        });
      }
    };
    // A flipped view repeats the end pose of every turned mesh and rigid draw. Otherwise a bone jumping past 90 degrees
    // is an animation reset, which moves the rest of its mesh too, so every bone of every chunk joined to it keeps its
    // current basis.
    static std::vector<uint8_t> frozenPalettes;
    frozenPalettes.assign(paletteDraws.size(), 0);
    for (uint32_t palette = 0; palette < paletteDraws.size(); ++palette) {
      const auto viewTurn = resetPalettes[palette] != 0 ? viewTurnOf(palette) : viewTurns.end();
      if (viewTurn != viewTurns.end() && viewTurn->flipped()) {
        frozenPalettes[palette] = 1;
        resetPalettes[palette] = 0;
      }
    }
    spreadThroughBones(frozenPalettes);
    for (uint32_t palette = 0; palette < paletteDraws.size(); ++palette) {
      if (frozenPalettes[palette] != 0) {
        preparedPalette(palette).indexedValid = false;
        resetPalettes[palette] = 0;
        ++frozenPairs;
        ++frozenTurned;
      }
    }
    spreadThroughBones(resetPalettes);
    for (uint32_t palette = 0; palette < paletteDraws.size(); ++palette) {
      if (resetPalettes[palette] == 0) {
        continue;
      }
      for (const size_t pairOffset : preparedPalette(palette).indexedPairOffsets) {
        if (pairOffset != kNoPreparedPair) {
          preparedPairs[pairOffset].turned = true;
          preparedPairs[pairOffset + 1].turned = true;
        }
      }
    }
    // What has no past moves with what is around it, as a part of a kart that comes into view does, or else stands
    // still in the world while the camera moves.
    static PartsAround parts;
    static PartsAround lastParts;
    std::swap(parts, lastParts);
    parts.clear();
    if (!blending || s_previousFrameTransforms.empty()) {
      lastParts.clear();
    }
    const auto place_of = [](const Mat3x4<float>& pose) {
      return std::array<float, 3>{pose.m0.w(), pose.m1.w(), pose.m2.w()};
    };
    uint32_t spinning = 0;
    for (size_t draw = 0; draw < preparedTransforms.size(); ++draw) {
      const auto& prepared = preparedTransforms[draw];
      const auto& entry = s_currentFrameTransforms[draw];
      const size_t offset = entry.transform.indexedMatrices
                                ? (prepared.indexedValid && entry.transform.usedMatrixMask != 0
                                       ? prepared.indexedPairOffsets[first_slot(entry.transform.usedMatrixMask)]
                                       : kNoPreparedPair)
                                : prepared.nonIndexedPairOffset;
      if (entry.flat || offset == kNoPreparedPair || !preparedPairs[offset].valid) continue;
      if (!entry.transform.indexedMatrices && preparedPairs[offset].turned) {
        if (viewTurnOfDraw(draw)->flipped()) {
          preparedPairs[offset].valid = false;
          preparedPairs[offset + 1].valid = false;
          ++frozenPairs;
          ++frozenTurned;
          continue;
        }
        ++spinning;
      }
      if (!in_view_space(preparedPairs[offset].current)) {
        if (!entry.transform.indexedMatrices && preparedPairs[offset].turned && preparedPairs[offset + 1].valid) {
          continue_track(s_currentFrameTransforms[draw], s_previousFrameTransforms[currentToPrevious[draw]],
                         camera_of(entry.transform));
        }
        parts.add(entry.transform.viewportIdentity, preparedPairs[offset].previous, preparedPairs[offset].current);
      }
    }
    s_diagSpinning.store(spinning, std::memory_order_relaxed);
    // What led something new at `place` there, from this view to the previous one.
    const auto carried_from = [&](const FrameTransformSnapshot& transform, const ViewCamera* camera,
                                  const std::array<float, 3>& place) -> std::optional<Affine> {
      const auto* view = camera != nullptr && camera->toPrevious ? &*camera->toPrevious : nullptr;
      auto motion = parts.motion_at(transform.viewportIdentity, place, view);
      if (!motion) {
        // It may have taken the place of something that is gone: a kart farther away is another model, and one that
        // uses a Bullet Bill is none at all. Then it goes on as that did.
        motion = lastParts.motion_at(transform.viewportIdentity, place, view);
      }
      return motion || view == nullptr ? motion : std::optional{*view};
    };
    uint32_t carried = 0;
    if (!blending) strangers.clear();
    for (const size_t draw : strangers) {
      if (viewTurnOfDraw(draw)->flipped()) continue;
      const auto& current = s_currentFrameTransforms[draw].transform;
      const auto* camera = camera_of(current);
      if (camera == nullptr || (current.indexedMatrices && current.usedMatrixMask == 0)) continue;
      const auto place =
          place_of(current.indexedMatrices ? current.indexedMatrices->position[first_slot(current.usedMatrixMask)]
                                           : current.position);
      const auto toPrevious = s_currentFrameTransforms[draw].followsCamera ? camera->toPrevious
                                                                         : carried_from(current, camera, place);
      if (!toPrevious) continue;
      ++carried;
      auto& prepared = preparedTransforms[draw];
      const auto before = [&toPrevious](const Mat3x4<float>& pose) {
        return toPrevious->after(Affine::from(pose)).to_float();
      };
      const auto normal_before = [&before](const Mat3x4<float>& normal) {
        auto turned = before(normal);
        turned.m0.w() = normal.m0.w();
        turned.m1.w() = normal.m1.w();
        turned.m2.w() = normal.m2.w();
        return turned;
      };
      prepared.previousProjectionEntry =
          same_projection(camera->projection, current.projection) ? camera->previousEntry : kNoPreparedPair;
      if (!current.indexedMatrices) {
        const bool wasFrozen = prepared.nonIndexedPairOffset != kNoPreparedPair;
        prepared.nonIndexedPairOffset = appendPreparedPair(before(current.position), current.position,
                                                           normal_before(current.normal), current.normal, false,
                                                           MotionSpace::Carried);
        frozenPairs -= wasFrozen ? 1u : 0u;
        frozenMoved -= wasFrozen ? 1u : 0u;
        continue;
      }
      bool allSlotsValid = true;
      for (size_t slot = 0; slot < MaxPnMtx; ++slot) {
        if ((current.usedMatrixMask & (1u << slot)) == 0) {
          continue;
        }
        // Bones that other parts of the mesh know keep their own way.
        const size_t known = prepared.indexedPairOffsets[slot];
        if (known != kNoPreparedPair && preparedPairs[known].valid && preparedPairs[known + 1].valid) {
          continue;
        }
        if (known != kNoPreparedPair && preparedPairs[known].reject == PreparedAffinePair::Reject::Moved) {
          --frozenPairs;
          --frozenMoved;
        }
        const auto& position = current.indexedMatrices->position[slot];
        const auto& normal = current.indexedMatrices->normal[slot];
        const size_t offset = appendPreparedPair(before(position), position, normal_before(normal), normal, true,
                                                 MotionSpace::Carried);
        prepared.indexedPairOffsets[slot] = offset;
        allSlotsValid = allSlotsValid && preparedPairs[offset].valid && preparedPairs[offset + 1].valid;
      }
      prepared.indexedValid = allSlotsValid;
    }
    // New particles appear with the frame that has them, all at once, so that a flame whose particles only last for a
    // frame does not flicker. Until its end they move with what they came out of.
    static std::vector<Corners> origins;
    origins.clear();
    uint32_t movedQuads = 0;
    uint32_t bornQuads = 0;
    size_t nearbySearches = 0;
    for (size_t i = 0; blending && i < s_blocks.quads.size(); ++i) {
      const auto& quad = s_blocks.quads[i];
      const auto& transform = s_currentFrameTransforms[quad.draw].transform;
      // No camera sees the 2D layers.
      const bool flat = s_currentFrameTransforms[quad.draw].flat;
      const auto* camera = flat ? nullptr : camera_of(transform);
      auto& origin = origins.emplace_back(quad.corners);
      if (s_currentFrameTransforms[quad.draw].kept || (camera != nullptr && camera->cut) ||
          (s_currentFrameTransforms[quad.draw].fillsView && i == s_blocks.draws[quad.draw].firstQuad)) {
        continue;
      }
      if (s_previousQuads[i] != NoQuad) {
        const auto& before = s_previousBlocks.quads[s_previousQuads[i]].corners;
        const auto from = middle_of(before);
        const auto to = middle_of(quad.corners);
        const std::array<float, 3> way{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
        const float reach = flat ? maximum_translation(true) : travel_limit(from[2], to[2]);
        if (dot3(way, way) <= reach * reach) {
          origin = before;
          ++movedQuads;
          continue;
        }
      }
      ++bornQuads;
      if (quad.billboard && camera && !same_projection(camera->projection, transform.projection)) continue;
      // limit part scans during bursts. remaining billboards still move with their view.
      if (quad.billboard && nearbySearches++ >= 256) {
        if (camera && camera->toPrevious) origin = move_quad(quad.corners, *camera->toPrevious, true);
        continue;
      }
      if (const auto toPrevious = flat ? std::nullopt : carried_from(transform, camera, middle_of(quad.corners))) {
        origin = move_quad(quad.corners, *toPrevious, quad.billboard);
      }
    }
    s_diagQuads.store(movedQuads, std::memory_order_relaxed);
    s_diagNewQuads.store(bornQuads, std::memory_order_relaxed);
    s_diagCarried.store(carried, std::memory_order_relaxed);
    s_diagFrozen.store(frozenPairs, std::memory_order_relaxed);
    s_diagFrozenMoved.store(frozenMoved, std::memory_order_relaxed);
    s_diagFrozenTurned.store(frozenTurned, std::memory_order_relaxed);
    s_diagArc.store(arcPairs, std::memory_order_relaxed);

    // the vertices of a skinned mesh turn against its matrix, so both have to blend from the same draw.
    for (auto& [id, mesh] : s_currentVertices) {
      const auto pair = preparedTransforms[mesh.draw].nonIndexedPairOffset;
      if (currentToPrevious[mesh.draw] < s_previousFrameTransforms.size() && pair != kNoPreparedPair &&
          preparedPairs[pair].valid && std::ranges::find(strangers, mesh.draw) == strangers.end() &&
          (!s_currentFrameTransforms[mesh.draw].frozenDepth ||
           same_block_layout(mesh.draw, currentToPrevious[mesh.draw]))) {
        mesh.partner = currentToPrevious[mesh.draw];
      }
    }

    if (blending) {
      moves = write_blended_blocks(weights, extraPictures, changesFrame, currentToPrevious, preparedTransforms,
                                   preparedPairs, origins, uniforms, alignment, blockCopies, vertices, vertexCopies);
      moves =
          write_handed_panes(weights, extraPictures, changesFrame, uniforms, alignment, blockCopies, textures) || moves;
    }
  }
  if (skin.storage) {
    moves = stage_skinned_vertices(weights, *skin.storage, skin.base, *skin.offsets) || moves;
  }
  s_frameOpen = false;
  retire_frame_transforms();
  std::swap(s_previousPoses, s_poses);
  return moves;
}

void get_frame_interpolation_diagnostics(AuroraFrameInterpolationDiagnostics& diagnostics) noexcept {
  diagnostics.targetFps = frame_interpolation_fps();
  diagnostics.pictures = s_diagPictures.load(std::memory_order_relaxed);
  diagnostics.candidates = s_diagCandidates.load(std::memory_order_relaxed);
  diagnostics.matchable = s_diagMatchable.load(std::memory_order_relaxed);
  diagnostics.matches = s_diagMatches.load(std::memory_order_relaxed);
  diagnostics.frozen = s_diagFrozen.load(std::memory_order_relaxed);
  diagnostics.frozenMoved = s_diagFrozenMoved.load(std::memory_order_relaxed);
  diagnostics.frozenTurned = s_diagFrozenTurned.load(std::memory_order_relaxed);
  diagnostics.rotationCompensated = s_diagArc.load(std::memory_order_relaxed);
  diagnostics.spinning = s_diagSpinning.load(std::memory_order_relaxed);
  diagnostics.changed = s_diagChanged.load(std::memory_order_relaxed);
  diagnostics.flat = s_diagFlat.load(std::memory_order_relaxed);
  diagnostics.placed = s_diagPlaced.load(std::memory_order_relaxed);
  diagnostics.carried = s_diagCarried.load(std::memory_order_relaxed);
  diagnostics.particles = s_diagQuads.load(std::memory_order_relaxed);
  diagnostics.newParticles = s_diagNewQuads.load(std::memory_order_relaxed);
  diagnostics.cuts = s_diagCuts.load(std::memory_order_relaxed);
  diagnostics.framesSealed = s_diagFramesSealed.load(std::memory_order_relaxed);
  diagnostics.framesLowMatch = s_diagFramesLowMatch.load(std::memory_order_relaxed);
  diagnostics.framesLate = s_diagFramesLate.load(std::memory_order_relaxed);
}

namespace {
std::optional<SkinLayout> skin_layout(GXVtxFmt fmt) noexcept {
  const auto& state = g_gxState;
  const auto& pos = state.arrays[GX_VA_POS];
  const auto& nrm = state.arrays[GX_VA_NRM];
  const auto& attrs = state.vtxFmts[fmt].attrs;
  constexpr u32 MaxVertices = 65536;
  if (interleaved_skin(state, fmt)) {
    if (pos.size < 12 || nrm.size < 3 || pos.size > pos.stride * MaxVertices || nrm.size > pos.stride * MaxVertices) {
      return {};
    }
    const auto offset =
        static_cast<u32>(reinterpret_cast<uintptr_t>(nrm.data) - reinterpret_cast<uintptr_t>(pos.data));
    return SkinLayout{.positions = (pos.size - 12) / pos.stride + 1,
                      .normals = (nrm.size - 3) / nrm.stride + 1,
                      .positionStride = pos.stride,
                      .normalStride = nrm.stride,
                      .normalOffset = offset,
                      .bytes = (std::max(pos.size, offset + nrm.size) + 3) & ~3u,
                      .interleaved = true,
                      .littleEndian = pos.le};
  }
  const auto indexed = [&](GXAttr attr) {
    return state.vtxDesc[attr] == GX_INDEX8 || state.vtxDesc[attr] == GX_INDEX16;
  };
  if (!indexed(GX_VA_POS) || !indexed(GX_VA_NRM) || !pos.data || !nrm.data ||
      attrs[GX_VA_POS].cnt != GX_POS_XYZ || attrs[GX_VA_POS].type != GX_S16 || pos.stride != 6 ||
      attrs[GX_VA_NRM].cnt != GX_NRM_XYZ || attrs[GX_VA_NRM].type != GX_S8 || nrm.stride != 3 ||
      !pos.size || pos.size > 6 * MaxVertices || pos.size % 6 || nrm.size != pos.size / 2) return {};
  const u32 normalOffset = (pos.size + 3) & ~3u;
  return SkinLayout{.positions = pos.size / 6,
                    .normals = nrm.size / 3,
                    .positionStride = 6,
                    .normalStride = 3,
                    .normalOffset = normalOffset,
                    .bytes = (normalOffset + nrm.size + 3) & ~3u,
                    .littleEndian = pos.le};
}

// `output` starts as the current pose, for the bytes between the vertices.
void blend_skin(const SkinLayout& layout, const uint8_t* from, const uint8_t* to, float t, uint8_t* output) noexcept {
  const auto blend = [t](int x, int y, int limit) {
    return std::clamp(static_cast<int>(std::lrint(x + (y - x) * t)), -limit, limit - 1);
  };
  const auto le = layout.littleEndian;
  if (layout.interleaved) {
    const bool swap = le != (std::endian::native == std::endian::little);
    const auto read = [swap](const uint8_t* p) {
      uint32_t bits;
      std::memcpy(&bits, p, sizeof(bits));
      return std::bit_cast<float>(swap ? bswap(bits) : bits);
    };
    for (u32 i = 0; i < layout.positions; ++i) {
      for (u32 at = i * layout.positionStride, end = at + 12; at < end; at += 4) {
        const float x = read(from + at);
        auto bits = std::bit_cast<uint32_t>(x + (read(to + at) - x) * t);
        if (swap) bits = bswap(bits);
        std::memcpy(output + at, &bits, sizeof(bits));
      }
    }
  } else {
    const auto read = [le](const uint8_t* p) { return static_cast<int16_t>((p[le] << 8) | p[!le]); };
    for (u32 at = 0; at < layout.positions * 6; at += 2) {
      const auto v = static_cast<uint16_t>(blend(read(from + at), read(to + at), 32768));
      output[at + le] = static_cast<uint8_t>(v >> 8);
      output[at + !le] = static_cast<uint8_t>(v);
    }
  }
  for (u32 i = 0; i < layout.normals; ++i) {
    for (u32 at = layout.normalOffset + i * layout.normalStride, end = at + 3; at < end; ++at) {
      output[at] = static_cast<uint8_t>(blend(static_cast<int8_t>(from[at]), static_cast<int8_t>(to[at]), 128));
    }
  }
}

// the pose that a mesh blends from. an interleaved one has a new address, so it follows its matrix.
const VertexSnapshot* previous_pose(HashType id, const VertexSnapshot& current) noexcept {
  if (!current.layout.interleaved) {
    const auto found = s_previousVertices.find(id);
    if (found == s_previousVertices.end()) return nullptr;
    const auto& draw = s_currentFrameTransforms[current.draw];
    const auto& before = s_previousFrameTransforms[found->second.draw];
    const bool pictured = before.identity.combined != found->second.look || draw.identity.combined != current.look;
    if ((pictured && before.transform.viewportIdentity != draw.transform.viewportIdentity) ||
        (draw.frozenDepth && current.partner != found->second.draw)) return nullptr;
    return &found->second;
  }
  if (current.partner == SIZE_MAX) return nullptr;
  for (const auto& [key, before] : s_previousVertices) {
    if (before.draw == current.partner && before.look == current.look && before.layout == current.layout) {
      return &before;
    }
  }
  return nullptr;
}
} // namespace

InterpolatedVertices record_interpolated_vertices(GXVtxFmt fmt) noexcept {
  if (s_currentFrameTransforms.empty() || s_currentFrameTransforms.back().flat ||
      s_currentFrameTransforms.back().fillsView) return {};
  const auto layout = skin_layout(fmt);
  if (!layout) return {};
  const auto& pos = g_gxState.arrays[GX_VA_POS];
  const auto& nrm = g_gxState.arrays[GX_VA_NRM];

  const std::array<uintptr_t, 4> key{reinterpret_cast<uintptr_t>(pos.data), reinterpret_cast<uintptr_t>(nrm.data),
                                    pos.size, uintptr_t(g_gxState.vtxFmts[fmt].attrs[GX_VA_POS].frac) * 2 + pos.le};
  const HashType id = xxh3_hash_s(key.data(), sizeof(key));
  const auto look = s_currentFrameTransforms.back().identity.combined;
  if (!s_skinLooks) {
    s_previouslyDrawn.build(s_previousDraws, &DrawSummary::drawn,
                            [](uint32_t draw) { return !s_previousDraws[draw].owned && !s_previousDraws[draw].kept; });
    s_skinLooks = &s_previouslyDrawn;
  }
  const bool sameMesh = s_skinLooks->find(look) != DrawGroups::None;
  const auto found = s_currentVertices.find(id);
  if (found != s_currentVertices.end()) {
    const auto& cached = found->second;
    if (cached.positionStart == pos.cachedRange.offset && cached.normalStart == nrm.cachedRange.offset) {
      return sameMesh ? cached.replay : InterpolatedVertices{};
    }
    // a scratch array reused for another draw has no unique previous pose.
    return {};
  }

  constexpr size_t budget = 2u << 20;
  if (s_snapshotBytes + layout->bytes > budget) return {};
  s_snapshotBytes += layout->bytes;
  auto& current = s_currentVertices[id];
  current.layout = *layout;
  current.positionStart = pos.cachedRange.offset;
  current.normalStart = nrm.cachedRange.offset;
  current.look = look;
  current.draw = s_currentFrameTransforms.size() - 1;
  current.bytes.resize(layout->bytes);
  std::memcpy(current.bytes.data(), pos.data, pos.size);
  std::memcpy(current.bytes.data() + layout->normalOffset, nrm.data, nrm.size);
  if (!sameMesh) return {};
  if (!layout->interleaved) {
    const auto previous = s_previousVertices.find(id);
    if (previous == s_previousVertices.end() || previous->second.layout != *layout ||
        previous->second.bytes == current.bytes) return {};
  }

  // native passes can already be encoded at seal. reserve a private pose so the cached arrays stay intact.
  if (!gfx::draw_space_available(0, 0, layout->bytes + budget, 1, 0)) return {};
  const auto range = gfx::push_storage(current.bytes.data(), current.bytes.size());
  if (!range.size) return {};
  current.replay = {.mesh = s_skinCount++, .native = range.offset, .normalOffset = layout->normalOffset,
                    .bytes = layout->bytes};
  return current.replay;
}

thread_local std::span<const uint32_t> g_skinOffsets;

// the clock chooses the weights only once the frame is complete.
bool stage_skinned_vertices(std::span<const float> weights, gfx::StagedBytes& storage, uint32_t base,
                            std::vector<uint32_t>& offsets) noexcept {
  const auto extra = weights.empty() ? 0 : weights.size() - 1;
  offsets.assign(extra * s_skinCount, NoBlendedCopy);
  if (weights.empty() || !s_skinCount) return false;
  bool moves = false;
  for (const auto& [id, current] : s_currentVertices) {
    const auto& replay = current.replay;
    if (replay.mesh == UINT32_MAX) continue;
    const auto& draw = s_currentFrameTransforms[current.draw];
    const auto* camera = camera_of(draw.transform);
    if (draw.kept || (camera && camera->cut)) continue;
    const auto* before = previous_pose(id, current);
    if (before == nullptr || before->bytes == current.bytes) continue;
    const auto start = extra ? storage.reserve(replay.bytes * extra, 4, 0) : std::nullopt;
    if (extra && !start) continue;
    static std::vector<uint8_t> output;
    output = current.bytes;
    for (size_t slot = 0; slot < weights.size(); ++slot) {
      const auto t = weights[slot];
      if (slot == extra && t == 1.f) break;
      blend_skin(current.layout, before->bytes.data(), current.bytes.data(), t, output.data());
      const uint32_t at = slot == extra ? replay.native - base : *start + slot * replay.bytes;
      storage.write(at, output.data(), output.size());
      if (slot < extra) offsets[slot * s_skinCount + replay.mesh] = base + at;
      moves = true;
    }
  }
  return moves;
}

void extend_interpolation_draw(uint16_t usedPnMtxMask, uint32_t vertices) noexcept {
  if (s_currentFrameTransforms.empty()) {
    return;
  }
  s_currentFrameTransforms.back().vertices += vertices;
  s_currentFrameTransforms.back().fillsView = false;
  auto& snapshot = s_currentFrameTransforms.back().transform;
  if (!snapshot.indexedMatrices) {
    // One-matrix draws all read the current matrix index, which a merge cannot
    // have changed either.
    return;
  }
  const uint16_t addedSlots = static_cast<uint16_t>(usedPnMtxMask & ~snapshot.usedMatrixMask);
  if (addedSlots == 0) {
    return;
  }
  for (size_t slot = 0; slot < MaxPnMtx; ++slot) {
    if ((addedSlots & (1u << slot)) == 0) {
      continue;
    }
    snapshot.indexedMatrices->position[slot] = g_gxState.pnMtx[slot].pos;
    snapshot.indexedMatrices->normal[slot] = g_gxState.pnMtx[slot].nrm;
    snapshot.indexedMatrices->slotHash[slot] =
        xxh3_hash_s(&g_gxState.pnMtx[slot].pos, sizeof(Mat3x4<float>),
                    xxh3_hash_s(&g_gxState.pnMtx[slot].nrm, sizeof(Mat3x4<float>)));
  }
  snapshot.usedMatrixMask |= addedSlots;
}

ByteBuffer map_interpolation_uniform(size_t capacity) noexcept {
  auto& bytes = s_blocks.bytes;
  if (capacity > bytes.capacity() - bytes.size()) {
    bytes.reserve_extra(capacity);
  }
  return ByteBuffer{bytes.data() + bytes.size(), capacity};
}

uint32_t record_interpolation_draw(const InterpolatedDraw& draw,
                                   const InterpolatedUniformLayout& uniformLayout) noexcept {
  // Split-screen cameras can draw identical meshes in unrelated view spaces.
  // Scope exact, material-only and sibling-palette history to the guest viewport.
  // Logical coordinates keep render-scale changes out of the camera identity.
  struct View {
    std::array<float, 6> values;
    HashType identity;
    // Of the scene, and of the 2D layers.
    std::array<HashType, 2> kinds;
  };
  const auto identify = [](const std::array<float, 6>& values) {
    const HashType identity = xxh3_hash_s(values.data(), sizeof(values));
    return View{values, identity, {combine_identity(0, identity), combine_identity(1, identity)}};
  };
  const auto& viewport = g_gxState.logicalViewport;
  const std::array<float, 6> viewportValues{viewport.left,   viewport.top,   viewport.width,
                                            viewport.height, viewport.znear, viewport.zfar};
  // Most draws share the viewport of the one before.
  static View view = identify(viewportValues);
  if (std::memcmp(view.values.data(), viewportValues.data(), sizeof(viewportValues)) != 0) {
    view = identify(viewportValues);
  }

  const size_t currentTransformIndex = s_currentFrameTransforms.size();
  auto& entry = s_currentFrameTransforms.emplace_back();
  entry.identity = draw.identity;
  entry.identity.combined = combine_identity(draw.identity.combined, view.kinds[draw.flat ? 1 : 0]);
  entry.identity.pipeline = combine_identity(draw.identity.pipeline, view.identity);
  const uint16_t usedPnMtxMask = draw.usedPnMtxMask;
  size_t firstMatrix = std::min<size_t>(g_gxState.currentPnMtx, MaxPnMtx - 1);
  auto& snapshot = entry.transform;
  snapshot.projection = draw.projection;
  snapshot.viewportIdentity = view.identity;
  snapshot.usedMatrixMask = usedPnMtxMask;
  if (uniformLayout.indexedMatrices) {
    snapshot.indexedMatrices = acquire_indexed_matrices();
    // Only the used slots are copied; consumers mask with usedMatrixMask, so the stale
    // pool contents of unused slots are never read.
    for (size_t i = 0; i < MaxPnMtx; ++i) {
      if ((usedPnMtxMask & (1u << i)) == 0) {
        continue;
      }
      snapshot.indexedMatrices->position[i] = g_gxState.pnMtx[i].pos;
      snapshot.indexedMatrices->normal[i] = g_gxState.pnMtx[i].nrm;
      snapshot.indexedMatrices->slotHash[i] =
          xxh3_hash_s(&g_gxState.pnMtx[i].pos, sizeof(Mat3x4<float>),
                      xxh3_hash_s(&g_gxState.pnMtx[i].nrm, sizeof(Mat3x4<float>)));
    }
    firstMatrix = std::min<size_t>(first_slot(usedPnMtxMask), MaxPnMtx - 1);
  } else {
    snapshot.position = g_gxState.pnMtx[firstMatrix].pos;
    snapshot.normal = g_gxState.pnMtx[firstMatrix].nrm;
  }

  auto& source = g_gxState.pnMtxSources[firstMatrix];
  entry.source = draw.owned ? 0 : source.address;
  entry.sourceDraw = source.draws++;
  entry.flat = draw.flat;
  entry.owned = draw.owned;
  entry.frozenDepth = draw.frozenDepth;
  entry.fillsView = draw.fillsView;
  entry.vertices = draw.vertices;
  entry.solid = draw.solid;
  entry.textures = draw.textures;
  s_currentDraws.push_back({
      .look = entry.identity.combined,
      .drawn = entry.identity.combined,
      .stable = draw.flat || draw.owned ? 0 : stable_identity(entry.identity),
      .texture = entry.identity.texture,
      .source = entry.source,
      .flat = draw.flat,
      .owned = draw.owned,
      .solid = draw.solid,
      .indexed = uniformLayout.indexedMatrices,
      .attached = !uniformLayout.indexedMatrices && in_view_space(snapshot.position),
  });
  static const BlendedFields NoFields;
  const auto& fields = uniformLayout.fields != nullptr ? *uniformLayout.fields : NoFields;
  // The same bytes are the same fields, and quicker to compare.
  if (s_blocks.fields.empty() || (std::memcmp(&s_blocks.fields.back(), &fields, sizeof(fields)) != 0 &&
                                  s_blocks.fields.back() != fields)) {
    s_blocks.fields.push_back(fields);
  }
  s_blocks.draws.push_back({
      .offset = static_cast<uint32_t>(s_blocks.bytes.size()),
      .stagedOffset = uniformLayout.stagedOffset,
      .size = static_cast<uint32_t>(uniformLayout.uniformSize),
      .projectionOffset = static_cast<uint16_t>(uniformLayout.projectionOffset),
      .positionOffset = static_cast<uint16_t>(uniformLayout.positionOffset),
      .normalOffset = static_cast<uint16_t>(uniformLayout.normalOffset),
      .currentMatrix = static_cast<uint16_t>(uniformLayout.currentMatrix),
      .fields = static_cast<uint32_t>(s_blocks.fields.size() - 1),
      .textureSteps = static_cast<uint32_t>(s_blocks.textureSteps.size()),
  });
  if (uniformLayout.sourceUniformData) {
    s_blocks.bytes.append(uniformLayout.sourceUniformData, uniformLayout.uniformSize);
  } else {
    s_blocks.bytes.append_uninitialized(uniformLayout.uniformSize);
  }
  s_blocks.textureSteps.resize(s_blocks.textureSteps.size() + fields.textureMatricesUsed * FieldBlender::StepsPerMatrix,
                               std::numeric_limits<float>::quiet_NaN());
  return static_cast<uint32_t>(currentTransformIndex);
}

void record_direct_vertices(GXPrimitive primitive, const AttrConfig& position, uint16_t count,
                            std::span<const uint8_t> vertices, uint32_t stagedOffset) noexcept {
  constexpr size_t budget = 2u << 20;
  if (s_blocks.draws.empty() || !count || s_blocks.vertices.size() + vertices.size() > budget) return;
  // point clouds have neither connectivity nor stable vertex identities
  if (primitive == GX_POINTS && (count != 1 || !in_view_space(s_currentFrameTransforms.back().transform.position))) return;
  auto& block = s_blocks.draws.back();
  const auto stride = vertices.size() / count;
  const unsigned component = position.compType == GX_F32 ? 4 : position.compType >= GX_U16 ? 2 : 1;
  if (position.attrType != GX_DIRECT || position.cnt != 3 || position.compType > GX_F32 || position.le ||
      stride > UINT8_MAX || stride < position.offset + 3 * component || stride * count != vertices.size()) return;
  if (!block.commands) {
    block.position = position;
    block.vertexStride = static_cast<uint32_t>(stride);
    block.firstCommand = static_cast<uint32_t>(s_blocks.commands.size());
    block.vertices = static_cast<uint32_t>(s_blocks.vertices.size());
    block.stagedVertices = stagedOffset;
  }
  if (block.vertexStride != stride || block.stagedVertices + block.directBytes != stagedOffset) return;
  // preserve strip and fan boundaries even when the gpu draw is merged
  s_blocks.commands.push_back({primitive, count});
  s_blocks.vertices.append(vertices.data(), vertices.size());
  block.directBytes += static_cast<uint32_t>(vertices.size());
  ++block.commands;
}

void record_interpolation_quad(uint64_t owner, std::span<const uint8_t> vertices, uint32_t stagedOffset) noexcept {
  if (s_blocks.draws.empty()) {
    return;
  }
  const auto& entry = s_currentFrameTransforms.back();
  const auto& transform = entry.transform;
  auto& block = s_blocks.draws.back();
  if (block.quads == 0) {
    block.firstQuad = static_cast<uint32_t>(s_blocks.quads.size());
    block.vertices = static_cast<uint32_t>(s_blocks.vertices.size());
    block.stagedVertices = stagedOffset;
    block.vertexStride = static_cast<uint32_t>(vertices.size() / 4);
  }
  const auto key_of = [&] {
    // The billboards of a draw all have the same.
    if (owner == 0 && block.quads != 0 && s_blocks.quads.back().billboard) {
      return s_blocks.quads.back().key;
    }
    const auto key = owner ? xxh3_hash(owner) : combine_identity(entry.identity.pipeline, entry.identity.matrixTopology);
    return combine_identity(key, transform.viewportIdentity);
  };
  RecordedQuad quad{
      .key = key_of(),
      .draw = static_cast<uint32_t>(s_blocks.draws.size() - 1),
      .billboard = owner == 0,
  };
  for (size_t corner = 0; corner < quad.corners.size(); ++corner) {
    std::array<uint32_t, 3> bits{};
    std::memcpy(bits.data(), vertices.data() + corner * block.vertexStride, sizeof(bits));
    const float x = std::bit_cast<float>(bswap(bits[0]));
    const float y = std::bit_cast<float>(bswap(bits[1]));
    const float z = std::bit_cast<float>(bswap(bits[2]));
    size_t axis = 0;
    for (const auto* row : {&transform.position.m0, &transform.position.m1, &transform.position.m2}) {
      quad.corners[corner][axis++] = row->x() * x + row->y() * y + row->z() * z + row->w();
    }
  }
  s_blocks.quads.push_back(quad);
  s_blocks.vertices.append(vertices.data(), vertices.size());
  ++block.quads;
}

void require_native_pose() noexcept { s_needsNativePose = true; }

void enable_pane_handover(bool enabled) noexcept {
  s_paneHandover.store(enabled, std::memory_order_relaxed);
}

uint32_t note_interpolation_copy(bool kept, bool depth, bool cleared, HashType picture,
                                 const GXState::CopyTextureRef* copy) noexcept {
  uint32_t replaced = 0;
  s_needsNativePose |= depth;
  // a patch overwritten by a full copy in the same frame was temporary, even on its first appearance
  if (s_pendingPatch.dest && !depth && copy && !copy->key.stridePixels && copy->key.dest == s_pendingPatch.dest &&
      copy->key.format == s_pendingPatch.format && copy->width >= s_pendingPatch.stride &&
      copy->height >= s_pendingPatch.height) {
    replaced = s_pendingPatch.stride;
    s_pendingPatch = {};
  } else if (kept || cleared || depth) {
    keep_pending_patch();
  }
  if (kept) {
    if (!cleared && copy && copy->key.dest && copy->key.stridePixels) {
      s_pendingPatch = {copy->key.dest, copy->key.format, copy->key.stridePixels, copy->height, s_currentDraws.size()};
    } else {
      keep_draws(s_currentDraws.size());
    }
  }
  if (!cleared) return replaced;
  s_firstSinceCopy = s_currentDraws.size();
  if (picture != 0) {
    // Another picture has another camera, and what is drawn into both looks alike.
    s_pictures.push_back(picture);
    const HashType view = combine_identity(picture, std::ranges::count(s_pictures, picture));
    for (size_t i = s_firstOfPicture; i < s_currentFrameTransforms.size(); ++i) {
      auto& entry = s_currentFrameTransforms[i];
      auto& draw = s_currentDraws[i];
      for (auto* identity : {&entry.transform.viewportIdentity, &entry.identity.combined, &entry.identity.pipeline}) {
        *identity = combine_identity(*identity, view);
      }
      draw.look = entry.identity.combined;
      draw.stable = draw.stable != 0 ? stable_identity(entry.identity) : 0;
      const auto& block = s_blocks.draws[i];
      for (auto& quad : std::span{s_blocks.quads}.subspan(block.firstQuad, block.quads)) {
        quad.key = combine_identity(quad.key, view);
      }
    }
  }
  s_firstOfPicture = s_currentFrameTransforms.size();
  return replaced;
}
} // namespace aurora::gx
