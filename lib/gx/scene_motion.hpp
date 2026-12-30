#pragma once

// How the camera and what is new in the picture moved between two frames, for frame interpolation.

#include <aurora/math.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace aurora::gx {
// Whether two matrices are the same to the bit. memcmp is a call for this many bytes.
template <typename Matrix>
bool same_bits(const Matrix& a, const Matrix& b) noexcept {
  std::array<uint64_t, sizeof(Matrix) / sizeof(uint64_t)> left;
  std::array<uint64_t, sizeof(Matrix) / sizeof(uint64_t)> right;
  static_assert(sizeof(left) == sizeof(Matrix));
  std::memcpy(left.data(), &a, sizeof(left));
  std::memcpy(right.data(), &b, sizeof(right));
  uint64_t different = 0;
  for (size_t i = 0; i < left.size(); ++i) {
    different |= left[i] ^ right[i];
  }
  return different == 0;
}

// An affine transform, in the precision that its inverse needs far away from the origin.
struct Affine {
  std::array<std::array<double, 4>, 3> rows{};

  static Affine from(const Mat3x4<float>& matrix) noexcept;
  [[nodiscard]] Mat3x4<float> to_float() const noexcept;
  [[nodiscard]] std::optional<Affine> inverse() const noexcept;
  // This transform after `other`.
  [[nodiscard]] Affine after(const Affine& other) const noexcept;
  // Where it takes the origin of `pose`: the last column of after().
  [[nodiscard]] std::array<double, 3> origin_after(const Mat3x4<float>& pose) const noexcept {
    const double x = pose.m0.w();
    const double y = pose.m1.w();
    const double z = pose.m2.w();
    std::array<double, 3> origin{};
    for (size_t r = 0; r < 3; ++r) {
      origin[r] = rows[r][0] * x + rows[r][1] * y + rows[r][2] * z + rows[r][3];
    }
    return origin;
  }
};

// Finds out how the camera moved between two frames. The guest only gives us model-view matrices, but for everything
// that stands still in the world, previous * inverse(current) is the same transform, whatever its own placement is:
// from the current view space into the previous one. The transform that most of the geometry agrees on is the camera's.
class CameraMotionVote {
public:
  struct Motion {
    Affine toPrevious;
    double distance = 0.;
  };
  // What add() made of two matrices, to add them somewhere else as well. Has no motion if they cannot tell.
  struct Known {
    bool asked = false;
    std::optional<Motion> motion;
  };
  void add(const Mat3x4<float>& previous, const Mat3x4<float>& current, uint32_t vertices, Known* known = nullptr);
  struct Support {
    double depth = 0.;
    uint32_t votes = 0;
  };
  [[nodiscard]] std::optional<Affine> decide(uint32_t minimumVotes = 1, Support* support = nullptr) const noexcept;

private:
  struct Candidate {
    Affine motion;
    double distance = 0.;
    double totalDepth = 0.;
    uint64_t vertices = 0;
    uint32_t votes = 1;
  };
  static constexpr size_t NoCandidate = SIZE_MAX;

  static std::optional<Motion> between(const Mat3x4<float>& previous, const Mat3x4<float>& current) noexcept;

  // What tells most candidates apart, a few at a time: how far they went to the side, and what their own distance
  // tolerates. Nothing is close to an empty place.
  struct Steps {
    static constexpr size_t Count = 8;
    std::array<double, Count> x;
    std::array<double, Count> tolerated{};

    Steps() noexcept { x.fill(std::numeric_limits<double>::infinity()); }
  };

  std::vector<Candidate> m_candidates;
  // In the order of the candidates.
  std::vector<Steps> m_steps;
  // Draws that follow each other often share their matrices, and so vote for the same.
  Mat3x4<float> m_lastPrevious{};
  Mat3x4<float> m_lastCurrent{};
  size_t m_lastCandidate = NoCandidate;
};

// Finds out how something moved that is new in a frame, and so has no past: a flame moves with the kart that it comes
// out of. The parts of a kart don't all tell the same. A wheel knows where the kart went, but it turns by itself, and a
// flame that followed it would be sent around its axle. So the parts around it decide: the movement that explains how
// most of them got where they are.
class PartsAround {
public:
  using Place = std::array<float, 3>;

  // A part that was found in both frames. Draws that only have another material than the one before count once.
  void add(uint64_t viewport, const Mat3x4<float>& previous, const Mat3x4<float>& current);
  // From the current view space into the previous one, for something at `place`. `camera` is how the camera moved, if
  // that is known. Empty if nothing is near.
  [[nodiscard]] std::optional<Affine> motion_at(uint64_t viewport, const Place& place, const Affine* camera);
  void clear() noexcept {
    m_spots.clear();
    m_parts.clear();
    m_motions.clear();
    m_decisions.clear();
  }

private:
  static constexpr uint32_t Unasked = UINT32_MAX;
  // Where the parts are, a few at a time. The searches look at all of them, and at little else. Nothing is near an
  // empty place.
  struct Spots {
    static constexpr size_t Count = 16;
    std::array<float, Count> x;
    std::array<float, Count> y{};
    std::array<float, Count> z{};
    std::array<float, Count> reachSquared{};
    std::array<uint64_t, Count> viewport{};

    Spots() noexcept { x.fill(std::numeric_limits<float>::infinity()); }
    [[nodiscard]] std::array<float, Count> squared_distances(const Place& from) const noexcept {
      std::array<float, Count> distances;
      for (size_t i = 0; i < Count; ++i) {
        const float wayX = x[i] - from[0];
        const float wayY = y[i] - from[1];
        const float wayZ = z[i] - from[2];
        distances[i] = wayX * wayX + wayY * wayY + wayZ * wayZ;
      }
      return distances;
    }
  };
  struct Part {
    Mat3x4<float> previous{};
    Mat3x4<float> current{};
    // How it moved, and what the parts around it decided, once that was asked for.
    uint32_t motion = Unasked;
    uint32_t decision = Unasked;
  };
  struct Decision {
    Affine camera;
    Affine motion;
  };
  // Null if its matrix cannot tell. Only until the next call.
  [[nodiscard]] const Affine* motion_of(Part& part);
  [[nodiscard]] Affine decide(size_t number, const Affine& camera);

  // In the order of the parts.
  std::vector<Spots> m_spots;
  std::vector<Part> m_parts;
  std::vector<std::optional<Affine>> m_motions;
  std::vector<Decision> m_decisions;
  std::vector<std::pair<float, uint32_t>> m_near;
};

// Whether the camera turned so far within one frame that hardly anything in the picture was in the previous one, as
// when a player looks behind. Judged by the far distance, where only the direction counts.
bool looks_elsewhere(const Mat4x4<float>& projection, const Affine& toPreviousView) noexcept;
} // namespace aurora::gx
