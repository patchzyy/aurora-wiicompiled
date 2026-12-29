#pragma once

// How the camera and what is new in the picture moved between two frames, for frame interpolation, and where the
// surfaces of the current frame were in the previous one, for DLSS.

#include <aurora/math.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace aurora::gx {
// An affine transform, in the precision that its inverse needs far away from the origin.
struct Affine {
  std::array<std::array<double, 4>, 3> rows{};

  static Affine from(const Mat3x4<float>& matrix) noexcept;
  [[nodiscard]] Mat3x4<float> to_float() const noexcept;
  [[nodiscard]] std::optional<Affine> inverse() const noexcept;
  // This transform after `other`.
  [[nodiscard]] Affine after(const Affine& other) const noexcept;
};

// Finds out how the camera moved between two frames. The guest only gives us model-view matrices, but for everything
// that stands still in the world, previous * inverse(current) is the same transform, whatever its own placement is:
// from the current view space into the previous one. The transform that most of the geometry agrees on is the camera's.
class CameraMotionVote {
public:
  void add(const Mat3x4<float>& previous, const Mat3x4<float>& current, uint32_t vertices);
  [[nodiscard]] std::optional<Affine> decide() const noexcept;

private:
  struct Candidate {
    Affine motion;
    uint64_t vertices = 0;
  };
  std::vector<Candidate> m_candidates;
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
  void clear() noexcept { m_parts.clear(); }

private:
  struct Part {
    uint64_t viewport = 0;
    Mat3x4<float> previous{};
    Mat3x4<float> current{};
    // How much larger than usual it is drawn: a kart may have grown.
    float scale = 1.f;
    // What the parts around it decided, once it was asked for.
    std::optional<Affine> decided;
  };
  [[nodiscard]] Affine decide(const Part& part, const Affine& camera);

  std::vector<Part> m_parts;
  std::vector<std::pair<float, const Part*>> m_near;
};

// Whether the camera turned so far within one frame that hardly anything in the picture was in the previous one, as
// when a player looks behind. Judged by the far distance, where only the direction counts.
bool looks_elsewhere(const Mat4x4<float>& projection, const Affine& toPreviousView) noexcept;

// The previous pose to use for a draw found in both frames. A part that spins fast (a wheel turns further than it seems
// to within one frame) keeps its current rotation, or its surface would be sent far across the part.
Mat3x4<float> previous_pose(const Mat3x4<float>& previous, const Mat3x4<float>& current) noexcept;

// What the vertex shader needs to find a vertex in the previous picture: the rows of projection * pose that give clip
// x, y and w.
using MotionRows = std::array<float, 12>;
MotionRows motion_rows(const Mat4x4<float>& projection, const Mat3x4<float>& pose) noexcept;
// Rows that put every vertex far outside the previous picture, for surfaces without a past.
MotionRows motion_rows_without_past(const Mat4x4<float>& projection, const Mat3x4<float>& pose) noexcept;

// Matrices for vectors multiplied from the left, rows first, as NGX takes them.
using RowMatrix = std::array<float, 16>;
struct CameraMatrices {
  RowMatrix viewToClip{};
  RowMatrix clipToView{};
  RowMatrix clipToPreviousClip{};
  RowMatrix previousClipToClip{};
  float nearPlane = 1.f;
  float farPlane = 1.f;
  float fieldOfView = 1.f;
  float aspectRatio = 1.f;
};
// From GX projections as the shader gets them (depth 1 at the near plane and 0 far away). `toPreviousView` leads from
// the current view space to the previous one. Empty if a projection cannot be inverted.
std::optional<CameraMatrices> camera_matrices(const Mat4x4<float>& projection, const Mat4x4<float>& previousProjection,
                                              const Affine& toPreviousView) noexcept;
} // namespace aurora::gx
