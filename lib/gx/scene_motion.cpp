#include "scene_motion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace aurora::gx {
namespace {
constexpr size_t MaxCandidates = 96;
// Static geometry agrees up to rounding: in the entries of the rotation, and in guest units of the translation.
constexpr double RotationTolerance = 5e-4;
constexpr double TranslationTolerance = 0.5;
// A sky that moves along with the camera shows its rotation, but not its movement.
constexpr double CameraCentered = 1.0;
constexpr double SmallestDeterminant = 1e-18;
// Cosine of the turn within one frame from which on a part counts as spinning (60 degrees).
constexpr float SpinningCosine = 0.5f;
// How far something new may be from the parts that it moves with, how many of them are asked, and how well a movement
// has to explain where they were. In guest units, for a part of the usual size.
constexpr float Nearby = 250.f;
constexpr size_t MostAsked = 24;
constexpr double Agreement = 3.0;
constexpr float LargestScale = 4.f;
// A part that turned further than this (10 degrees) against the camera, and that hardly any other one agrees with,
// turned by itself.
constexpr double OwnTurnCosine = 0.985;
constexpr uint32_t FewParts = 2;

using Matrix4 = std::array<std::array<double, 4>, 4>;

const Vec4<float>& row(const Mat3x4<float>& matrix, size_t index) noexcept {
  return index == 0 ? matrix.m0 : index == 1 ? matrix.m1 : matrix.m2;
}

bool similar(const Affine& a, const Affine& b) noexcept {
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      if (!(std::abs(a.rows[r][c] - b.rows[r][c]) <= RotationTolerance)) {
        return false;
      }
    }
    if (!(std::abs(a.rows[r][3] - b.rows[r][3]) <= TranslationTolerance)) {
      return false;
    }
  }
  return true;
}

bool finite(const Affine& matrix) noexcept {
  return std::ranges::all_of(
      matrix.rows, [](const auto& r) { return std::ranges::all_of(r, [](double v) { return std::isfinite(v); }); });
}

PartsAround::Place place_of(const Mat3x4<float>& pose) noexcept { return {pose.m0.w(), pose.m1.w(), pose.m2.w()}; }

float squared_distance(const PartsAround::Place& a, const PartsAround::Place& b) noexcept {
  const std::array<float, 3> way{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  return way[0] * way[0] + way[1] * way[1] + way[2] * way[2];
}

float largest_scale(const Mat3x4<float>& pose) noexcept {
  float squared = 0.f;
  for (size_t c = 0; c < 3; ++c) {
    squared = std::max(squared, pose.m0[c] * pose.m0[c] + pose.m1[c] * pose.m1[c] + pose.m2[c] * pose.m2[c]);
  }
  return std::sqrt(squared);
}

// How far from `before` a movement would have had what is at `now`.
double distance_after(const Affine& motion, const PartsAround::Place& now, const PartsAround::Place& before) noexcept {
  std::array<double, 3> way{};
  for (size_t r = 0; r < 3; ++r) {
    const auto& m = motion.rows[r];
    way[r] = m[0] * now[0] + m[1] * now[1] + m[2] * now[2] + m[3] - before[r];
  }
  return std::hypot(way[0], way[1], way[2]);
}

// Cosine of the angle between the rotations of two movements.
double turn_between(const Affine& a, const Affine& b) noexcept {
  double dot = 0.0;
  double lengthA = 0.0;
  double lengthB = 0.0;
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      dot += a.rows[r][c] * b.rows[r][c];
      lengthA += a.rows[r][c] * a.rows[r][c];
      lengthB += b.rows[r][c] * b.rows[r][c];
    }
  }
  const double length = std::sqrt(lengthA * lengthB);
  return length > 0.0 ? (3.0 * dot / length - 1.0) * 0.5 : 1.0;
}

double distance_from_camera(const Mat3x4<float>& pose) noexcept {
  return std::hypot(static_cast<double>(pose.m0.w()), static_cast<double>(pose.m1.w()),
                    static_cast<double>(pose.m2.w()));
}

Matrix4 to_matrix(const Mat4x4<float>& m) noexcept {
  Matrix4 out{};
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      out[r][c] = m[r][c];
    }
  }
  return out;
}

Matrix4 to_matrix(const Affine& a) noexcept {
  Matrix4 out{};
  std::ranges::copy(a.rows, out.begin());
  out[3][3] = 1.0;
  return out;
}

Matrix4 multiply(const Matrix4& a, const Matrix4& b) noexcept {
  Matrix4 out{};
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      for (size_t k = 0; k < 4; ++k) {
        out[r][c] += a[r][k] * b[k][c];
      }
    }
  }
  return out;
}

std::optional<Matrix4> invert(Matrix4 m) noexcept {
  Matrix4 inverse{};
  for (size_t i = 0; i < 4; ++i) {
    inverse[i][i] = 1.0;
  }
  for (size_t column = 0; column < 4; ++column) {
    size_t pivot = column;
    for (size_t r = column + 1; r < 4; ++r) {
      if (std::abs(m[r][column]) > std::abs(m[pivot][column])) {
        pivot = r;
      }
    }
    if (!(std::abs(m[pivot][column]) > 1e-12)) {
      return std::nullopt;
    }
    std::swap(m[pivot], m[column]);
    std::swap(inverse[pivot], inverse[column]);
    const double scale = 1.0 / m[column][column];
    for (size_t c = 0; c < 4; ++c) {
      m[column][c] *= scale;
      inverse[column][c] *= scale;
    }
    for (size_t r = 0; r < 4; ++r) {
      if (r == column) {
        continue;
      }
      const double factor = m[r][column];
      for (size_t c = 0; c < 4; ++c) {
        m[r][c] -= factor * m[column][c];
        inverse[r][c] -= factor * inverse[column][c];
      }
    }
  }
  return inverse;
}

// Ours multiply vectors from the right, NGX's from the left: the same transform, transposed.
RowMatrix for_row_vectors(const Matrix4& m) noexcept {
  RowMatrix out{};
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      out[r * 4 + c] = static_cast<float>(m[c][r]);
    }
  }
  return out;
}
} // namespace

Affine Affine::from(const Mat3x4<float>& matrix) noexcept {
  Affine out;
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      out.rows[r][c] = row(matrix, r)[c];
    }
  }
  return out;
}

Mat3x4<float> Affine::to_float() const noexcept {
  const auto converted = [this](size_t r) {
    return Vec4<float>{static_cast<float>(rows[r][0]), static_cast<float>(rows[r][1]), static_cast<float>(rows[r][2]),
                       static_cast<float>(rows[r][3])};
  };
  return {converted(0), converted(1), converted(2)};
}

std::optional<Affine> Affine::inverse() const noexcept {
  const auto& m = rows;
  const auto minor = [&m](size_t r0, size_t c0, size_t r1, size_t c1) {
    return m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
  };
  const double determinant = m[0][0] * minor(1, 1, 2, 2) - m[0][1] * minor(1, 0, 2, 2) + m[0][2] * minor(1, 0, 2, 1);
  if (!std::isfinite(determinant) || std::abs(determinant) < SmallestDeterminant) {
    return std::nullopt;
  }
  const double scale = 1.0 / determinant;
  Affine out;
  out.rows[0] = {minor(1, 1, 2, 2) * scale, -minor(0, 1, 2, 2) * scale, minor(0, 1, 1, 2) * scale, 0.0};
  out.rows[1] = {-minor(1, 0, 2, 2) * scale, minor(0, 0, 2, 2) * scale, -minor(0, 0, 1, 2) * scale, 0.0};
  out.rows[2] = {minor(1, 0, 2, 1) * scale, -minor(0, 0, 2, 1) * scale, minor(0, 0, 1, 1) * scale, 0.0};
  for (auto& r : out.rows) {
    r[3] = -(r[0] * m[0][3] + r[1] * m[1][3] + r[2] * m[2][3]);
  }
  return out;
}

Affine Affine::after(const Affine& other) const noexcept {
  Affine out;
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      out.rows[r][c] = rows[r][0] * other.rows[0][c] + rows[r][1] * other.rows[1][c] + rows[r][2] * other.rows[2][c] +
                       (c == 3 ? rows[r][3] : 0.0);
    }
  }
  return out;
}

void CameraMotionVote::add(const Mat3x4<float>& previous, const Mat3x4<float>& current, uint32_t vertices) {
  if (distance_from_camera(previous) < CameraCentered && distance_from_camera(current) < CameraCentered) {
    return;
  }
  const auto inverse = Affine::from(current).inverse();
  if (!inverse) {
    return;
  }
  const Affine motion = Affine::from(previous).after(*inverse);
  if (!finite(motion)) {
    return;
  }
  for (auto& candidate : m_candidates) {
    if (similar(candidate.motion, motion)) {
      candidate.vertices += vertices;
      return;
    }
  }
  if (m_candidates.size() < MaxCandidates) {
    m_candidates.push_back({.motion = motion, .vertices = vertices});
  }
}

std::optional<Affine> CameraMotionVote::decide() const noexcept {
  const auto winner = std::ranges::max_element(m_candidates, {}, &Candidate::vertices);
  return winner != m_candidates.end() ? std::optional{winner->motion} : std::nullopt;
}

void PartsAround::add(uint64_t viewport, const Mat3x4<float>& previous, const Mat3x4<float>& current) {
  if (!m_parts.empty()) {
    const auto& last = m_parts.back();
    if (last.viewport == viewport && std::memcmp(&last.current, &current, sizeof(current)) == 0 &&
        std::memcmp(&last.previous, &previous, sizeof(previous)) == 0) {
      return;
    }
  }
  const float scale = largest_scale(current);
  if (std::isfinite(scale)) {
    m_parts.push_back({.viewport = viewport,
                       .previous = previous,
                       .current = current,
                       .scale = std::clamp(scale, 1.f, LargestScale),
                       .decided = std::nullopt});
  }
}

std::optional<Affine> PartsAround::motion_at(uint64_t viewport, const Place& place, const Affine* camera) {
  Part* nearest = nullptr;
  float shortest = Nearby * Nearby;
  for (auto& part : m_parts) {
    const float distance = squared_distance(place_of(part.current), place) / (part.scale * part.scale);
    if (part.viewport == viewport && distance < shortest) {
      shortest = distance;
      nearest = &part;
    }
  }
  if (nearest == nullptr) {
    return std::nullopt;
  }
  if (!nearest->decided) {
    // Where nothing tells how the camera moved, as in the menus, it stands still.
    constexpr Affine Still{{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}};
    nearest->decided = decide(*nearest, camera != nullptr ? *camera : Still);
  }
  return nearest->decided;
}

Affine PartsAround::decide(const Part& part, const Affine& camera) {
  const auto now = place_of(part.current);
  const auto before = place_of(part.previous);
  const float reach = Nearby * part.scale;
  m_near.clear();
  for (const auto& other : m_parts) {
    const float distance = squared_distance(place_of(other.current), now);
    if (other.viewport == part.viewport && distance < reach * reach) {
      m_near.emplace_back(distance, &other);
    }
  }
  if (m_near.size() > MostAsked) {
    std::ranges::nth_element(m_near, m_near.begin() + MostAsked, {}, &std::pair<float, const Part*>::first);
    m_near.resize(MostAsked);
  }
  // Where the part was is certain. How what is around it turned is what the others have to agree on.
  const double agreement = Agreement * part.scale;
  std::optional<Affine> best;
  uint32_t most = 0;
  double calmest = -1.0;
  for (const auto& [distance, candidate] : m_near) {
    const auto inverse = Affine::from(candidate->current).inverse();
    if (!inverse) {
      continue;
    }
    const Affine motion = Affine::from(candidate->previous).after(*inverse);
    if (!finite(motion) || !(distance_after(motion, now, before) <= agreement)) {
      continue;
    }
    const auto agreeing = static_cast<uint32_t>(std::ranges::count_if(m_near, [&](const auto& entry) {
      const Part& other = *entry.second;
      return distance_after(motion, place_of(other.current), place_of(other.previous)) <= agreement;
    }));
    const double calm = turn_between(motion, camera);
    if (agreeing > most || (agreeing == most && calm > calmest)) {
      best = motion;
      most = agreeing;
      calmest = calm;
    }
  }
  if (best && (most > FewParts || calmest >= OwnTurnCosine)) {
    return *best;
  }
  // It went where the part did, and turned as everything does when the camera turns.
  Affine motion = camera;
  for (size_t r = 0; r < 3; ++r) {
    auto& m = motion.rows[r];
    m[3] = before[r] - (m[0] * now[0] + m[1] * now[1] + m[2] * now[2]);
  }
  return motion;
}

Mat3x4<float> previous_pose(const Mat3x4<float>& previous, const Mat3x4<float>& current) noexcept {
  // The trace of R_previous^T * R_current is 1 + 2 cos(angle); columns carry the scale.
  float trace = 0.f;
  for (size_t c = 0; c < 3; ++c) {
    float dot = 0.f;
    float previousLength = 0.f;
    float currentLength = 0.f;
    for (size_t r = 0; r < 3; ++r) {
      const float a = row(previous, r)[c];
      const float b = row(current, r)[c];
      dot += a * b;
      previousLength += a * a;
      currentLength += b * b;
    }
    const float length = std::sqrt(previousLength * currentLength);
    if (!(length > 0.f)) {
      return previous;
    }
    trace += dot / length;
  }
  if ((trace - 1.f) * 0.5f >= SpinningCosine) {
    return previous;
  }
  Mat3x4<float> pose = current;
  pose.m0.w() = previous.m0.w();
  pose.m1.w() = previous.m1.w();
  pose.m2.w() = previous.m2.w();
  return pose;
}

MotionRows motion_rows(const Mat4x4<float>& projection, const Mat3x4<float>& pose) noexcept {
  MotionRows out{};
  const std::array<size_t, 3> clipRows{0, 1, 3};
  for (size_t i = 0; i < clipRows.size(); ++i) {
    const auto& p = projection[clipRows[i]];
    for (size_t c = 0; c < 4; ++c) {
      out[i * 4 + c] = p[0] * pose.m0[c] + p[1] * pose.m1[c] + p[2] * pose.m2[c] + (c == 3 ? p[3] : 0.f);
    }
  }
  return out;
}

MotionRows motion_rows_without_past(const Mat4x4<float>& projection, const Mat3x4<float>& pose) noexcept {
  // In units of half the picture's size, so far to the lower right of it.
  constexpr float Outside = 16.f;
  MotionRows out = motion_rows(projection, pose);
  for (size_t c = 0; c < 4; ++c) {
    out[c] = Outside * out[8 + c];
    out[4 + c] = -Outside * out[8 + c];
  }
  return out;
}

bool looks_elsewhere(const Mat4x4<float>& projection, const Affine& toPreviousView) noexcept {
  // Mirror Mode turns the picture around with the projection's sign.
  const double width = std::abs(static_cast<double>(projection[0][0]));
  const double height = std::abs(static_cast<double>(projection[1][1]));
  constexpr int PerSide = 7;
  int seen = 0;
  for (int row = 0; row < PerSide; ++row) {
    for (int column = 0; column < PerSide; ++column) {
      // Middle of a cell of the picture, as a direction. The camera looks along -z.
      const double x = ((column * 2 + 1.0) / PerSide - 1.0) / width;
      const double y = ((row * 2 + 1.0) / PerSide - 1.0) / height;
      std::array<double, 3> before{};
      for (size_t r = 0; r < 3; ++r) {
        const auto& m = toPreviousView.rows[r];
        before[r] = m[0] * x + m[1] * y - m[2];
      }
      const double distance = -before[2];
      seen += distance > 0.0 && std::abs(before[0]) * width <= distance && std::abs(before[1]) * height <= distance;
    }
  }
  return seen * 5 < PerSide * PerSide;
}

std::optional<CameraMatrices> camera_matrices(const Mat4x4<float>& projection, const Mat4x4<float>& previousProjection,
                                              const Affine& toPreviousView) noexcept {
  const Matrix4 viewToClip = to_matrix(projection);
  const auto clipToView = invert(viewToClip);
  if (!clipToView) {
    return std::nullopt;
  }
  const Matrix4 toPreviousClip =
      multiply(multiply(to_matrix(previousProjection), to_matrix(toPreviousView)), *clipToView);
  const auto fromPreviousClip = invert(toPreviousClip);
  if (!fromPreviousClip) {
    return std::nullopt;
  }
  CameraMatrices out{
      .viewToClip = for_row_vectors(viewToClip),
      .clipToView = for_row_vectors(*clipToView),
      .clipToPreviousClip = for_row_vectors(toPreviousClip),
      .previousClipToClip = for_row_vectors(*fromPreviousClip),
  };
  // Depth is (a * z + b) / -z for a view depth of z < 0: 1 at the near plane and 0 at the far one.
  const double a = viewToClip[2][2];
  const double b = viewToClip[2][3];
  constexpr double Farthest = 1e7;
  out.nearPlane = static_cast<float>(b / (1.0 + a));
  out.farPlane = static_cast<float>(a > 0.0 ? std::min(b / a, Farthest) : Farthest);
  out.fieldOfView = static_cast<float>(2.0 * std::atan(1.0 / viewToClip[1][1]));
  out.aspectRatio = static_cast<float>(viewToClip[1][1] / viewToClip[0][0]);
  if (out.aspectRatio < 0.f) {
    // Mirror Mode turns the picture around in the projection. A camera as NGX describes it does not do that, so the
    // view space is mirrored instead: clip space, and all that leads through it, stays the same.
    out.aspectRatio = -out.aspectRatio;
    for (size_t i = 0; i < 4; ++i) {
      out.viewToClip[i] = -out.viewToClip[i];
      out.clipToView[i * 4] = -out.clipToView[i * 4];
    }
  }
  return out;
}
} // namespace aurora::gx
