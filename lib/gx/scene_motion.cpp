#include "scene_motion.hpp"

#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "scene_motion.cpp requires finite checks"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace aurora::gx {
namespace {
constexpr size_t MaxCandidates = 96;
// translation roundoff grows with the distance of the model from the camera
constexpr double RotationTolerance = 5e-4;
constexpr double RelativeTolerance = 1e-4;
constexpr double SmallestDeterminant = 1e-18;
// measure neighborhoods and agreement as fractions of view depth
constexpr float Nearby = 1.f / 3.f;
constexpr size_t MostAsked = 24;
constexpr double Agreement = 0.005;
constexpr float LargestScale = 2.f;
// A part that turned further than this (10 degrees) against the camera, and that hardly any other one agrees with,
// turned by itself.
constexpr double OwnTurnCosine = 0.985;
constexpr uint32_t FewParts = 2;

const Vec4<float>& row(const Mat3x4<float>& matrix, size_t index) noexcept {
  return index == 0 ? matrix.m0 : index == 1 ? matrix.m1 : matrix.m2;
}

bool similar(const Affine& a, const Affine& b, double translationTolerance) noexcept {
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      if (!(std::abs(a.rows[r][c] - b.rows[r][c]) <= RotationTolerance)) {
        return false;
      }
    }
    if (!(std::abs(a.rows[r][3] - b.rows[r][3]) <= translationTolerance)) {
      return false;
    }
  }
  return true;
}

bool finite(const Affine& matrix) noexcept {
  bool all = true;
  for (const auto& r : matrix.rows) {
    for (const double value : r) {
      all &= std::isfinite(value);
    }
  }
  return all;
}

bool finite(const Mat3x4<float>& matrix) noexcept {
  bool all = true;
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      all &= std::isfinite(row(matrix, r)[c]);
    }
  }
  return all;
}

PartsAround::Place place_of(const Mat3x4<float>& pose) noexcept { return {pose.m0.w(), pose.m1.w(), pose.m2.w()}; }

float largest_scale(const Mat3x4<float>& pose) noexcept {
  float squared = 0.f;
  for (size_t c = 0; c < 3; ++c) {
    squared = std::max(squared, pose.m0[c] * pose.m0[c] + pose.m1[c] * pose.m1[c] + pose.m2[c] * pose.m2[c]);
  }
  return std::sqrt(squared);
}

// Whether a movement would have had what is at `now` within `limit` of `before`.
bool leads_back(const Affine& motion, const PartsAround::Place& now, const PartsAround::Place& before,
                double limit) noexcept {
  // Too far along one axis is too far. The margin is a lot more than the length below can be rounded by.
  const double tooFar = limit * 1.000001;
  std::array<double, 3> way{};
  for (size_t r = 0; r < 3; ++r) {
    const auto& m = motion.rows[r];
    way[r] = m[0] * now[0] + m[1] * now[1] + m[2] * now[2] + m[3] - before[r];
    if (std::abs(way[r]) > tooFar) {
      return false;
    }
  }
  return std::sqrt(way[0] * way[0] + way[1] * way[1] + way[2] * way[2]) <= limit;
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
  // the squares of floats fit a double, so this needs no std::hypot
  const double x = pose.m0.w();
  const double y = pose.m1.w();
  const double z = pose.m2.w();
  return std::sqrt(x * x + y * y + z * z);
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

std::optional<CameraMotionVote::Motion> CameraMotionVote::between(const Mat3x4<float>& previous,
                                                                  const Mat3x4<float>& current) noexcept {
  const double distance = std::max(distance_from_camera(previous), distance_from_camera(current));
  if (!(distance > 0.) || !std::isfinite(distance)) {
    return std::nullopt;
  }
  const auto inverse = Affine::from(current).inverse();
  if (!inverse) {
    return std::nullopt;
  }
  const Motion motion{.toPrevious = Affine::from(previous).after(*inverse), .distance = distance};
  return finite(motion.toPrevious) ? std::optional{motion} : std::nullopt;
}

void CameraMotionVote::add(const Mat3x4<float>& previous, const Mat3x4<float>& current, uint32_t vertices,
                           Known* known) {
  const double depth = std::abs(previous.m2.w());
  if (m_lastCandidate != NoCandidate && same_bits(current, m_lastCurrent) && same_bits(previous, m_lastPrevious)) {
    auto& candidate = m_candidates[m_lastCandidate];
    candidate.vertices += vertices;
    candidate.totalDepth += depth;
    ++candidate.votes;
    return;
  }
  Known found;
  if (known == nullptr) {
    known = &found;
  }
  if (!known->asked) {
    known->motion = between(previous, current);
    known->asked = true;
  }
  if (!known->motion) {
    return;
  }
  const auto& [motion, distance] = *known->motion;
  const auto remember = [&](size_t candidate) {
    m_lastPrevious = previous;
    m_lastCurrent = current;
    m_lastCandidate = candidate;
  };
  const double tolerated = RelativeTolerance * distance;
  for (size_t first = 0; first < m_candidates.size(); first += Steps::Count) {
    const auto& steps = m_steps[first / Steps::Count];
    unsigned close = 0;
    for (size_t i = 0; i < Steps::Count; ++i) {
      close |= std::abs(steps.x[i] - motion.rows[0][3]) <= std::max(tolerated, steps.tolerated[i]) ? 1u : 0u;
    }
    if (close == 0) {
      continue;
    }
    for (size_t i = first; i < std::min(first + Steps::Count, m_candidates.size()); ++i) {
      auto& candidate = m_candidates[i];
      const double tolerance = RelativeTolerance * std::max(distance, candidate.distance);
      // a camera-centered sky must not lend its votes to a stationary object
      if (std::min(distance, candidate.distance) > tolerance &&
          std::abs(candidate.motion.rows[0][3] - motion.rows[0][3]) <= tolerance &&
          similar(candidate.motion, motion, tolerance)) {
        candidate.vertices += vertices;
        candidate.totalDepth += depth;
        ++candidate.votes;
        remember(i);
        return;
      }
    }
  }
  if (m_candidates.size() < MaxCandidates) {
    remember(m_candidates.size());
    m_candidates.reserve(MaxCandidates);
    const size_t slot = m_candidates.size() % Steps::Count;
    if (slot == 0) {
      m_steps.reserve(MaxCandidates / Steps::Count);
      m_steps.emplace_back();
    }
    m_steps.back().x[slot] = motion.rows[0][3];
    m_steps.back().tolerated[slot] = tolerated;
    m_candidates.push_back({.motion = motion, .distance = distance, .totalDepth = depth, .vertices = vertices});
  }
}

std::optional<Affine> CameraMotionVote::decide(uint32_t minimumVotes, Support* support) const noexcept {
  double farthest = 0.;
  for (const auto& candidate : m_candidates) {
    if (candidate.votes >= minimumVotes) farthest = std::max(farthest, candidate.distance);
  }
  const Candidate* winner = nullptr;
  for (const auto& candidate : m_candidates) {
    if (candidate.votes < minimumVotes || candidate.distance <= RelativeTolerance * farthest) continue;
    if (!winner || candidate.vertices > winner->vertices) winner = &candidate;
  }
  if (support) *support = winner ? Support{winner->totalDepth / winner->votes, winner->votes} : Support{};
  return winner ? std::optional{winner->motion} : std::nullopt;
}

void PartsAround::add(uint64_t viewport, const Mat3x4<float>& previous, const Mat3x4<float>& current) {
  if (!(previous.m2.w() < 0.f && current.m2.w() < 0.f)) return;
  if (!m_parts.empty()) {
    const auto& last = m_parts.back();
    if (m_spots.back().viewport[(m_parts.size() - 1) % Spots::Count] == viewport &&
        same_bits(last.current, current) && same_bits(last.previous, previous)) {
      return;
    }
  }
  const float scale = largest_scale(current);
  if (std::isfinite(scale) && finite(previous) && finite(current)) {
    const float reach = -current.m2.w() * Nearby * std::clamp(scale, 1.f, LargestScale);
    const size_t slot = m_parts.size() % Spots::Count;
    if (slot == 0) {
      m_spots.emplace_back();
    }
    auto& spots = m_spots.back();
    spots.x[slot] = current.m0.w();
    spots.y[slot] = current.m1.w();
    spots.z[slot] = current.m2.w();
    spots.reachSquared[slot] = reach * reach;
    spots.viewport[slot] = viewport;
    m_parts.push_back({.previous = previous, .current = current});
  }
}

std::optional<Affine> PartsAround::motion_at(uint64_t viewport, const Place& place, const Affine* camera) {
  size_t nearest = m_parts.size();
  float shortest = std::numeric_limits<float>::max();
  for (size_t block = 0; block < m_spots.size(); ++block) {
    const auto& spots = m_spots[block];
    const auto distances = spots.squared_distances(place);
    unsigned close = 0;
    for (size_t i = 0; i < Spots::Count; ++i) {
      close |= (distances[i] < shortest ? 1u : 0u) & (distances[i] < spots.reachSquared[i] ? 1u : 0u);
    }
    for (size_t i = 0; close != 0 && i < Spots::Count; ++i) {
      if (distances[i] < shortest && distances[i] < spots.reachSquared[i] && spots.viewport[i] == viewport) {
        shortest = distances[i];
        nearest = block * Spots::Count + i;
      }
    }
  }
  if (nearest == m_parts.size()) {
    return std::nullopt;
  }
  constexpr Affine Still{{{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}};
  const auto& view = camera != nullptr ? *camera : Still;
  auto& decision = m_parts[nearest].decision;
  if (decision == Unasked) {
    const auto motion = decide(nearest, view);
    decision = static_cast<uint32_t>(m_decisions.size());
    m_decisions.push_back({.camera = view, .motion = motion});
  } else if (m_decisions[decision].camera.rows != view.rows) {
    m_decisions[decision] = {.camera = view, .motion = decide(nearest, view)};
  }
  return m_decisions[decision].motion;
}

const Affine* PartsAround::motion_of(Part& part) {
  if (part.motion == Unasked) {
    part.motion = static_cast<uint32_t>(m_motions.size());
    auto& motion = m_motions.emplace_back();
    if (const auto inverse = Affine::from(part.current).inverse()) {
      motion = Affine::from(part.previous).after(*inverse);
      if (!finite(*motion)) motion.reset();
    }
  }
  const auto& motion = m_motions[part.motion];
  return motion ? &*motion : nullptr;
}

Affine PartsAround::decide(size_t number, const Affine& camera) {
  const auto now = place_of(m_parts[number].current);
  const auto before = place_of(m_parts[number].previous);
  const float reachSquared = m_spots[number / Spots::Count].reachSquared[number % Spots::Count];
  const uint64_t viewport = m_spots[number / Spots::Count].viewport[number % Spots::Count];
  m_near.clear();
  for (size_t block = 0; block < m_spots.size(); ++block) {
    const auto& spots = m_spots[block];
    const auto distances = spots.squared_distances(now);
    unsigned close = 0;
    for (size_t i = 0; i < Spots::Count; ++i) {
      close |= distances[i] < reachSquared ? 1u : 0u;
    }
    for (size_t i = 0; close != 0 && i < Spots::Count; ++i) {
      if (distances[i] < reachSquared && spots.viewport[i] == viewport) {
        m_near.emplace_back(distances[i], static_cast<uint32_t>(block * Spots::Count + i));
      }
    }
  }
  if (m_near.size() > MostAsked) {
    std::ranges::nth_element(m_near, m_near.begin() + MostAsked, {}, &std::pair<float, uint32_t>::first);
    m_near.resize(MostAsked);
  }
  std::array<std::pair<Place, Place>, MostAsked> ways;
  for (size_t i = 0; i < m_near.size(); ++i) {
    const auto& part = m_parts[m_near[i].second];
    ways[i] = {place_of(part.current), place_of(part.previous)};
  }
  // Where the part was is certain. How what is around it turned is what the others have to agree on.
  const double agreement = Agreement * -before[2];
  std::optional<Affine> best;
  uint32_t most = 0;
  double calmest = -1.0;
  for (const auto& [distance, candidate] : m_near) {
    const Affine* const motion = motion_of(m_parts[candidate]);
    if (motion == nullptr || !leads_back(*motion, now, before, agreement)) {
      continue;
    }
    const double calm = turn_between(*motion, camera);
    // So many have to agree for it to be the best one. It is not worth asking more once that is out of reach.
    const uint32_t needed = calm > calmest ? most : most + 1;
    uint32_t agreeing = 0;
    for (size_t i = 0; i < m_near.size() && agreeing + (m_near.size() - i) >= needed; ++i) {
      agreeing += leads_back(*motion, ways[i].first, ways[i].second, agreement);
    }
    if (agreeing >= needed) {
      best = *motion;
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
} // namespace aurora::gx
