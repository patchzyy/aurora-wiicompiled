#ifndef AURORA_GFX_H
#define AURORA_GFX_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

extern "C" {
#else
#include "stddef.h"
#include "stdint.h"
#endif

#if !defined(NDEBUG) && !defined(AURORA_GFX_DEBUG_GROUPS)
#define AURORA_GFX_DEBUG_GROUPS
#endif

void push_debug_group(const char* label);
void pop_debug_group();

typedef struct {
  uint32_t queuedPipelines;
  uint32_t createdPipelines;
  uint32_t drawCallCount;
  uint32_t mergedDrawCallCount;
  uint32_t lastVertSize;
  uint32_t lastUniformSize;
  uint32_t lastIndexSize;
  uint32_t lastStorageSize;
  uint32_t lastTextureUploadSize;
  uint32_t presentedFrameCount;
  uint32_t interpolatedFrameCount;
} AuroraStats;

typedef struct {
  uint64_t totalPresentCount;
  uint32_t sampleCount;
  double framesPerSecond;
  double averageFrameTimeMs;
  double p95FrameTimeMs;
  double jitterMs;
  // framesPerSecond with duplicated presentation slots scaled out: the rate of frames that
  // carried new motion.
  double effectiveFramesPerSecond;
} AuroraPresentTiming;

typedef struct {
  // steady_clock time of the present, in nanoseconds.
  uint64_t presentedAtNanos;
  // Time since the previous present.
  float intervalMs;
  // How long acquiring and presenting the surface blocked (display queue full or GPU behind).
  float waitMs;
  // Present time minus the latest time it was meant for (0 when it had none); positive means late.
  float lateMs;
  // That latest time minus the time all its GPU work was submitted; negative means it was ready too late.
  float slackMs;
  // How far past the time it was held back until the pacing wait woke up.
  float wakeLateMs;
  // One of a frame's pictures before its last, which is the frame itself.
  uint8_t interpolated;
  uint8_t duplicated;
  // Of waitMs, how long acquiring the surface texture blocked.
  float acquireMs;
  // When the Present call was made (steady clock, 0 if unknown).
  uint64_t presentCallNanos;
  // When acquiring the surface texture started (steady clock, 0 if unknown).
  uint64_t acquireStartNanos;
  // When the image should be seen (0 if unpaced).
  uint64_t contentNanos;
} AuroraPresentSample;

const AuroraStats* aurora_get_stats();
float aurora_get_fps();
void aurora_get_present_timing(AuroraPresentTiming* timing);
// Copies up to `capacity` of the most recent presents, oldest first; returns how many were copied.
uint32_t aurora_get_present_history(AuroraPresentSample* samples, uint32_t capacity);
// Pictures of the interpolation that were left out since startup.
uint64_t aurora_get_skipped_interpolation_slots();
// Of those, the ones left out because the display's queue was full, and those that were too late.
uint64_t aurora_get_admit_refused_interpolation_slots();
uint64_t aurora_get_late_interpolation_slots();
// A vblank time (may lie ahead) and the refresh period of the window's display, steady clock ns, as
// reported right now. False where there is no report.
bool aurora_get_display_vblank(uint64_t* vblankNanos, uint64_t* periodNanos);

// Interpolation health: the per-frame fields describe the last frame, the counters accumulate
// since it was configured.
typedef struct {
  // As set.
  uint32_t targetFps;
  // Pictures planned for the last frame.
  uint32_t pictures;
  uint32_t candidates;
  uint32_t matchable;
  uint32_t matches;
  // Matched transforms the motion gate rejected; their draws repeat the end pose in every picture.
  uint32_t frozen;
  // Of those: moved past the teleport distance even after removing camera rotation, or turned with
  // the whole view. The rest had malformed matrices (non-finite, or collapsed to a point).
  uint32_t frozenMoved;
  uint32_t frozenTurned;
  // Matched transforms interpolated along the camera-rotation arc.
  uint32_t rotationCompensated;
  // Parts that turned more than 90 degrees, like wheels at speed, and are shown turning.
  uint32_t spinning;
  // Draws whose textures, lights or colours change between the frames.
  uint32_t changed;
  // 2D draws that move.
  uint32_t flat;
  // Draws found again by where their matrix is in memory.
  uint32_t placed;
  // Draws without a predecessor, moved along with what is next to them or with the camera.
  uint32_t carried;
  // Quads of objects, that is particles, that move from where they were, and those that are new.
  uint32_t particles;
  uint32_t newParticles;
  uint64_t framesSealed;
  uint64_t framesLowMatch;
  // Frames the guest completed late.
  uint64_t framesLate;
  // Views whose camera was put elsewhere.
  uint64_t cuts;
} AuroraFrameInterpolationDiagnostics;

void aurora_get_frame_interpolation_diagnostics(AuroraFrameInterpolationDiagnostics* diagnostics);

// Shows pictures between consecutive 60 Hz logical frames, with their transforms blended for the moment each one is
// seen. `targetFps` is 0 (off), AURORA_INTERPOLATION_DISPLAY_RATE or the wanted rate from 61 to 1000. Guest simulation
// and VI timing are unchanged.
#define AURORA_INTERPOLATION_DISPLAY_RATE 1
void aurora_set_frame_interpolation_fps(uint32_t targetFps);
uint32_t aurora_get_frame_interpolation_fps();
// Shows everything where it is about to be, by this part of a step from one frame to the next, up to a whole one. The
// pictures come that much closer to what the game is doing, but things that suddenly change their direction overshoot.
void aurora_set_frame_interpolation_ahead(float steps);
// Pictures per second this gives at the moment, 0 while the frames are shown as they are.
uint32_t aurora_get_interpolated_picture_rate();
typedef struct {
  // From the completion of a frame until it is shown, on average.
  float delayMs;
  // What that has to allow for: preparing a frame's first picture, and the graphics card's work for a picture.
  float preparationMs;
  float pictureWorkMs;
  // How often the playback had to wait for the game, since the start.
  uint64_t stalls;
  // At every how many refreshes there is a picture: usually 1, more while the computer can't keep up, 0 while none are
  // made.
  uint32_t stride;
} AuroraPictureTiming;
void aurora_get_picture_timing(AuroraPictureTiming* timing);

// NVIDIA DLSS, with Direct3D 12 and a GeForce RTX card. NVIDIA's libraries are no part of this project: they are used
// when they lie in AuroraConfig::dlssPath or next to the program (nvngx_dlss.dll for Super Resolution, nvngx_dlssg.dll
// for Frame Generation).
typedef enum {
  AURORA_DLSS_OFF,
  // Renders at the size of the picture in the window and only replaces the anti-aliasing.
  AURORA_DLSS_DLAA,
  // These render fewer pixels: 1/1.5, 0.58, 1/2 and 1/3 of the picture's width and height.
  AURORA_DLSS_QUALITY,
  AURORA_DLSS_BALANCED,
  AURORA_DLSS_PERFORMANCE,
  AURORA_DLSS_ULTRA_PERFORMANCE,
} AuroraDlssMode;

typedef enum {
  AURORA_DLSS_STATUS_OFF,
  AURORA_DLSS_STATUS_ACTIVE,
  // On, but the current picture has no 3D scene, or for generated frames the display is too slow to show them
  // (aurora_display_shows_interpolation).
  AURORA_DLSS_STATUS_WAITING,
  // Shaders for it are being compiled (see aurora_get_queued_pipeline_count).
  AURORA_DLSS_STATUS_PREPARING,
  AURORA_DLSS_STATUS_LIBRARY_MISSING,
  AURORA_DLSS_STATUS_DRIVER_TOO_OLD,
  // Frame Generation needs "Hardware-accelerated GPU scheduling", which is off in Windows' graphics settings.
  AURORA_DLSS_STATUS_GPU_SCHEDULING_OFF,
  AURORA_DLSS_STATUS_UNSUPPORTED,
  AURORA_DLSS_STATUS_ERROR,
} AuroraDlssStatus;

typedef struct {
  AuroraDlssStatus superResolution;
  AuroraDlssStatus frameGeneration;
  // Size of the visible picture as rendered, and as DLSS rebuilds it.
  uint32_t renderWidth;
  uint32_t renderHeight;
  uint32_t outputWidth;
  uint32_t outputHeight;
  // Pictures generated between two rendered ones, and as many as the card can make (0 until DLSS has been started).
  uint32_t generatedFrames;
  uint32_t maxGeneratedFrames;
} AuroraDlssInfo;

// Whether there is an NVIDIA card in use on Direct3D 12, so that DLSS can be offered.
bool aurora_dlss_possible();
// The same, and at least one of NVIDIA's libraries is there.
bool aurora_dlss_installed();
// Take effect with the next frame. With Super Resolution the picture is always as large as in the window.
void aurora_set_dlss_mode(AuroraDlssMode mode);
AuroraDlssMode aurora_get_dlss_mode();
// Pictures DLSS generates between two rendered ones: 0 (off) to 5. Takes the place of transform interpolation.
void aurora_set_dlss_generated_frames(uint32_t count);
uint32_t aurora_get_dlss_generated_frames();
// The same, but 0 as soon as it is known that there will be none, because the card, the driver or a library is missing.
uint32_t aurora_get_dlss_expected_generated_frames();
void aurora_get_dlss_info(AuroraDlssInfo* info);
// Describes the game's frames, which DLSS has to know. `depthStart` is the viewport depth at which the 3D scene starts:
// what is drawn in front of it lies over the scene in 2D and keeps its full size. `unitsPerMeter` is the scale of the
// game's world.
void aurora_set_scene_layout(float depthStart, float unitsPerMeter);
// Whether the process has to end without running the exit code of its libraries (TerminateProcess on Windows): once
// NVIDIA's are loaded, theirs can fault after the program's own threads have been ended.
bool aurora_exit_needs_termination();

// When enabled, draws whose pipeline is still compiling are skipped instead of stalling.
void aurora_set_skip_unready_pipelines(bool enabled);
bool aurora_get_skip_unready_pipelines();
uint32_t aurora_get_queued_pipeline_count();

// Controls whether display copies bypass the vertical copy filter.
void aurora_set_disable_copy_filter(bool disabled);
bool aurora_get_disable_copy_filter();

// Guest-RAM write tracking. `generation` changes whenever guest RAM covering a host range was
// written (or returns AURORA_GUEST_WRITE_UNTRACKED); `notify` reports writes aurora made itself.
#define AURORA_GUEST_WRITE_UNTRACKED UINT64_MAX
typedef uint64_t (*AuroraGuestWriteGenerationCallback)(const void* hostPtr, size_t size);
typedef void (*AuroraGuestWriteNotifyCallback)(const void* hostPtr, size_t size);
void aurora_set_guest_write_hooks(AuroraGuestWriteGenerationCallback generation,
                                  AuroraGuestWriteNotifyCallback notify);

void aurora_enable_vsync(bool enabled);

#ifdef __cplusplus
}
#endif

#endif
