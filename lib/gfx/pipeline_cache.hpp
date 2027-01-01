#pragma once

#include "types.hpp"

namespace aurora::gfx::clear {
struct PipelineConfig;
} // namespace aurora::gfx::clear

namespace aurora::gx {
struct PipelineConfig;
} // namespace aurora::gx

namespace aurora::rmlui {
struct PipelineConfig;
} // namespace aurora::rmlui

namespace aurora::gfx {

enum class ShaderType : uint8_t {
  Clear = 0,
  GX = 1,
  Rml = 2,
  GXUber = 3, // never persisted, the known GX configs imply them
};

struct CompiledPipeline {
  wgpu::RenderPipeline main;
  wgpu::RenderPipeline prepass;
  bool invertsDestination = false;

  [[nodiscard]] uint32_t pipeline_count() const {
    return static_cast<uint32_t>(static_cast<bool>(main)) + static_cast<uint32_t>(static_cast<bool>(prepass));
  }
};

void initialize_pipeline_cache();
void shutdown_pipeline_cache();
void begin_pipeline_frame();
void end_pipeline_frame();
void rebuild_pipeline_cache();
void snapshot_pipeline_stats(AuroraStats& stats) noexcept;

// queues the pipeline if it's new. without pipeline threads it is compiled before this returns.
PipelineRef find_pipeline(const gx::PipelineConfig& config, const RenderTargetLayout& layout);
PipelineRef find_pipeline(const clear::PipelineConfig& config, const RenderTargetLayout& layout);
PipelineRef find_pipeline(const rmlui::PipelineConfig& config);
// the ubershader pipeline that can stand in for `config`.
PipelineRef find_uber_pipeline(const gx::PipelineConfig& config, const RenderTargetLayout& layout);

bool is_pipeline_ready(PipelineRef ref);
// waits for the pipeline to compile. false if it failed.
bool get_pipeline(PipelineRef ref, CompiledPipeline& pipeline);
// prefers `ref`, else takes `standIn`, else waits for the first of them. returns the one it got, 0 if both failed.
PipelineRef get_pipeline(PipelineRef ref, PipelineRef standIn, CompiledPipeline& pipeline);

} // namespace aurora::gfx
