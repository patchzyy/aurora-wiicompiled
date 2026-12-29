#pragma once

#include "frame_packet.hpp"

namespace aurora::gfx {

bool bind_pipeline(PipelineRef ref, const wgpu::RenderPassEncoder& pass);
void bind_pipeline(const wgpu::RenderPipeline& pipeline, const wgpu::RenderPassEncoder& pass);

namespace detail {
void encode_op(wgpu::CommandEncoder& encoder, FramePacket& frame, const FrameOp& op);
void encode_texture_uploads(wgpu::CommandEncoder& cmd, const FrameOp& op);
// `weight` is the point in time between the previous frame (0) and this one (1) that the repetition shows.
void encode_replay_op(wgpu::CommandEncoder& cmd, FramePacket& frame, const FrameOp& op, float weight);
}

} // namespace aurora::gfx
