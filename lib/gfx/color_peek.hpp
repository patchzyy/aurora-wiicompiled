#pragma once
#include "types.hpp"

namespace aurora::gfx::color_peek {
void initialize();
void shutdown();
bool is_idle();
uint32_t publish_immediate();
bool queue(const wgpu::Texture& texture, const wgpu::TextureView& depthView, uint32_t msaaSamples,
	uint16_t token, void (*callback)(uint16_t), bool immediate);
// asks for the picture of a coming frame, for reads outside of a draw sync
void request_snapshot();
bool claim_snapshot();
bool read(uint16_t x, uint16_t y, uint8_t* rgba);
bool read_depth(uint16_t x, uint16_t y, uint32_t& depth);
}
