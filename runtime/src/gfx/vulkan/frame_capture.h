// WWHD_VK_FRAME_CAPTURE=<folder>: F12 writes everything one frame does to <folder>/<time>/, to find
// the pass behind a picture error: log.txt (draws, copies, clears), the render targets after each
// pass, the sampled textures, and for draws of few vertices their registers, vertex data, uniform
// blocks and shaders. The output derives from the game: the folder must be outside any repository.
// With WWHD_VK_FRAME_CAPTURE_ALL=1 it writes the targets and that data after every draw.
// Render thread only; every function does nothing while no capture is running.
#pragma once
#include <array>
#include <cstdint>

struct LatteFetchShader;

namespace gfxvk {
struct Surface;
namespace vk { struct Shader; }
namespace framecap {

void frame_boundary(bool requested);  // at each swap: ends a capture, starts one if requested
bool active();
void before_draw(const uint32_t* regs);  // writes the images the previous draws left pending
void texture(const char* stage, uint32_t unit, Surface* surface);
struct Draw {
    const uint32_t* regs;
    uint32_t prim, count, indexType, indexAddr, baseVertex, instances;
    const vk::Shader *vs, *ps, *gs;  // gs: null without a geometry shader
    const LatteFetchShader* fetch;
    const std::array<Surface*, 8>* colors;
    Surface* depth;
    float viewport[4];
    uint32_t scissor[4];
};
void draw(const Draw& draw);
void skipped(const char* reason, uint32_t prim, uint32_t count);
void event(const char* format, ...);  // a copy or a clear, before it happens

}  // namespace framecap
}  // namespace gfxvk
