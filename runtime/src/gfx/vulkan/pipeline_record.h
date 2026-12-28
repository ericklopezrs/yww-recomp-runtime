// WWHD_PIPELINE_RECORD=<folder>: the real state behind every pipeline of a run, so that
// runtime/tools/shader_coverage.cpp can tell how much of it could have been prepared from the game
// files. The records hold shaders translated from the game: the folder must be outside any
// repository (one inside a git checkout is refused). No renderer or Vulkan types here.
//
//   <folder>/shaders/{vs,ps}-<key>.rec  registers and GLSL of each translated shader
//   <folder>/pipelines.txt              one line per pipeline created (appended; repeats are normal)
//   <folder>/times.txt                  when each .gfa was opened and each pipeline first needed:
//       s <unix seconds>                        a run starts; the times below count from it
//       f <ms> <stalled ms> <guest path>        a .gfa opened
//       n <ms> <stalled ms> <vs> <ps>           a draw asked for this pair of shaders for the first time
//       p <ms> <stalled ms> <pipeline line>     a pipeline created
//   <stalled ms> is how long the render thread had waited for compiles by then.
#pragma once
#include <array>
#include <cstdint>
#include <string>

namespace gfxvk::precord {

constexpr uint32_t kContextBase = 0xA000, kContextWords = 0x400, kTexWords = 18 * 7;

struct ShaderRecord {
    bool vertex = false;
    uint64_t programHash = 0;  // hash of the microcode bytes, as the shader keys use it
    uint32_t programSize = 0;
    uint32_t primitive = 0;    // VGT_PRIMITIVE_TYPE (not a context register)
    std::array<uint32_t, kContextWords> context{};
    std::array<uint32_t, kTexWords> textures{};  // SQ_TEX_RESOURCE words of the stage's 18 units
    std::string glsl;
};

struct PipelineRecord {
    uint64_t vs = 0, ps = 0;  // shader keys; ps is 0 when rasterization is discarded (stream-out)
    uint32_t topology = 0, cull = 0, frontFace = 0, depthClamp = 0, depthBias = 0;
    uint32_t depthTest = 0, depthWrite = 0, depthFunc = 0, stencilTest = 0, depthFormat = 0;
    uint32_t logicOpEnable = 0, logicOp = 0, colorCount = 0;
    std::array<uint32_t, 8> format{}, writeMask{}, blendEnable{};
    std::array<uint32_t, 8> blendFactors{};  // src, dst, op (color then alpha), 5 bits each
    std::array<uint32_t, 16> stride{};
    uint32_t strideCount = 0;
};

std::string format_line(const PipelineRecord& record);
bool parse_line(const std::string& line, PipelineRecord& record);
bool read_shader(const std::string& path, ShaderRecord& record);

// The writers do nothing unless enabled(); errors are logged once and never fatal. Render thread only.
bool enabled();
void write_shader(uint64_t key, const ShaderRecord& record);
void write_pipeline(const PipelineRecord& record);
void note_file(const std::string& guestPath);    // any thread; ignores what is not a .gfa
void note_pair(uint64_t vs, uint64_t ps);        // the first time only
void add_stall(uint64_t nanoseconds);            // any thread

}  // namespace gfxvk::precord
