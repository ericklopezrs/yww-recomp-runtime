// WWHD_SHADER_TIMING=1: what each new shader and pipeline costs, one line per event and a sum per
// 120 frames. Parts: Latte program -> GLSL, GLSL -> SPIR-V (or the disk cache), shader modules and
// vkCreateGraphicsPipelines. All calls come from the render thread. Off: one flag test per miss.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "render_prof.h"
#include "runtime.h"

namespace gfxvk::stime {

inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("WWHD_SHADER_TIMING");
        return e && !std::strcmp(e, "1");
    }();
    return on;
}

// Wall and calling-thread CPU time. The two differ when the work waits or runs on another thread.
struct Stamp {
    uint64_t wall = 0, cpu = 0;
};
inline Stamp now() { return enabled() ? Stamp{rprof::now_ns(), rprof::thread_cpu_ns()} : Stamp{}; }
inline double wall_ms(const Stamp& a, const Stamp& b) { return double(b.wall - a.wall) / 1e6; }
inline double cpu_ms(const Stamp& a, const Stamp& b) { return double(b.cpu - a.cpu) / 1e6; }

struct Totals {
    unsigned translations = 0, compiles = 0, cached = 0, pipelines = 0;
    double glsl = 0, spirv = 0, modules = 0, create = 0, pipelineOther = 0;
};
inline Totals totals;  // since the last summary

// spirvSource: "compiled", "cached" (disk cache or an identical GLSL earlier) or "shared" (the whole
// translation equals an existing shader's, so there is nothing to compile)
inline void translation(uint64_t frame, bool vertex, uint32_t address, uint64_t key, const Stamp& start,
                        const Stamp& glslDone, const Stamp& end, const char* spirvSource) {
    if (!enabled()) return;
    const bool compiled = !std::strcmp(spirvSource, "compiled");
    const double glsl = wall_ms(start, glslDone), spirv = wall_ms(glslDone, end);
    ++totals.translations;
    totals.glsl += glsl;
    totals.spirv += spirv;
    if (compiled) ++totals.compiles;
    else if (!std::strcmp(spirvSource, "cached")) ++totals.cached;
    LOG("[shader-timing] frame %llu %s %08X %016llx: glsl %.2f ms (cpu %.2f), spirv %.2f ms (cpu %.2f) %s",
        (unsigned long long)frame, vertex ? "vs" : "ps", address, (unsigned long long)key, glsl,
        cpu_ms(start, glslDone), spirv, cpu_ms(glslDone, end), spirvSource);
}

// Times one pipeline cache miss; logs when it goes out of scope (every return path).
struct PipelineTimer {
    uint64_t frame, vs, ps;
    Stamp start = now();
    double modules = 0, create = 0, createCpu = 0;
    ~PipelineTimer() {
        if (!enabled()) return;
        const Stamp end = now();
        const double total = wall_ms(start, end);
        ++totals.pipelines;
        totals.modules += modules;
        totals.create += create;
        totals.pipelineOther += total - modules - create;
        LOG("[shader-timing] frame %llu pipeline vs %016llx ps %016llx: total %.2f ms, modules %.2f, "
            "create %.2f (cpu %.2f)",
            (unsigned long long)frame, (unsigned long long)vs, (unsigned long long)ps, total, modules,
            create, createCpu);
    }
};

// A pipeline a worker built (WWHD_VK_ASYNC_SHADERS): not render-thread time, so outside the sums.
inline void worker_pipeline(uint64_t frame, uint64_t vs, uint64_t ps, double createMs, double cpuMs) {
    if (!enabled()) return;
    LOG("[shader-timing] frame %llu worker pipeline vs %016llx ps %016llx: create %.2f ms (cpu %.2f)",
        (unsigned long long)frame, (unsigned long long)vs, (unsigned long long)ps, createMs, cpuMs);
}

inline void end_frame(uint64_t frame) {
    if (!enabled() || frame % 120 || (!totals.translations && !totals.pipelines)) return;
    LOG("[shader-timing] sum to frame %llu: %u translations, glsl %.1f ms, spirv %.1f ms (%u compiled, "
        "%u cached); %u pipelines, modules %.1f ms, create %.1f ms, rest %.1f ms",
        (unsigned long long)frame, totals.translations, totals.glsl, totals.spirv, totals.compiles,
        totals.cached, totals.pipelines, totals.modules, totals.create, totals.pipelineOther);
    totals = {};
}

}  // namespace gfxvk::stime
