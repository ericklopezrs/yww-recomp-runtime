#include "async_shaders.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "render_prof.h"
#include "runtime.h"

namespace gfxvk::async {
namespace {

WorkQueue* queue = nullptr;  // never deleted: stopped by shutdown() or at exit
Counters total;

void stop_at_exit() {
    if (queue) queue->stop();
}

WorkQueue& pool() {
    if (!queue) {
        const unsigned threads = std::clamp(int(std::thread::hardware_concurrency()) / 2 - 1, 1, 4);
        queue = new WorkQueue(threads);
        // exit() paths that skip shutdown(): registered after the driver was loaded and used, so it
        // runs before the driver's own exit handlers
        std::atexit(stop_at_exit);
        LOG("[async-shaders] on: %u worker threads", threads);
    }
    return *queue;
}

void add(Counters& to, const Counters& c) {
    to.skippedSpirv += c.skippedSpirv;
    to.skippedPipeline += c.skippedPipeline;
    to.probeHits += c.probeHits;
    to.pipelines += c.pipelines;
    to.spirv += c.spirv;
    to.waits += c.waits;
    to.waitNs += c.waitNs;
    to.pipelineMs += c.pipelineMs;
    to.spirvMs += c.spirvMs;
}

void report(const char* label, uint64_t frame, const Counters& c, size_t queued) {
    LOG("[async-shaders] %s %llu: %llu draws skipped (%llu for SPIR-V, %llu for a pipeline); workers "
        "built %llu pipelines (%.0f ms) and %llu SPIR-V (%.0f ms); %llu pipelines from the cache; "
        "%llu waits (%.1f ms); %zu jobs queued",
        label, (unsigned long long)frame, (unsigned long long)(c.skippedSpirv + c.skippedPipeline),
        (unsigned long long)c.skippedSpirv, (unsigned long long)c.skippedPipeline,
        (unsigned long long)c.pipelines, c.pipelineMs, (unsigned long long)c.spirv, c.spirvMs,
        (unsigned long long)c.probeHits, (unsigned long long)c.waits, c.waitNs / 1e6, queued);
}

}  // namespace

Counters counters;

bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("WWHD_VK_ASYNC_SHADERS");
        return e && !std::strcmp(e, "1");
    }();
    return on;
}

void submit(std::shared_ptr<Job> job) { pool().submit(std::move(job)); }

void wait(Job& job) {
    if (job.done()) return;
    const uint64_t start = rprof::now_ns();
    pool().wait(job);
    ++counters.waits;
    counters.waitNs += rprof::now_ns() - start;
}

void end_frame(uint64_t frame) {
    if (!enabled() || frame % 120) return;
    if (counters.skippedSpirv || counters.skippedPipeline || counters.pipelines || counters.spirv ||
        counters.probeHits || counters.waits)
        report("frames up to", frame, counters, queue ? queue->queued() : 0);
    add(total, counters);
    counters = {};
}

void shutdown() {
    if (!enabled()) return;
    const size_t dropped = queue ? queue->stop() : 0;
    add(total, counters);
    counters = {};
    report("total at exit, jobs dropped", dropped, total, 0);
}

}  // namespace gfxvk::async
