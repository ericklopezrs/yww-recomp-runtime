// WWHD_VK_ASYNC_SHADERS=1 (off by default): GLSL -> SPIR-V and pipeline compiles run on worker
// threads, and a draw whose shaders are not ready is skipped. Draws that must not be lost (stream-out,
// targets that are not redrawn every frame) wait instead: draw.cpp decides. Apart from Job::run(),
// everything here is called from the render thread (or at shutdown, with rendering stopped).
#pragma once
#include <cstdint>
#include <memory>

#include "work_queue.h"

namespace gfxvk::async {

bool enabled();
void submit(std::shared_ptr<Job> job);
void wait(Job& job);  // counted as a wait of the render thread

struct Counters {
    uint64_t skippedSpirv = 0, skippedPipeline = 0;  // draws
    uint64_t probeHits = 0;                          // pipelines the cache had: built at once
    uint64_t pipelines = 0, spirv = 0;               // finished jobs
    uint64_t waits = 0, waitNs = 0;                  // render thread waiting (or running the job)
    double pipelineMs = 0, spirvMs = 0;              // job time
};
extern Counters counters;  // since the last report

void end_frame(uint64_t frame);  // one report line per 120 frames with any activity
void shutdown();                 // drops queued jobs, waits for running ones, reports totals

}  // namespace gfxvk::async
