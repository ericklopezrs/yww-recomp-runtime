// Preparing shaders and pipelines before playing, from the player's own game files (optional).
//
//   wwhd --prepare-shaders --game <dir> [--out <folder>] [--sample <n>] [--threads <n>] [--verify]
//
// The pipelines go into a VkPipelineCache of their own (<folder>/pipelines-<device>.bin), which the
// game only reads: its own caches and their limits are untouched. Without that file nothing changes.
// WWHD_VK_PREPARED names another folder, 0 ignores it.
#pragma once
#include <string>

namespace gfxvk::prep {

struct Options {
    std::string game, out;
    int threads = 0;    // 0: all but one
    size_t sample = 0;  // a test: about this many pipelines, spread over the list
    bool verify = false;
};

// Before the renderer starts: what the preparation needs from the environment.
void set_environment(const Options& options);
int run(const Options& options);  // needs the Vulkan backend initialized; the process's exit code

bool wanted();              // prepared pipelines are there to be loaded (or are being prepared)
void load_prepared_cache(); // into R.preparedCache, at the start of the game

}  // namespace gfxvk::prep
