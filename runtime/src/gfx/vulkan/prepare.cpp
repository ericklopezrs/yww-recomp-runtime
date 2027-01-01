// See prepare.h. The list of pipelines comes from plan.cpp; each one is built by the renderer's own
// translation (shaders.cpp) and pipeline code (draw.cpp) from a register file made up for it, so that
// the driver sees what it would see in the game.
#include "prepare.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "async_shaders.h"
#include "backend.h"
#include "game_shaders.h"
#include "platform/host.h"
#include "runtime.h"
#include "shaders.h"

namespace gfxvk::prep {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Latte::REGADDR;

// The cache the game loads. NVIDIA takes about this much memory to hold it, so a limit all the same.
constexpr size_t kMaxPreparedBytes = size_t(4) << 30;
constexpr uint64_t kSpareBytes = uint64_t(1) << 30;  // left free on the disk
// the targets of the game's passes (RGBA8 with R8 beside it, D32F). Strides, culling and topology do not
// change what is compiled.
constexpr uint32_t kColorFormat = 0x1A, kSecondFormat = 0x01, kDepthFormat = 0x80E;

std::atomic<bool> stopRequested{false};
void on_signal(int number) {
    stopRequested = true;
    std::signal(number, SIG_DFL);  // a second one ends the process at once
}

void put_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// "" when prepared pipelines are turned off
std::string folder() {
    if (const char* e = std::getenv("WWHD_VK_PREPARED")) return std::strcmp(e, "0") ? std::string(e) : std::string();
    const std::string config = host::config_dir();
    return config.empty() ? std::string() : config + "/shadercache/prepared";
}
std::string preparingInto;  // set while preparing

std::string device_id() {
    char text[32];
    std::snprintf(text, sizeof text, "%08x-%08x-", R.properties.vendorID, R.properties.deviceID);
    std::string out = text;
    for (uint8_t byte : R.properties.pipelineCacheUUID) {
        char hex[3];
        std::snprintf(hex, sizeof hex, "%02x", byte);
        out += hex;
    }
    return out;
}
std::string cache_path(const std::string& dir) { return dir + "/pipelines-" + device_id() + ".bin"; }
std::string done_path(const std::string& dir) { return dir + "/done-" + device_id() + ".txt"; }

std::string key_of(const PlanItem& item) {
    char text[128];
    std::snprintf(text, sizeof text, "%016llx %016llx %x %x %x %x %x %x %x", (unsigned long long)item.vh,
                  (unsigned long long)item.ph, item.state.depthTest, item.state.logic, item.state.count,
                  item.state.defined, item.state.mask, item.state.blend,
                  item.state.blend ? blend_factors(item.state.control) : 0);
    if (!item.geometry) return text;
    char geometry[32];
    std::snprintf(geometry, sizeof geometry, " gs %016llx", (unsigned long long)item.gh);
    return text + std::string(geometry);
}

// What the renderer is told for one item: the registers, the fetch shader and the targets
class Builder {
public:
    explicit Builder(const Plan& plan) : plan_(plan), regs_(0x10000) {
        for (size_t i = 0; i < 8; i++) surfaces_[i].fmt = format_info(i ? kSecondFormat : kColorFormat, false);
        depth_.fmt = format_info(kDepthFormat, true);
    }

    // Translates both stages; false (and counted) if one cannot be had
    bool shaders(const PlanItem& item, vk::Shader*& vs, vk::Shader*& ps, vk::Shader*& gs, LatteFetchShader*& fetch) {
        uint64_t fetchKey = 0;
        load(*item.vs, item.geometry ? geometry_input(*item.geometry) : prepared_input(*item.vs, item.ps, true, 0), true);
        if (item.geometry) load_geometry(*item.geometry);
        fetch = fetch_shader(fetchKey);
        vs = vk::translate(regs_.data(), true, fetch, fetchKey, ~uint64_t{0}, ~uint64_t{0});
        ps = gs = nullptr;
        if (!vs || !vs->error.empty()) return false;
        if (item.geometry) {
            gs = vk::translate_geometry(regs_.data(), *vs);
            if (!gs || !gs->error.empty()) return false;
        }
        if (item.ps) {
            load(*item.ps, prepared_input(*item.ps, nullptr, false, item.alpha), false);
            ps = vk::translate(regs_.data(), false, nullptr, 0, ~uint64_t{0}, ~uint64_t{0});
            if (!ps || !ps->error.empty()) return false;
        }
        return true;
    }

    // whether the runtime's GLSL is the one the plan was made with
    static bool same_text(const PlanItem& item, const vk::Shader* vs, const vk::Shader* ps, const vk::Shader* gs) {
        return text_hash(vs->glsl) == item.vh && (gs ? text_hash(gs->glsl) : 0) == item.gh && (ps ? text_hash(ps->glsl) : 0) == item.ph;
    }

    // `other`: state that must not matter, changed to check that it does not
    std::shared_ptr<PreparationJob> job(const PlanItem& item, vk::Shader* vs, vk::Shader* ps, vk::Shader* gs,
                                        LatteFetchShader* fetch, VkPipelineCache cache, bool other) {
        const DriverState& state = item.state;
        regs_[REGADDR::CB_COLOR_CONTROL] = (state.logic ? state.logic - 1 : 0xCC) << 16 | state.blend << 8;
        regs_[REGADDR::CB_TARGET_MASK] = state.mask;
        regs_[REGADDR::DB_DEPTH_CONTROL] = (state.depthTest ? 2u : 0u) | 4u | (other ? 1u : 3u) << 4;
        regs_[REGADDR::PA_SU_SC_MODE_CNTL] = other ? 1u : 2u;  // cull front or back
        regs_[REGADDR::PA_CL_CLIP_CNTL] = 0;
        for (uint32_t i = 0; i < 8; i++)
            regs_[REGADDR::CB_BLEND0_CONTROL + i] = state.control;
        uint32_t attributes = 0;
        for (const auto& group : fetch->bufferGroups) attributes += group.attribCount;
        regs_[mmSQ_VTX_ATTRIBUTE_BLOCK_START + 2] = (attributes * 16 + (other ? 16 : 0)) << 11;
        std::array<Surface*, 8> colors{};
        for (uint32_t i = 0; i < state.count; i++)
            if (state.defined >> i & 1) colors[i] = &surfaces_[i];
        return preparation_job(regs_.data(), vs, ps, fetch,
                               other ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                               colors, &depth_, cache, other, gs);
    }

private:
    void load(const Stage& stage, const Input& in, bool vertex) {
        std::fill(regs_.begin(), regs_.end(), 0);
        std::copy(in.context.begin(), in.context.end(), regs_.begin() + precord::kContextBase);
        std::copy(in.textures.begin(), in.textures.end(),
                  regs_.begin() + (vertex ? REGADDR::SQ_TEX_RESOURCE_WORD0_N_VS : REGADDR::SQ_TEX_RESOURCE_WORD0_N_PS));
        regs_[REGADDR::VGT_PRIMITIVE_TYPE] = in.primitive;
        place(vertex ? mmSQ_PGM_START_VS : mmSQ_PGM_START_PS, programs_[vertex][stage.program],
              plan_.program(vertex, stage.program));
    }
    void place(uint32_t start, uint32_t& address, const Bytes& code) {
        if (!address) {
            address = mem::host_alloc(uint32_t(code.size()), 256);
            std::memcpy(mem::ptr(address), code.data(), code.size());
        }
        regs_[start] = address >> 8;
        regs_[start + 1] = uint32_t(code.size()) >> 3;
    }
    // after load() of the vertex stage, whose program goes where it does before a geometry shader
    void load_geometry(const Geometry& geometry) {
        auto textures = [&](const Stage& stage, uint32_t base) {
            for (uint32_t u = 0; u < 18; u++) {
                const auto dim = stage.dims.find(int(u));
                regs_[base + u * 7] = dim == stage.dims.end() ? 1 : dim->second;
            }
        };
        textures(*geometry.vs, REGADDR::SQ_TEX_RESOURCE_WORD0_N_VS);
        textures(geometry.gs, REGADDR::SQ_TEX_RESOURCE_WORD0_N_GS);
        regs_[mmSQ_PGM_START_ES] = regs_[mmSQ_PGM_START_VS];
        regs_[mmSQ_PGM_START_ES + 1] = regs_[mmSQ_PGM_START_VS + 1];
        const auto& programs = plan_.all.geometryPrograms;
        place(mmSQ_PGM_START_GS, geometryPrograms_[geometry.gs.program], programs.at(geometry.gs.program));
        place(mmSQ_PGM_START_VS, geometryPrograms_[geometry.copy], programs.at(geometry.copy));
    }

    // one attribute per vertex semantic the registers list, as game_shaders.cpp translate() assumes
    LatteFetchShader* fetch_shader(uint64_t& key) {
        std::vector<uint32_t> semantics;
        for (uint32_t i = 0; i < 32; i++)
            if (regs_[mmSQ_VTX_SEMANTIC_0 + i] < 0xFF) semantics.push_back(regs_[mmSQ_VTX_SEMANTIC_0 + i]);
        key = hash_bytes(semantics.data(), semantics.size() * 4);
        auto [it, fresh] = fetches_.try_emplace(semantics);
        if (fresh) {
            auto& made = it->second;
            for (uint32_t semantic : semantics) {
                LatteParsedFetchShaderAttribute a{};
                a.semanticId = semantic;
                a.format = Latte::E_HWFMT(0x23);
                a.nfa = 2;
                a.offset = uint32_t(made.attributes.size() * 16);
                a.fetchType = LatteConst::VertexFetchType2::VERTEX_DATA;
                for (int k = 0; k < 4; k++) a.ds[k] = uint8_t(k);
                made.attributes.push_back(a);
            }
            if (!made.attributes.empty()) {
                LatteParsedFetchShaderBufferGroup group{};
                group.attribCount = sint8(made.attributes.size());
                group.attrib = made.attributes.data();
                made.fetch.bufferGroups.push_back(group);
            }
        }
        return &it->second.fetch;
    }

    struct Fetch {
        std::vector<LatteParsedFetchShaderAttribute> attributes;
        LatteFetchShader fetch;
    };
    const Plan& plan_;
    std::vector<uint32_t> regs_;
    std::map<std::vector<uint32_t>, Fetch> fetches_;
    std::map<uint64_t, uint32_t> programs_[2], geometryPrograms_;  // guest address of each program's copy
    std::array<Surface, 8> surfaces_;
    Surface depth_;
};

// About `wanted` pipelines: whole vertex shaders at even steps through the list, so that the sample
// shares compiles between pipelines about as the whole list does.
std::vector<const PlanItem*> sample_of(const Plan& plan, size_t wanted) {
    std::map<uint64_t, size_t> order;  // vertex GLSL -> order of first appearance
    std::vector<std::vector<const PlanItem*>> groups;
    for (const PlanItem& item : plan.items) {
        auto [it, fresh] = order.try_emplace(item.vh, groups.size());
        if (fresh) groups.emplace_back();
        groups[it->second].push_back(&item);
    }
    const double step = std::max(1.0, double(plan.items.size()) / double(wanted));
    std::vector<const PlanItem*> out;
    for (double at = step / 2; size_t(at) < groups.size(); at += step)
        out.insert(out.end(), groups[size_t(at)].begin(), groups[size_t(at)].end());
    return out;
}

std::string duration(double seconds) {
    char text[32];
    const unsigned s = unsigned(seconds + 0.5);
    if (s < 90) std::snprintf(text, sizeof text, "%u s", s);
    else std::snprintf(text, sizeof text, "%u min", (s + 30) / 60);
    return text;
}

void say(const char* text) {
    printf("[prepare] %s\n", text);
    fflush(stdout);
}

struct Saved { bool ok = false; size_t bytes = 0; std::string error; double seconds = 0; };

// Writes the cache, then records as done what was compiled before the write began.
Saved save(VkPipelineCache cache, const std::string& dir, std::vector<std::string> keys) {
    const auto start = Clock::now();
    Saved out;
    out.ok = write_pipeline_cache_file(cache, cache_path(dir), kMaxPreparedBytes, out.bytes, out.error);
    if (out.ok) {
        std::ofstream done(done_path(dir), std::ios::app);
        for (const auto& key : keys) done << key << '\n';
    }
    out.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return out;
}

int prepare(const Options& options, const std::string& dir) {
    Plan plan;
    if (!build_plan(options.game + "/content", plan, say, [] { return stopRequested.load(); })) return 130;
    if (!R.enabledFeatures.geometryShader && plan.geometryItems) {
        printf("[prepare] %zu pipelines with a geometry shader left out: %s\n", plan.geometryItems, R.geometryShaderOff);
        std::erase_if(plan.items, [](const PlanItem& item) { return item.geometry != nullptr; });
    }
    std::vector<const PlanItem*> items;
    if (options.sample) items = sample_of(plan, options.sample);
    else for (const PlanItem& item : plan.items) items.push_back(&item);

    size_t loaded = 0;
    const VkPipelineCache cache = load_pipeline_cache_file(cache_path(dir), kMaxPreparedBytes, loaded);
    if (!cache) throw std::runtime_error("cannot create a pipeline cache");
    std::set<std::string> done;
    std::error_code ec;
    if (loaded) {
        std::ifstream f(done_path(dir));
        for (std::string line; std::getline(f, line);) done.insert(line);
    } else {
        fs::remove(done_path(dir), ec);  // a new driver, or nothing yet: start over
    }
    std::deque<const PlanItem*> todo;
    for (const PlanItem* item : items)
        if (!done.count(key_of(*item))) todo.push_back(item);
    printf("[prepare] %zu pipelines (%zu in the list), %zu already prepared, %.0f MiB on disk\n", items.size(),
           plan.items.size(), items.size() - todo.size(), loaded / 1048576.0);

    const unsigned threads = unsigned(options.threads > 0 ? options.threads
                                                          : std::max(1, int(std::thread::hardware_concurrency()) - 1));
    // disk: the file is rewritten beside the old one, so twice its final size
    size_t bytesNow = loaded;
    double perPipeline = loaded && !done.empty() ? double(loaded) / double(done.size()) : 90 * 1024;
    auto enough_disk = [&](size_t left) {
        const auto space = fs::space(dir, ec);
        if (ec) return true;
        const double final = double(bytesNow) + perPipeline * double(left);
        const double needed = 2 * final - double(bytesNow) + double(kSpareBytes);
        if (double(space.available) >= needed) return true;
        printf("[prepare] not enough disk space in %s: %.1f GiB free, about %.1f GiB needed\n", dir.c_str(),
               space.available / 1073741824.0, needed / 1073741824.0);
        return false;
    };
    if (!todo.empty() && !enough_disk(todo.size())) return 1;

    Builder builder(plan);
    WorkQueue queue(threads);
    struct Running {
        std::shared_ptr<PreparationJob> job;
        const PlanItem* item;
        uint64_t vertex;  // the vertex shader's pipelines identity
    };
    std::vector<Running> running;
    // one pipeline compiles a vertex shader first; the others that use it wait, and then find it done
    std::map<uint64_t, std::vector<Running>> waiting;
    std::set<uint64_t> compiled;
    size_t finished = 0, failed = 0, mismatched = 0, sinceSave = 0;
    std::vector<std::string> unsaved;
    std::future<Saved> writing;
    const auto start = Clock::now();
    auto lastReport = start, lastSave = start;
    double saveSeconds = 0;
    std::deque<std::pair<Clock::time_point, size_t>> history{{start, 0}};
    const size_t total = todo.size();

    auto submit = [&](Running r) {
        queue.submit(r.job);
        running.push_back(std::move(r));
    };
    auto collect = [&] {
        for (size_t i = 0; i < running.size();) {
            if (!running[i].job->done()) {
                i++;
                continue;
            }
            const Running r = std::move(running[i]);
            running.erase(running.begin() + long(i));
            if (r.job->result == VK_SUCCESS) {
                unsaved.push_back(key_of(*r.item));
                finished++, sinceSave++;
            } else if (!stopRequested) {
                failed++;
            }
            compiled.insert(r.vertex);
            if (auto w = waiting.find(r.vertex); w != waiting.end()) {
                for (auto& next : w->second) submit(std::move(next));
                waiting.erase(w);
            }
        }
    };
    auto held = [&] {
        size_t n = 0;
        for (const auto& [v, w] : waiting) n += w.size();
        return n;
    };
    auto wrote = [&](Saved s) {
        if (!s.ok) {
            printf("[prepare] could not save: %s\n", s.error.c_str());
            return false;
        }
        bytesNow = s.bytes;
        saveSeconds = s.seconds;
        return true;
    };

    bool ok = true;
    std::vector<std::pair<const PlanItem*, std::array<vk::Shader*, 3>>> batch;
    std::vector<LatteFetchShader*> batchFetch;
    while (ok && !stopRequested && (!todo.empty() || !running.empty() || !waiting.empty())) {
        // shaders stay in memory with their SPIR-V: start over now and then, with nothing running
        const bool full = vk::shader_stats().shaders > 1500;
        if (full && running.empty() && waiting.empty()) vk::clear_shader_cache();
        if (!full && !todo.empty() && running.size() + held() < threads * 3) {
            batch.clear(), batchFetch.clear();
            while (!todo.empty() && batch.size() < threads * 2) {
                const PlanItem* item = todo.front();
                todo.pop_front();
                vk::Shader *vs = nullptr, *ps = nullptr, *gs = nullptr;
                LatteFetchShader* fetch = nullptr;
                if (!builder.shaders(*item, vs, ps, gs, fetch)) {
                    failed++;
                    continue;
                }
                batch.push_back({item, {vs, ps, gs}});
                batchFetch.push_back(fetch);
            }
            vk::wait_all_spirv();
            for (size_t i = 0; i < batch.size(); i++) {
                const auto [item, shaders] = batch[i];
                const auto [vs, ps, gs] = shaders;
                if (!vs->ready() || (ps && !ps->ready()) || (gs && !gs->ready())) {
                    failed++;
                    continue;
                }
                if (!Builder::same_text(*item, vs, ps, gs)) mismatched++;
                try {
                    Running r{builder.job(*item, vs, ps, gs, batchFetch[i], cache, false), item, vs->pipelineId};
                    r.job->cancel = &stopRequested;
                    if (compiled.count(r.vertex)) submit(std::move(r));
                    else if (auto [w, first] = waiting.try_emplace(r.vertex); first) submit(std::move(r));
                    else w->second.push_back(std::move(r));
                } catch (const std::exception& error) {
                    if (failed++ < 8) printf("[prepare] pipeline not built: %s\n", error.what());
                }
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        collect();

        const auto now = Clock::now();
        if (writing.valid() && writing.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
            ok = wrote(writing.get());
        // a checkpoint a minute, less often when writing the file takes long
        const double interval = std::max(60.0, 30 * saveSeconds);
        if (!writing.valid() && sinceSave && std::chrono::duration<double>(now - lastSave).count() >= interval) {
            lastSave = now;
            sinceSave = 0;
            writing = std::async(std::launch::async, save, cache, dir, std::move(unsaved));
            unsaved.clear();
        }
        if (std::chrono::duration<double>(now - lastReport).count() >= 5 && finished) {
            lastReport = now;
            history.push_back({now, finished});
            while (history.size() > 2 && std::chrono::duration<double>(now - history.front().first).count() > 180)
                history.pop_front();
            const double rate = double(finished - history.front().second) /
                                std::chrono::duration<double>(now - history.front().first).count();
            const size_t left = total - std::min(total, finished + failed);
            size_t size = 0;
            vkGetPipelineCacheData(R.device, cache, &size, nullptr);
            perPipeline = double(size) / double(done.size() + finished);
            printf("[prepare] %zu of %zu (%.1f%%), %.1f pipelines/s, %s left, %.0f MiB\n",
                   items.size() - left, items.size(), 100.0 * double(items.size() - left) / double(items.size()), rate,
                   rate > 0 ? duration(double(left) / rate).c_str() : "?", size / 1048576.0);
            fflush(stdout);
            if (size > kMaxPreparedBytes) {
                printf("[prepare] the cache passed its %zu MiB limit: stopping\n", kMaxPreparedBytes >> 20);
                ok = false;
            } else if (!enough_disk(left)) {
                ok = false;
            }
        }
    }
    // cancelled or done: what is running ends, what is queued is skipped
    if (!ok) stopRequested = true;
    for (const auto& r : running) queue.wait(*r.job);
    waiting.clear();
    collect();
    queue.stop();
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (writing.valid()) ok = wrote(writing.get()) && ok;
    if (finished && (!unsaved.empty() || !bytesNow)) {
        say("saving");
        ok = wrote(save(cache, dir, std::move(unsaved))) && ok;
    }
    printf("[prepare] %zu built in %s (%.1f pipelines/s, %.0f ms each on %u threads), %zu failed; cache %.1f MiB "
           "(%.1f KiB per pipeline)\n",
           finished, duration(seconds).c_str(), finished / std::max(seconds, 1e-3),
           finished ? seconds * 1000 * threads / double(finished) : 0, threads, failed, bytesNow / 1048576.0,
           done.size() + finished ? bytesNow / 1024.0 / double(done.size() + finished) : 0);
    if (mismatched)
        printf("[prepare] WARNING: %zu pipelines got other GLSL from the renderer than planned\n", mismatched);
    if (options.sample && finished) {
        std::set<uint64_t> vs, ps, allVs, allPs;
        for (const PlanItem* item : items) vs.insert(item->vh), ps.insert(item->ph);
        for (const PlanItem& item : plan.items) allVs.insert(item.vh), allPs.insert(item.ph);
        const double rate = finished / std::max(seconds, 1e-3);
        printf("[prepare] sample: %zu vertex and %zu pixel shaders; the whole list has %zu and %zu\n", vs.size(),
               ps.size(), allVs.size(), allPs.size());
        printf("[prepare] whole list at this rate: %zu pipelines, %s, %.2f GiB\n", plan.items.size(),
               duration(plan.items.size() / rate).c_str(),
               double(plan.items.size()) * double(bytesNow) / double(done.size() + finished) / 1073741824.0);
    }
    vkDestroyPipelineCache(R.device, cache, nullptr);
    if (!ok) return 1;
    if (stopRequested) {
        say("cancelled; run the same command again to go on from here");
        return 130;
    }
    say("done");
    return 0;
}

// Loads the prepared cache from disk and asks the driver for each sampled item without compiling,
// with other formats, strides, culling and topology than it was prepared with.
int verify(const Options& options, const std::string& dir) {
    Plan plan;
    if (!build_plan(options.game + "/content", plan, say, [] { return false; })) return 130;
    size_t loaded = 0;
    const auto loadStart = Clock::now();
    const VkPipelineCache cache = load_pipeline_cache_file(cache_path(dir), kMaxPreparedBytes, loaded);
    printf("[prepare] loaded %.1f MiB in %.0f ms\n", loaded / 1048576.0,
           std::chrono::duration<double, std::milli>(Clock::now() - loadStart).count());
    if (!cache || !loaded || !R.pipelineCacheControl) {
        say("nothing to verify, or the device cannot say whether a pipeline needs compiling");
        return 1;
    }
    std::set<std::string> done;
    std::ifstream f(done_path(dir));
    for (std::string line; std::getline(f, line);) done.insert(line);
    std::vector<const PlanItem*> items;
    for (const PlanItem& item : plan.items)
        if (done.count(key_of(item))) items.push_back(&item);
    Builder builder(plan);
    size_t hits = 0, asked = 0;
    double ms = 0;
    const size_t step = std::max<size_t>(1, items.size() / 500);
    for (size_t i = 0; i < items.size(); i += step) {
        vk::Shader *vs = nullptr, *ps = nullptr, *gs = nullptr;
        LatteFetchShader* fetch = nullptr;
        if (!builder.shaders(*items[i], vs, ps, gs, fetch)) continue;
        vk::wait_all_spirv();
        if (!vs->ready() || (ps && !ps->ready()) || (gs && !gs->ready())) continue;
        auto job = builder.job(*items[i], vs, ps, gs, fetch, cache, true);
        job->run();
        asked++;
        hits += job->result == VK_SUCCESS;
        ms += job->ms;
    }
    printf("[prepare] verify: %zu of %zu pipelines needed no compile (%.1f%%), %.2f ms each\n", hits, asked,
           asked ? 100.0 * hits / asked : 0, asked ? ms / asked : 0);
    vkDestroyPipelineCache(R.device, cache, nullptr);
    return hits == asked ? 0 : 1;
}

}  // namespace

void set_environment(const Options& options) {
    preparingInto = options.out.empty() ? folder() : options.out;
    put_env("WWHD_VK_ASYNC_SHADERS", "1");  // SPIR-V on worker threads
    put_env("WWHD_VK_ASYNC_THREADS", std::to_string(std::max(1u, std::thread::hardware_concurrency()) - 1));
    put_env("WWHD_VK_GENERIC_FETCH", "1");  // what the plan's GLSL assumes
    put_env("WWHD_VK_SHADER_CACHE", "0");   // the game's caches are neither read nor written
    put_env("WWHD_VK_PIPELINE_CACHE", "0");
    put_env("WWHD_HIDDEN_WINDOWS", "1");
    // nor the driver's own disk cache, which has a size limit and would drop what the game put there
    put_env("__GL_SHADER_DISK_CACHE", "0");
    put_env("MESA_SHADER_CACHE_DISABLE", "true");
}

bool wanted() {
    if (!preparingInto.empty()) return true;
    const std::string dir = folder();
    if (dir.empty()) return false;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.path().filename().string().rfind("pipelines-", 0) == 0 && e.path().extension() == ".bin") return true;
    return false;
}

void load_prepared_cache() {
    if (!preparingInto.empty() || !wanted()) return;
    if (!vk::generic_fetch_enabled()) {
        LOG("[prepared] ignored: the prepared pipelines need WWHD_VK_GENERIC_FETCH=1");
        return;
    }
    if (!R.pipelineCacheControl) {
        LOG("[prepared] ignored: needs WWHD_VK_ASYNC_SHADERS=1 and Vulkan 1.3");
        return;
    }
    const auto start = Clock::now();
    size_t bytes = 0;
    VkPipelineCache cache = load_pipeline_cache_file(cache_path(folder()), kMaxPreparedBytes, bytes);
    if (!bytes) {
        if (cache) vkDestroyPipelineCache(R.device, cache, nullptr);
        LOG("[prepared] ignored: nothing usable for this GPU and driver; prepare again");
        return;
    }
    R.preparedCache = cache;
    LOG("[prepared] %.1f MiB of pipelines loaded in %.0f ms", bytes / 1048576.0,
        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
}

int run(const Options& options) {
    const std::string dir = preparingInto;
    std::error_code ec;
    if (dir.empty()) {
        say("no folder to prepare into (WWHD_VK_PREPARED=0?)");
        return 2;
    }
    fs::create_directories(dir, ec);
    // the folder holds data derived from the game: it must not be inside a repository
    for (fs::path at = fs::weakly_canonical(fs::absolute(dir, ec), ec);; at = at.parent_path()) {
        if (fs::exists(at / ".git", ec)) {
            printf("[prepare] %s is inside the repository %s: choose another folder\n", dir.c_str(), at.string().c_str());
            return 2;
        }
        if (at == at.parent_path()) break;
    }
    // after the window system took its own handlers
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    printf("[prepare] %s, %s\n[prepare] into %s\n", R.properties.deviceName, device_id().c_str(), dir.c_str());
    if (!vk::generic_fetch_enabled()) {
        say("this device cannot use generic vertex fetch: nothing to prepare");
        return 1;
    }
    try {
        return options.verify ? verify(options, dir) : prepare(options, dir);
    } catch (const std::exception& error) {
        printf("[prepare] %s\n", error.what());
        return 1;
    }
}

}  // namespace gfxvk::prep
