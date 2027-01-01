#include "frame_capture.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "backend.h"
#include "present.h"
#include "gx2/gx2.h"
#include "gx2/gx2_regs.h"
#include "runtime.h"
#include "shaders.h"

namespace gfxvk::framecap {
namespace {

constexpr uint32_t kSmallDraw = 64;

// WWHD_VK_FRAME_CAPTURE_ALL=1: images, registers and vertex data after every draw, not only small ones
// (gigabytes, and a long stall)
bool every_draw() {
    static const bool on = [] {
        const char* value = std::getenv("WWHD_VK_FRAME_CAPTURE_ALL");
        return value && value[0] == '1';
    }();
    return on;
}
uint32_t max_images() { return every_draw() ? 4000 : 900; }

struct State {
    bool running = false;
    std::string folder;
    FILE* log = nullptr;
    uint32_t draws = 0, images = 0;
    std::vector<std::pair<std::string, Surface*>> pending;  // images to write at the next safe point
    std::vector<std::pair<Surface*, std::string>> targets;  // of the last draw
    std::array<uint32_t, 10> targetRegs{};
    bool lastSmall = false;
    std::set<std::pair<const Surface*, uint64_t>> sampled;  // texture versions already written
    std::set<uint64_t> shaders;
} S;

const char* configured() {
    static const char* folder = []() -> const char* {
        const char* value = std::getenv("WWHD_VK_FRAME_CAPTURE");
        if (!value || !*value) return nullptr;
        std::error_code ec;
        const auto path = std::filesystem::weakly_canonical(std::filesystem::absolute(value, ec), ec);
        for (auto at = path; !ec; at = at.parent_path()) {
            if (std::filesystem::exists(at / ".git", ec)) {
                LOG("[frame-capture] off: %s is inside a repository", value);
                return nullptr;
            }
            if (at == at.parent_path()) break;
        }
        return value;
    }();
    return folder;
}

void line(const char* format, ...) {
    if (!S.log) return;
    va_list args;
    va_start(args, format);
    vfprintf(S.log, format, args);
    va_end(args);
    fputc('\n', S.log);
}

void write_file(const std::string& name, const void* data, size_t size) {
    if (FILE* f = fopen((S.folder + "/" + name).c_str(), "wb")) {
        fwrite(data, 1, size, f);
        fclose(f);
    }
}

std::string describe(const Surface* s) {
    char text[240];
    snprintf(text, sizeof text,
             "addr=%08X guest=%ux%u host=%ux%u pitch=%u fmt=%X vk=%u tile=%u swizzle=%X slices=%u mips=%u "
             "scale=%.2f,%.2f gpu=%d seq=%llu",
             s->addr, s->width, s->height, s->extent.width, s->extent.height, s->pitch, s->format,
             unsigned(s->fmt.pixel), s->tileMode, s->swizzle, s->slices, s->mips, s->sx, s->sy, int(s->gpuWritten),
             static_cast<unsigned long long>(s->writeSeq));
    return text;
}

void write_image(const std::string& name, Surface* s) {
    if (!s || !s->image || S.images >= max_images()) return;
    const VkImageLayout before = s->layout;
    try {
        std::array<uint8_t, 2> alpha{};
        write_rgba_png(S.folder + "/" + name, s->extent.width, s->extent.height, read_surface_rgba(*s, false, &alpha));
        line("  image %s alpha=%u..%u", name.c_str(), alpha[0], alpha[1]);
        ++S.images;
    } catch (const std::exception& e) {
        line("  no image %s: %s", name.c_str(), e.what());
    }
    if (before != VK_IMAGE_LAYOUT_UNDEFINED && s->layout != before) transition_image(s, before);
}

void write_pending() {
    for (const auto& [name, s] : S.pending) write_image(name, s);
    S.pending.clear();
}

void write_targets() {
    for (const auto& [s, name] : S.targets) write_image(name, s);
    S.targets.clear();
}

}  // namespace

bool active() { return S.running; }

void frame_boundary(bool requested) {
    if (S.running) {
        write_pending();
        write_targets();
        dump_scan_image((S.folder + "/final.png").c_str());
        line("end: %u draws, %u images", S.draws, S.images);
        fclose(S.log);
        LOG("[frame-capture] written: %s (%u draws)", S.folder.c_str(), S.draws);
        S = {};
        return;
    }
    if (!requested || !configured()) return;
    char name[32];
    const time_t now = time(nullptr);
    strftime(name, sizeof name, "%Y%m%d-%H%M%S", localtime(&now));
    S = {};
    S.folder = std::string(configured()) + "/" + name;
    std::error_code ec;
    std::filesystem::create_directories(S.folder, ec);
    S.log = fopen((S.folder + "/log.txt").c_str(), "w");
    if (!S.log) {
        LOG("[frame-capture] cannot write %s", S.folder.c_str());
        return;
    }
    S.running = true;
    LOG("[frame-capture] capturing the next frame into %s", S.folder.c_str());
}

void before_draw(const uint32_t* r) {
    if (!S.running) return;
    std::array<uint32_t, 10> now{};
    for (int i = 0; i < 8; ++i) now[i] = r[mmCB_COLOR0_BASE + i];
    now[8] = r[mmDB_DEPTH_BASE];
    now[9] = r[Latte::REGADDR::CB_TARGET_MASK];
    write_pending();
    if (every_draw() || S.lastSmall || now != S.targetRegs) write_targets();
    S.lastSmall = false;
}

void texture(const char* stage, uint32_t unit, Surface* s) {
    if (!S.running || !s) return;
    line("  texture %s%u %s", stage, unit, describe(s).c_str());
    if (!S.sampled.insert({s, s->writeSeq}).second) return;
    char name[96];
    snprintf(name, sizeof name, "%04u-tex-%08X-%ux%u-seq%llu", S.draws, s->addr, s->width, s->height,
             static_cast<unsigned long long>(s->writeSeq));
    S.pending.push_back({std::string(name) + ".png", s});
    // what the CPU wrote, to check the detiling offline
    if (!s->gpuWritten && s->addr && s->dataSize && s->width >= 256 && s->dataSize <= (16u << 20))
        write_file(std::string(name) + ".raw", mem::ptr(s->addr), s->dataSize);
}

// The textures of a draw are reported while it is being bound, before the draw's own line.
void draw(const Draw& d) {
    if (!S.running) return;
    const uint32_t n = S.draws++;
    line("draw %04u prim=%X count=%u instances=%u index=%08X type=%u base=%d vs=%016llX ps=%016llX "
         "viewport=%.2f,%.2f %.2fx%.2f scissor=%u,%u %ux%u depthControl=%08X colorControl=%08X blend0=%08X mask=%08X",
         n, d.prim, d.count, d.instances, d.indexAddr, d.indexType, int(d.baseVertex),
         static_cast<unsigned long long>(d.vs->key), static_cast<unsigned long long>(d.ps->key), d.viewport[0],
         d.viewport[1], d.viewport[2], d.viewport[3], d.scissor[0], d.scissor[1], d.scissor[2], d.scissor[3],
         d.regs[Latte::REGADDR::DB_DEPTH_CONTROL], d.regs[Latte::REGADDR::CB_COLOR_CONTROL],
         d.regs[Latte::REGADDR::CB_BLEND0_CONTROL], d.regs[Latte::REGADDR::CB_TARGET_MASK]);
    if (d.gs) line("  gs=%016llX", static_cast<unsigned long long>(d.gs->key));
    S.targets.clear();
    char name[96];
    for (unsigned i = 0; i < d.colors->size(); ++i)
        if (Surface* s = (*d.colors)[i]) {
            line("  color%u %s", i, describe(s).c_str());
            snprintf(name, sizeof name, "%04u-after-color%u-%08X.png", n, i, s->addr);
            S.targets.push_back({s, name});
        }
    if (d.depth) {
        line("  depth %s", describe(d.depth).c_str());
        snprintf(name, sizeof name, "%04u-after-depth-%08X.png", n, d.depth->addr);
        S.targets.push_back({d.depth, name});
    }
    for (int i = 0; i < 8; ++i) S.targetRegs[i] = d.regs[mmCB_COLOR0_BASE + i];
    S.targetRegs[8] = d.regs[mmDB_DEPTH_BASE];
    S.targetRegs[9] = d.regs[Latte::REGADDR::CB_TARGET_MASK];
    if (!every_draw() && d.count > kSmallDraw) return;
    S.lastSmall = true;
    snprintf(name, sizeof name, "%04u-regs.bin", n);
    write_file(name, d.regs, gx2::kNumRegs * sizeof(uint32_t));
    for (const vk::Shader* shader : {d.vs, d.ps, d.gs})
        if (shader && S.shaders.insert(shader->key).second) {
            snprintf(name, sizeof name, "%016llX.glsl", static_cast<unsigned long long>(shader->key));
            write_file(name, shader->glsl.data(), shader->glsl.size());
        }
    for (const auto& group : d.fetch->bufferGroups) {
        const auto base = mmSQ_VTX_ATTRIBUTE_BLOCK_START + group.attributeBufferIndex * 7;
        const uint32_t address = d.regs[base], size = d.regs[base + 1] + 1, stride = (d.regs[base + 2] >> 11) & 0xFFFF;
        line("  vertex buffer %u addr=%08X size=%u stride=%u", group.attributeBufferIndex, address, size, stride);
        for (int a = 0; a < group.attribCount; ++a)
            line("    semantic %u format=%X nfa=%u offset=%u endian=%u", group.attrib[a].semanticId,
                 unsigned(group.attrib[a].format), group.attrib[a].nfa, group.attrib[a].offset,
                 unsigned(group.attrib[a].endianSwap));
        if (!address) continue;
        snprintf(name, sizeof name, "%04u-vb%u.bin", n, group.attributeBufferIndex);
        write_file(name, mem::ptr(address), std::min<uint32_t>(size, every_draw() ? 4u << 20 : 64u << 10));
    }
    if (d.indexAddr) {
        snprintf(name, sizeof name, "%04u-index.bin", n);
        write_file(name, mem::ptr(d.indexAddr), d.count * (d.indexType == 1 || d.indexType == 9 ? 4u : 2u));
    }
    // only the blocks the shader reads: a stale register may point anywhere
    for (const vk::Shader* shader : {d.vs, d.ps, d.gs})
        for (int i = 0; shader && i < 16; ++i) {
            if (shader->mapping.uniformBuffersBindingPoint[i] < 0) continue;
            const uint32_t base = shader->vertex ? mmSQ_VTX_UNIFORM_BLOCK_START
                                  : shader->geometry ? mmSQ_GS_UNIFORM_BLOCK_START : mmSQ_PS_UNIFORM_BLOCK_START;
            const uint32_t address = d.regs[base + i * 7], size = d.regs[base + i * 7 + 1] + 1;
            if (!address || size < 2) continue;
            snprintf(name, sizeof name, "%04u-%s-block%d.bin", n, shader->vertex ? "vs" : shader->geometry ? "gs" : "ps", i);
            write_file(name, mem::ptr(address), std::min<uint32_t>(size, 4u << 10));
        }
}

void skipped(const char* reason, uint32_t prim, uint32_t count) {
    if (S.running) line("skipped draw: %s prim=%X count=%u", reason, prim, count);
}

void event(const char* format, ...) {
    if (!S.running) return;
    write_pending();
    write_targets();
    va_list args;
    va_start(args, format);
    vfprintf(S.log, format, args);
    va_end(args);
    fputc('\n', S.log);
}

}  // namespace gfxvk::framecap
