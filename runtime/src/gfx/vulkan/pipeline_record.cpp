#include "pipeline_record.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <set>

namespace gfxvk::precord {
namespace {

constexpr char kMagic[8] = {'W', 'W', 'P', 'R', 'E', 'C', '0', '1'};

// every number of a line, in this order
template <class Record, class Visit>
void fields(Record& r, Visit&& visit) {
    visit(r.vs);
    visit(r.ps);
    for (auto* v : {&r.topology, &r.cull, &r.frontFace, &r.depthClamp, &r.depthBias, &r.depthTest,
                    &r.depthWrite, &r.depthFunc, &r.stencilTest, &r.depthFormat, &r.logicOpEnable,
                    &r.logicOp, &r.colorCount, &r.strideCount})
        visit(*v);
    for (auto* a : {&r.format, &r.writeMask, &r.blendEnable, &r.blendFactors})
        for (auto& v : *a) visit(v);
    for (auto& v : r.stride) visit(v);
}

struct Sink {
    std::string folder;
    bool failed = false;
    void fail(const char* what) {
        if (!failed) fprintf(stderr, "[pipeline-record] %s: recording is incomplete\n", what);
        failed = true;
    }
};

Sink& sink() {
    static Sink s = [] {
        Sink result;
        const char* value = std::getenv("WWHD_PIPELINE_RECORD");
        if (!value || !*value) return result;
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path folder = fs::weakly_canonical(fs::absolute(value, ec), ec);
        if (ec || folder.empty()) {
            fprintf(stderr, "[pipeline-record] off: bad folder %s\n", value);
            return result;
        }
        for (fs::path at = folder;; at = at.parent_path()) {
            if (fs::exists(at / ".git", ec)) {
                fprintf(stderr, "[pipeline-record] off: %s is inside the repository %s\n", value,
                        at.string().c_str());
                return result;
            }
            if (at == at.parent_path()) break;
        }
        fs::create_directories(folder / "shaders", ec);
        if (ec) {
            fprintf(stderr, "[pipeline-record] off: cannot create %s\n", folder.string().c_str());
            return result;
        }
        result.folder = folder.string();
        fprintf(stderr, "[pipeline-record] on: %s\n", result.folder.c_str());
        return result;
    }();
    return s;
}

std::atomic<uint64_t> stalledNs{0};
std::mutex timesMutex;

// one line of times.txt: "<tag> <ms since the run started> <stalled ms> <rest>"
void write_time(char tag, const std::string& rest) {
    using Clock = std::chrono::steady_clock;
    static const Clock::time_point start = Clock::now();
    static bool marked = false;
    std::lock_guard<std::mutex> lock(timesMutex);
    FILE* file = fopen((sink().folder + "/times.txt").c_str(), "ab");
    if (!file) return sink().fail("cannot write times.txt");
    if (!marked) fprintf(file, "s %lld\n", static_cast<long long>(std::time(nullptr)));
    marked = true;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    const bool ok = fprintf(file, "%c %lld %llu %s\n", tag, static_cast<long long>(ms),
                            static_cast<unsigned long long>(stalledNs.load() / 1000000), rest.c_str()) > 0;
    if (fclose(file) != 0 || !ok) sink().fail("cannot write times.txt");
}

}  // namespace

std::string format_line(const PipelineRecord& record) {
    std::string line = "p1";
    fields(record, [&](const auto& v) {
        char text[24];
        snprintf(text, sizeof text, " %llx", static_cast<unsigned long long>(v));
        line += text;
    });
    return line;
}

bool parse_line(const std::string& line, PipelineRecord& record) {
    if (line.rfind("p1 ", 0) != 0) return false;
    const char* at = line.c_str() + 2;
    bool ok = true;
    fields(record, [&](auto& v) {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(at, &end, 16);
        ok = ok && end != at;
        v = static_cast<std::remove_reference_t<decltype(v)>>(n);
        at = end;
    });
    return ok && record.colorCount <= 8 && record.strideCount <= 16;
}

bool read_shader(const std::string& path, ShaderRecord& r) {
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) return false;
    auto get = [&](void* data, size_t size) { return fread(data, 1, size, file) == size; };
    char magic[8];
    uint32_t stage = 0, length = 0;
    bool ok = get(magic, 8) && !std::memcmp(magic, kMagic, 8) && get(&stage, 4) && get(&r.programHash, 8) &&
              get(&r.programSize, 4) && get(&r.primitive, 4) && get(r.context.data(), sizeof r.context) &&
              get(r.textures.data(), sizeof r.textures) && get(&length, 4) && length <= (8u << 20);
    if (ok) {
        r.vertex = stage != 0;
        r.glsl.resize(length);
        ok = get(r.glsl.data(), length);
    }
    fclose(file);
    return ok;
}

bool enabled() { return !sink().folder.empty(); }

void write_shader(uint64_t key, const ShaderRecord& r) {
    if (!enabled()) return;
    char name[48];
    snprintf(name, sizeof name, "/shaders/%s-%016llx.rec", r.vertex ? "vs" : "ps",
             static_cast<unsigned long long>(key));
    const std::string path = sink().folder + name, temporary = path + ".tmp";
    FILE* file = fopen(temporary.c_str(), "wb");
    if (!file) return sink().fail("cannot write a shader");
    bool ok = true;
    auto put = [&](const void* data, size_t size) { ok = ok && fwrite(data, 1, size, file) == size; };
    const uint32_t stage = r.vertex, length = uint32_t(r.glsl.size());
    put(kMagic, 8);
    put(&stage, 4);
    put(&r.programHash, 8);
    put(&r.programSize, 4);
    put(&r.primitive, 4);
    put(r.context.data(), sizeof r.context);
    put(r.textures.data(), sizeof r.textures);
    put(&length, 4);
    put(r.glsl.data(), length);
    ok = fclose(file) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(temporary, path, ec);
    if (!ok || ec) sink().fail("cannot write a shader");
}

void write_pipeline(const PipelineRecord& r) {
    if (!enabled()) return;
    // opened per line: the game is often closed without a shutdown path
    FILE* file = fopen((sink().folder + "/pipelines.txt").c_str(), "ab");
    if (!file) return sink().fail("cannot write pipelines.txt");
    write_time('p', format_line(r));
    const std::string line = format_line(r) + "\n";
    const bool ok = fwrite(line.data(), 1, line.size(), file) == line.size();
    if (fclose(file) != 0 || !ok) sink().fail("cannot write pipelines.txt");
}

void note_file(const std::string& guestPath) {
    if (!enabled() || guestPath.size() < 4) return;
    std::string extension = guestPath.substr(guestPath.size() - 4);
    for (char& c : extension) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (extension == ".gfa") write_time('f', guestPath);
}

void note_pair(uint64_t vs, uint64_t ps) {
    if (!enabled()) return;
    static std::set<std::pair<uint64_t, uint64_t>> seen;  // render thread only
    if (!seen.insert({vs, ps}).second) return;
    char text[40];
    snprintf(text, sizeof text, "%llx %llx", static_cast<unsigned long long>(vs), static_cast<unsigned long long>(ps));
    write_time('n', text);
}

void add_stall(uint64_t nanoseconds) { stalledNs += nanoseconds; }

}  // namespace gfxvk::precord
