// How much of a recorded run (WWHD_PIPELINE_RECORD, gfx/vulkan/pipeline_record.h) could have been
// prepared from the game files alone.
//
//   shader_coverage <content folder> <record folder>
//   shader_coverage <content folder> --cache <spirv.bin>   (GLSL only, against a disk cache)
//
//
// It also reports how much of the run the preparation's own list (materials + fixed set, plan.cpp)
// would have had.
//
// "Prepared" is built from content/ only: every VS-PS pair of the .bfsha program tables and .gsh files,
// stream-out vertex shaders, the registers stored with them, and a few fixed guesses (below). Nothing
// from the record is used to build it. A pipeline is a hit when both GLSL texts are identical to
// prepared ones and the state the driver compiles against is in the guessed set.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/Core/LatteShader.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompiler.h"
#include "Cafe/HW/Latte/Renderer/Vulkan/VulkanRenderer.h"
#include "gfx/area_sample.h"
#include "gfx/vulkan/game_shaders.h"
#include "gfx/vulkan/pipeline_record.h"
#include "util/helpers/StringBuf.h"

std::unique_ptr<Renderer> g_renderer;
void cemu_shim_log(const std::string&) {}

namespace fs = std::filesystem;
namespace precord = gfxvk::precord;
using namespace gfxvk::prep;

namespace {

// ------------------------------------------------------------ explaining misses

std::vector<std::string> differences(bool vertex, const Input& a, const Input& b) {
    std::vector<std::string> out;
    auto range = [&](const char* name, uint32_t reg, uint32_t count, uint32_t mask) {
        for (uint32_t i = 0; i < count; i++)
            if ((a.context[reg - 0xA000 + i] & mask) != (b.context[reg - 0xA000 + i] & mask)) {
                out.push_back(name);
                return;
            }
    };
    if (vertex) {
        range("vertex semantics", mmSQ_VTX_SEMANTIC_0, 32, ~0u);
        range("SPI_VS_OUT_ID", mmSPI_VS_OUT_ID_0, 10, ~0u);
        range("viewport transform", Latte::REGADDR::PA_CL_VTE_CNTL, 1, 0x15);
        range("DX clip space", Latte::REGADDR::PA_CL_CLIP_CNTL, 1, 1u << 19);
        range("stream-out", mmVGT_STRMOUT_EN, 1, ~0u);
        if ((a.primitive & 0x3F) != (b.primitive & 0x3F) && ((a.primitive & 0x3F) == 1 || (b.primitive & 0x3F) == 1))
            out.push_back("point primitive");
    } else {
        range("alpha test", Latte::REGADDR::SX_ALPHA_TEST_CONTROL, 1, 0xF);
        range("point sprite", mmSPI_INTERP_CONTROL_0, 1, 2);
        range("CB_SHADER_MASK", mmCB_SHADER_MASK, 1, ~0u);
    }
    range("SPI_PS_IN_CONTROL", mmSPI_PS_IN_CONTROL_0, 1, 0x03FFFD3Fu);
    range("SPI_PS_INPUT_CNTL", mmSPI_PS_INPUT_CNTL_0, std::min<uint32_t>(a.context[mmSPI_PS_IN_CONTROL_0 - 0xA000] & 0x3F, 32), 0x14FF);
    for (uint32_t u = 0; u < 18; u++)
        if ((a.textures[u * 7] & 7) != (b.textures[u * 7] & 7)) {
            out.push_back("texture dimension");
            break;
        }
    for (uint32_t u = 0; u < 18; u++)
        if (((a.textures[u * 7 + 4] >> 8 & 3) == 1) != ((b.textures[u * 7 + 4] >> 8 & 3) == 1)) {
            out.push_back("integer texture");
            break;
        }
    return out;
}

std::string explain(const Prepared& prepared, const precord::ShaderRecord& r) {
    const auto it = prepared.inputs[r.vertex].find(r.programHash);
    if (it == prepared.inputs[r.vertex].end()) return "no translation of this program";
    Input real{r.context, r.textures, r.primitive};
    std::vector<std::string> best;
    size_t least = ~size_t{0};
    for (const Input& candidate : it->second) {
        auto d = differences(r.vertex, real, candidate);
        if (d.size() < least) least = d.size(), best = d;
    }
    if (best.empty()) return "no register difference found";
    std::string out = best[0];
    for (size_t i = 1; i < best.size(); i++) out += " + " + best[i];
    return out;
}

double percent(size_t a, size_t b) { return b ? 100.0 * double(a) / double(b) : 0; }

// ------------------------------------------------------------ reports

int report_cache(const Prepared& prepared, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    const Bytes d((std::istreambuf_iterator<char>(f)), {});
    if (d.size() < 40 || std::memcmp(d.data(), "WWVKSC02", 8)) {
        fprintf(stderr, "not a shader cache: %s\n", path.c_str());
        return 1;
    }
    size_t at = 40, total[2] = {}, hits[2] = {};
    for (uint32_t i = 0; i < le(&d[32]) && at + 20 <= d.size(); i++) {
        const bool vertex = le(&d[at + 8]) != 0;
        const size_t source = le(&d[at + 12]), words = le(&d[at + 16]);
        at += 20;
        if (at + source + words * 4 > d.size()) break;
        total[vertex]++;
        hits[vertex] += prepared.shaders[vertex].count(hash_bytes(&d[at], source));
        at += source + words * 4;
    }
    for (int v : {1, 0})
        printf("cached %s: %zu of %zu GLSL texts are among the prepared ones (%.1f%%)\n", v ? "VS" : "PS", hits[v],
               total[v], percent(hits[v], total[v]));
    return 0;
}

int report(const Content& content, const Prepared& prepared, const std::string& folder) {
    std::map<uint64_t, precord::ShaderRecord> shaders[2];
    for (const auto& e : fs::directory_iterator(folder + "/shaders")) {
        const std::string name = e.path().filename().string();
        if (e.path().extension() != ".rec" || name.size() < 19) continue;
        precord::ShaderRecord r;
        if (precord::read_shader(e.path().string(), r))
            shaders[r.vertex].emplace(std::strtoull(name.c_str() + 3, nullptr, 16), std::move(r));
    }
    // this program's translation is only worth something if it gives the runtime's GLSL
    size_t checked = 0, same = 0;
    for (int v : {0, 1})
        for (const auto& [key, r] : shaders[v]) {
            const auto it = content.programs[v].find(r.programHash);
            if (it == content.programs[v].end()) continue;
            checked++;
            same += translate(v, it->second, r.programHash, {r.context, r.textures, r.primitive}) == r.glsl;
        }
    printf("self check: %zu of %zu recorded shaders translate here to the recorded GLSL\n", same, checked);
    if (same != checked)
        printf("WARNING: the rest differ, so their misses below may be this program's fault "
               "(was the run made with WWHD_VK_GENERIC_FETCH=1?)\n");

    std::ifstream lines(folder + "/pipelines.txt");
    std::set<std::tuple<uint64_t, uint64_t, DriverState>> pipelines;
    std::string line;
    size_t unreadable = 0;
    while (std::getline(lines, line)) {
        precord::PipelineRecord r;
        if (!precord::parse_line(line, r)) {
            unreadable++;
            continue;
        }
        pipelines.insert({r.vs, r.ps, r.ps ? driver_state(r) : DriverState{}});
    }
    if (unreadable) printf("%zu unreadable lines in pipelines.txt\n", unreadable);
    if (pipelines.empty()) {
        fprintf(stderr, "no pipelines recorded in %s\n", folder.c_str());
        return 1;
    }

    const char* levels[] = {"1 state per pair (opaque, depth test on)", "4 states (blend x depth test)",
                            "4 states + no color target"};
    std::map<std::string, size_t> misses, causes, states;
    size_t shadersHit = 0, hits[3] = {}, fromList[3] = {}, unrecorded = 0;
    std::set<std::tuple<uint64_t, uint64_t, DriverState>> used[3];
    for (const auto& [vsKey, psKey, state] : pipelines) {
        const auto v = shaders[1].find(vsKey);
        const auto p = shaders[0].find(psKey);
        if (v == shaders[1].end() || (psKey && p == shaders[0].end())) {
            unrecorded++;
            continue;
        }
        const precord::ShaderRecord& vs = v->second;
        const precord::ShaderRecord* ps = psKey ? &p->second : nullptr;
        const uint64_t vh = text_hash(vs.glsl), ph = ps ? text_hash(ps->glsl) : 0;
        if (ps) states[state.text()]++;
        if (!content.programs[1].count(vs.programHash)) misses["VS program not in content/"]++;
        else if (ps && !content.programs[0].count(ps->programHash)) misses["PS program not in content/"]++;
        else if (!prepared.pairs.count({vh, ph})) {
            const bool vsText = prepared.shaders[1].count(vh), psText = !ps || prepared.shaders[0].count(ph);
            if (!prepared.programPairs.count({vs.programHash, ps ? ps->programHash : 0}))
                misses["VS-PS pair not in the program tables"]++;
            else if (!vsText || !psText) {
                misses[!vsText && !psText ? "both GLSL differ" : !vsText ? "VS GLSL differs" : "PS GLSL differs"]++;
                if (!vsText) causes["VS: " + explain(prepared, vs)]++;
                if (!psText) causes["PS: " + explain(prepared, *ps)]++;
            } else {
                misses["both GLSL prepared, but not with each other"]++;
            }
        } else {
            shadersHit++;
            bool any = false;
            for (int level = 0; level < 3; level++) {
                bool hit = !ps;
                if (ps) {
                    const auto g = guesses(prepared.outputs.at({vh, ph}), level);
                    hit = std::find(g.begin(), g.end(), state) != g.end();
                }
                if (hit) {
                    hits[level]++;
                    fromList[level] += prepared.listed.count({vh, ph});
                    used[level].insert({vh, ph, state});
                    any = true;
                }
            }
            if (!any) misses["shaders exact, state not guessed: " + state.text()]++;
        }
    }
    const size_t total = pipelines.size() - unrecorded;
    printf("\nrecorded: %zu VS, %zu PS, %zu pipelines that differ in what the driver compiles", shaders[1].size(),
           shaders[0].size(), pipelines.size());
    if (unrecorded) printf(" (%zu without their shaders, ignored)", unrecorded);
    printf("\nboth shaders exact and paired: %zu of %zu (%.1f%%)\n\n", shadersHit, total, percent(shadersHit, total));
    for (int level = 0; level < 3; level++) {
        auto count = [&](const std::set<std::pair<uint64_t, uint64_t>>& pairs) {
            size_t n = 0;
            for (const auto& pair : pairs) n += pair.second ? guesses(prepared.outputs.at(pair), level).size() : 1;
            return n;
        };
        const size_t made = count(prepared.pairs);
        printf("%s\n  exact: %zu of %zu (%.1f%%)\n  prepared: %zu, of which unused: %zu (%.1f%%)\n", levels[level],
               hits[level], total, percent(hits[level], total), made, made - used[level].size(),
               percent(made - used[level].size(), made));
        printf("  only the semantic lists stored in the files: exact %zu (%.1f%%), prepared %zu\n", fromList[level],
               percent(fromList[level], total), count(prepared.listed));
    }
    auto table = [](const char* title, const std::map<std::string, size_t>& counts, size_t limit) {
        std::vector<std::pair<size_t, std::string>> sorted;
        for (const auto& [name, n] : counts) sorted.push_back({n, name});
        std::sort(sorted.rbegin(), sorted.rend());
        printf("\n%s\n", title);
        for (size_t i = 0; i < sorted.size() && i < limit; i++)
            printf("  %5zu  %s\n", sorted[i].first, sorted[i].second.c_str());
        if (sorted.empty()) printf("  none\n");
    };
    table("misses (pipelines):", misses, 20);
    table("registers behind the GLSL differences (recorded shader vs. closest prepared):", causes, 15);
    table("states recorded (pipelines):", states, 12);
    return 0;
}

// the preparation's own list against the same run
int report_plan(const std::string& contentFolder, const std::string& folder) {
    Plan plan;
    build_plan(contentFolder, plan, [](const char*) {}, [] { return false; });
    std::set<std::tuple<uint64_t, uint64_t, DriverState>> planned;
    for (const PlanItem& item : plan.items) planned.insert({item.vh, item.ph, item.state});
    std::map<uint64_t, uint64_t> text[2];  // shader key -> GLSL hash
    for (const auto& e : fs::directory_iterator(folder + "/shaders")) {
        const std::string name = e.path().filename().string();
        precord::ShaderRecord r;
        if (e.path().extension() == ".rec" && name.size() >= 19 && precord::read_shader(e.path().string(), r))
            text[r.vertex][std::strtoull(name.c_str() + 3, nullptr, 16)] = text_hash(r.glsl);
    }
    std::set<std::tuple<uint64_t, uint64_t, DriverState>> pipelines;
    std::ifstream lines(folder + "/pipelines.txt");
    for (std::string line; std::getline(lines, line);) {
        precord::PipelineRecord r;
        if (precord::parse_line(line, r)) pipelines.insert({r.vs, r.ps, r.ps ? driver_state(r) : DriverState{}});
    }
    size_t total = 0, hits = 0;
    for (const auto& [vs, ps, state] : pipelines) {
        if (!text[1].count(vs) || (ps && !text[0].count(ps))) continue;
        total++;
        hits += planned.count({text[1].at(vs), ps ? text[0].at(ps) : 0, state});
    }
    printf("\nthe preparation's list (materials + fixed set): %zu pipelines from %zu material jobs\n"
           "  would have had %zu of %zu recorded pipelines (%.1f%%)\n",
           plan.items.size(), plan.jobs, hits, total, percent(hits, total));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool cache = argc == 4 && std::string(argv[2]) == "--cache";
    if (argc != 3 && !cache) {
        fprintf(stderr, "usage: shader_coverage <content> <record folder> | <content> --cache <spirv.bin>\n");
        return 2;
    }
    try {
        g_renderer = std::make_unique<VulkanRenderer>();
        Content content;
        const size_t files = load_content(argv[1], content);
        fprintf(stderr, "read %zu files: %zu VS and %zu PS programs, %zu pairs; translating...\n", files,
                content.programs[1].size(), content.programs[0].size(), content.pairs.size());
        if (content.pairs.empty()) return 1;
        const Prepared prepared = prepare(content);
        printf("prepared from content/: %zu VS and %zu PS GLSL texts, %zu pairs (%zu translations failed)\n",
               prepared.shaders[1].size(), prepared.shaders[0].size(), prepared.pairs.size(), prepared.failed);
        if (cache) return report_cache(prepared, argv[3]);
        const int result = report(content, prepared, argv[2]);
        return result ? result : report_plan(argv[1], argv[2]);
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
