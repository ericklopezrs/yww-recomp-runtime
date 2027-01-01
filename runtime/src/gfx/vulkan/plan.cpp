// The list of pipelines to prepare (game_shaders.h, build_plan).
//
// Models are FRES files (.bfres, usually inside .gfa archives). Each of their materials names a shader
// archive, a shading model, its static option values, the vertex attributes it assigns and its render
// state. From that and the shading model's option table in content/shader/YsShader/Ys*.bfsha come the
// programs the material can use. What a material does not say is tried out: every value of the dynamic
// options, one or two extra vertex semantics, and the states of the opaque and depth-only passes. The
// programs no material can name (.gsh files, stream-out, the yarn shaders) are prepared entirely.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <thread>

#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "game_shaders.h"

namespace gfxvk::prep {
namespace {

namespace fs = std::filesystem;

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
uint32_t le32(const uint8_t* p) { return uint32_t(p[3]) << 24 | p[2] << 16 | p[1] << 8 | p[0]; }

// Bounds-checked reads of a big-endian NintendoWare file. A read outside it throws: the file (or the
// shading model) is then skipped.
struct File {
    const uint8_t* d;
    size_t n;
    void need(size_t i, size_t size) const {
        if (i > n || size > n - i) throw std::out_of_range("truncated");
    }
    uint32_t u(size_t i) const { need(i, 4); return be32(d + i); }
    uint32_t h(size_t i) const { need(i, 2); return uint32_t(d[i]) << 8 | d[i + 1]; }
    uint8_t b(size_t i) const { need(i, 1); return d[i]; }
    // self-relative offset; 0 stays 0
    size_t rel(size_t i) const {
        const int32_t v = int32_t(u(i));
        return v ? size_t(int64_t(i) + v) : 0;
    }
    std::string cstr(size_t at) const {
        need(at, 1);
        const void* end = std::memchr(d + at, 0, n - at);
        if (!end) throw std::out_of_range("unterminated string");
        return std::string(reinterpret_cast<const char*>(d + at), static_cast<const char*>(end));
    }
    std::string str(size_t i) const {
        const size_t p = rel(i);
        return p ? cstr(p) : std::string();
    }
    // the entries of the dictionary at `p`: name and value offset
    std::vector<std::pair<std::string, size_t>> dictionary(size_t p) const {
        std::vector<std::pair<std::string, size_t>> out;
        const uint32_t count = u(p + 4);
        if (count > 0x10000) throw std::out_of_range("dictionary");
        for (uint32_t k = 1; k <= count; k++) out.push_back({str(p + 8 + 16 * k + 8), rel(p + 8 + 16 * k + 12)});
        return out;
    }
    std::vector<std::pair<std::string, size_t>> dict(size_t i) const {
        const size_t p = rel(i);
        return p ? dictionary(p) : std::vector<std::pair<std::string, size_t>>{};
    }
};

// What one shape and its material ask of the shaders
struct Use {
    std::string model;                       // shading model
    std::map<std::string, std::string> options;
    std::vector<std::string> assigned;       // shader attributes the material assigns
    std::vector<std::string> attributes;     // vertex attributes of the shape
    uint32_t depth = 0, blend = 0, alpha = 0, skin = 0, control = 0;
    auto key() const { return std::tie(model, options, assigned, attributes, depth, blend, alpha, skin, control); }
    bool operator<(const Use& o) const { return key() < o.key(); }
};

void parse_fres(const uint8_t* d, size_t n, std::set<Use>& uses) {
    const File f{d, n};
    for (const auto& [modelName, model] : f.dict(0x20)) {
        std::vector<std::pair<Use, bool>> materials;
        for (const auto& [name, material] : f.dict(model + 0x18)) {
            Use use;
            const size_t state = f.rel(material + 0x20), assign = f.rel(material + 0x24);
            if (state && assign) {
                const uint32_t depthControl = f.u(state + 8), alphaControl = f.u(state + 12),
                               colorControl = f.u(state + 20);
                use.depth = (depthControl >> 1) & 1;
                use.blend = (colorControl >> 8) & 1;
                use.alpha = alphaControl & 0xF;
                use.control = use.blend ? f.u(state + 28) : 0;  // CB_BLEND0_CONTROL
                use.model = f.str(assign + 4);
                for (const auto& [a, value] : f.dict(assign + 16)) use.assigned.push_back(a);
                for (const auto& [option, value] : f.dict(assign + 24)) use.options[option] = f.cstr(value);
            }
            materials.push_back({std::move(use), state && assign});
        }
        for (const auto& [shapeName, shape] : f.dict(model + 0x14)) {
            const uint32_t index = f.h(shape + 0xE);
            if (index >= materials.size() || !materials[index].second) continue;
            Use use = materials[index].first;
            const size_t vertices = f.rel(shape + 0x20);
            for (const auto& [a, value] : f.dict(vertices + 0x14)) use.attributes.push_back(a);
            use.skin = f.b(shape + 0x16);
            std::sort(use.assigned.begin(), use.assigned.end());
            std::sort(use.attributes.begin(), use.attributes.end());
            uses.insert(std::move(use));
        }
    }
}

// the models of one file of content/
std::set<Use> file_uses(const fs::path& path) {
    std::set<Use> uses;
    const Bytes d = read_file(path.string());
    if (d.size() < 0x30) return uses;
    auto fres = [&](const uint8_t* p, size_t size) {
        if (size < 0x30 || std::memcmp(p, "FRES", 4)) return;
        try {
            parse_fres(p, size, uses);
        } catch (const std::exception&) {}
    };
    if (std::memcmp(d.data(), "GFAC", 4)) {
        fres(d.data(), d.size());
        return uses;
    }
    Bytes inner;
    if (!gfac_inflate(d, inner)) return uses;
    const char* magic = "GFCP";
    const size_t at = std::search(d.begin(), d.end(), magic, magic + 4) - d.begin();
    const uint32_t count = le32(&d[0x2C]);
    for (uint32_t i = 0; i < count && 0x40 + 16 * size_t(i) <= d.size(); i++) {
        const uint32_t size = le32(&d[0x30 + 16 * i + 8]), offset = le32(&d[0x30 + 16 * i + 12]);
        if (offset >= at && size_t(offset - at) + size <= inner.size()) fres(inner.data() + (offset - at), size);
    }
    return uses;
}

struct Option {
    std::string name;
    bool dynamic;
    uint32_t standard, word, shift, mask;
    std::vector<std::string> choices;
};
struct Variation {
    size_t entry;  // of the program table, in the archive
    std::map<std::string, std::string> dynamic;
};
struct ShadingModel {
    std::vector<Option> options;
    std::map<std::vector<std::string>, std::vector<Variation>> programs;  // by static option values
    std::map<std::string, uint32_t> locations;                           // vertex attribute -> location
};
using Library = std::map<std::string, ShadingModel>;

Library parse_library(const Bytes& data) {
    Library models;
    const File f{data.data(), data.size()};
    // the shading models and their program counts, from the program table entries
    std::map<size_t, uint32_t> found;
    for (size_t x = 0x34; x + 0x18 <= f.n; x += 4) {
        if (!f.u(x)) continue;
        const int64_t t = int64_t(x) + int32_t(f.u(x));
        if (t < 0 || t + 24 >= int64_t(f.n) || f.u(size_t(t)) != 0x02010000) continue;
        const int64_t m = int64_t(x + 0x14) + int32_t(f.u(x + 0x14));
        if (m > 0 && m + 0x60 < int64_t(f.n)) found[size_t(m)]++;
    }
    for (const auto& [m, count] : found) try {
        const std::string name = f.str(m + 0x24);
        if (name.rfind("Ys", 0) && name.rfind("sample", 0)) continue;
        ShadingModel model;
        uint32_t words = 1;
        for (int dynamic : {0, 1}) {
            const size_t at = m + (dynamic ? 0x34 : 0x2C);
            if (!f.rel(at + 4)) continue;
            for (const auto& [option, e] : f.dictionary(f.rel(at + 4))) {
                Option o{option, dynamic != 0, f.b(e + 1), f.b(e + 6), f.b(e + 7), f.u(e + 8), {}};
                for (const auto& [choice, value] : f.dictionary(f.rel(e + 0x10))) o.choices.push_back(choice);
                words = std::max(words, o.word + 1);
                model.options.push_back(std::move(o));
            }
        }
        const size_t keys = f.rel(m + 0x5C), table = f.rel(m + 0x58);
        for (uint32_t i = 0; i < count; i++) {
            std::vector<std::string> statics;
            Variation variation{table + 76 * i + 0x34, {}};
            for (const Option& o : model.options) {
                const uint32_t key = f.u(keys + 4 * (size_t(words) * i + o.word));
                const uint32_t choice = o.shift < 32 ? (key & o.mask) >> o.shift : 0;
                if (choice >= o.choices.size()) throw std::out_of_range("option choice");
                if (o.dynamic) variation.dynamic[o.name] = o.choices[choice];
                else statics.push_back(o.choices[choice]);
            }
            model.programs[std::move(statics)].push_back(std::move(variation));
        }
        const size_t attributes = f.rel(m + 0x3C);
        const auto names = f.dictionary(f.rel(m + 0x40));
        for (size_t i = 0; i < names.size(); i++) model.locations[names[i].first] = f.b(attributes + 4 * i + 3);
        models[name] = std::move(model);
    } catch (const std::exception&) {}
    return models;
}

// One program of an archive, with what its material says about how it is drawn
struct MaterialJob {
    std::string archive;
    size_t entry;
    std::vector<uint32_t> assigned, attributes;  // vertex attribute locations
    uint32_t depth, blend, alpha, control;
    auto key() const { return std::tie(archive, entry, assigned, attributes, depth, blend, alpha, control); }
    bool operator<(const MaterialJob& o) const { return key() < o.key(); }
};

// The programs a material can use: those with its static option values, or with the nearest ones when
// no program has them (the game changes some options of a material itself).
std::map<MaterialJob, std::set<uint32_t>> material_jobs(const std::map<Use, std::set<uint32_t>>& uses,
                                                       const std::map<std::string, Library>& libraries) {
    struct Match { const std::string* archive; const std::vector<Variation>* programs; const ShadingModel* model; };
    std::map<std::pair<std::string, std::map<std::string, std::string>>, std::vector<Match>> resolved;
    std::map<MaterialJob, std::set<uint32_t>> jobs;
    for (const auto& [use, files] : uses) {
        auto [it, fresh] = resolved.try_emplace({use.model, use.options});
        if (fresh) {
            std::vector<Match> exact, nearest;
            size_t best = 99;
            for (const auto& [archive, library] : libraries) {
                const auto found = library.find(use.model);
                if (found == library.end()) continue;
                const ShadingModel& model = found->second;
                std::vector<std::string> wanted;
                for (const Option& o : model.options) {
                    if (o.dynamic) continue;
                    const auto value = use.options.find(o.name);
                    wanted.push_back(value != use.options.end() ? value->second
                                     : o.standard < o.choices.size() ? o.choices[o.standard] : std::string());
                }
                if (const auto p = model.programs.find(wanted); p != model.programs.end()) {
                    exact.push_back({&archive, &p->second, &model});
                    continue;
                }
                for (const auto& [values, programs] : model.programs) {
                    size_t distance = 0;
                    for (size_t i = 0; i < values.size() && i < wanted.size(); i++) distance += values[i] != wanted[i];
                    if (distance < best) best = distance, nearest.clear();
                    if (distance == best) nearest.push_back({&archive, &programs, &model});
                }
            }
            it->second = exact.empty() ? std::move(nearest) : std::move(exact);
        }
        for (const Match& match : it->second) {
            auto locations = [&](const std::vector<std::string>& names) {
                std::set<uint32_t> out;
                for (const auto& name : names)
                    if (const auto at = match.model->locations.find(name); at != match.model->locations.end())
                        out.insert(at->second);
                return std::vector<uint32_t>(out.begin(), out.end());
            };
            const std::vector<uint32_t> assigned = locations(use.assigned), attributes = locations(use.attributes);
            const std::string skin = std::to_string(use.skin);
            bool hasSkin = false;
            for (const Variation& v : *match.programs) {
                const auto s = v.dynamic.find("skinning_size");
                hasSkin |= s != v.dynamic.end() && s->second == skin;
            }
            const std::string wanted = hasSkin ? skin : "-1";
            for (const Variation& v : *match.programs) {
                const auto s = v.dynamic.find("skinning_size");
                if (s != v.dynamic.end() && s->second != wanted) continue;
                jobs[{*match.archive, v.entry, assigned, attributes, use.depth, use.blend, use.alpha,
                      use.control}].insert(
                    files.begin(), files.end());
            }
        }
    }
    return jobs;
}

// One program table entry of an archive: its stages and the model's attribute locations
struct Entry {
    const Stage* vs = nullptr;
    const Stage* ps = nullptr;
    std::vector<uint32_t> locations;
};

// the body of parse_fsha (game_shaders.cpp) for one entry, with the register list as stored
Entry read_entry(const Bytes& file, size_t x, Content& content) {
    const File f{file.data(), file.size()};
    struct Record { const uint8_t* code; size_t size; const uint8_t* list; size_t listSize; };
    auto record = [&](size_t at, uint32_t stage, Record& out) {
        if (!at || f.u(at) != (stage << 24 | 0x010000)) return false;
        const size_t size = f.u(at + 8), listSize = f.u(at + 12), code = f.rel(at + 16), list = f.rel(at + 20);
        f.need(code, size);
        f.need(list, listSize);
        out = {f.d + code, size, f.d + list, listSize};
        return true;
    };
    Entry out;
    Record v, p;
    if (!record(f.rel(x), 2, v)) return out;
    const bool hasPixel = f.u(x + 12) && record(f.rel(x + 12), 5, p);
    const size_t model = f.rel(x + 0x14), entry = x - 0x34;
    std::map<int, int> vertexDims, pixelDims;
    const uint32_t samplers = f.b(model + 9);
    const size_t types = f.rel(model + 0x44), units = f.rel(entry + 0x2C);
    for (uint32_t s = 0; s < samplers; s++) {
        const int dim = latte_dim(f.b(types + 8 * s + 1));
        if (dim == 1) continue;
        if (f.b(units + 4 * s) < 18) vertexDims[f.b(units + 4 * s)] = dim;
        if (f.b(units + 4 * s + 2) < 18) pixelDims[f.b(units + 4 * s + 2)] = dim;
    }
    out.vs = content.add(true, v.code, v.size, pm4(v.list, v.listSize), vertexDims);
    if (hasPixel) out.ps = content.add(false, p.code, p.size, pm4(p.list, p.listSize), pixelDims);
    const uint32_t attributes = f.b(model + 8);
    const size_t table = f.rel(model + 0x3C);
    for (uint32_t a = 0; a < attributes; a++) out.locations.push_back(f.b(table + 4 * a + 3));
    return out;
}

// the vertex stage with semantics added after the listed ones
Stage with_locations(const Stage& stage, const std::vector<uint32_t>& locations) {
    const uint32_t semantic0 = mmSQ_VTX_SEMANTIC_0 - 0xA000;
    Stage out = stage;
    uint32_t slots = 0;
    while (slots < 32 && out.regs.count(semantic0 + slots)) slots++;
    std::set<uint32_t> have;
    for (uint32_t i = 0; i < slots; i++) have.insert(out.regs[semantic0 + i]);
    for (uint32_t location : locations)
        if (!have.count(location) && slots < 32) out.regs[semantic0 + slots++] = location;
    return out;
}

// none, the material's, the shape's, any one, two or all of the locations the register list lacks
std::vector<std::vector<uint32_t>> additions(const MaterialJob& job, const Entry& e) {
    std::set<uint32_t> absent(e.locations.begin(), e.locations.end());
    for (const auto& [r, v] : e.vs->regs)
        if (r >= mmSQ_VTX_SEMANTIC_0 - 0xA000 && r < mmSQ_VTX_SEMANTIC_0 - 0xA000 + 32) absent.erase(v);
    const std::vector<uint32_t> more(absent.begin(), absent.end());
    std::vector<std::vector<uint32_t>> sets{{}, job.assigned, job.attributes};
    for (size_t i = 0; i < more.size(); i++) {
        sets.push_back({more[i]});
        for (size_t j = i + 1; j < more.size(); j++) sets.push_back({more[i], more[j]});
    }
    if (more.size() > 2) sets.push_back(more);
    return sets;
}

}  // namespace

const Bytes& Plan::program(bool vertex, uint64_t hash) const {
    for (const Content* c : {&all, &materials, &fixed}) {
        const auto found = c->programs[vertex].find(hash);
        if (found != c->programs[vertex].end()) return found->second;
    }
    throw std::runtime_error("program not found");
}

bool build_plan(const std::string& content, Plan& plan, void (*progress)(const char*), bool (*cancelled)()) {
    // ---- the programs
    progress("reading the shader archives");
    std::map<std::string, Bytes> archives;
    std::map<std::string, Library> libraries;
    Content material;  // what Ys*.bfsha hold, to tell them from the other programs
    for (const auto& e : fs::directory_iterator(content + "/shader/YsShader")) {
        const std::string name = e.path().stem().string();
        if (name.rfind("Ys", 0) || e.path().extension() != ".bfsha") continue;
        Bytes d = read_file(e.path().string());
        scan(d, material);
        libraries[name] = parse_library(d);
        archives[name] = std::move(d);
    }
    if (libraries.empty()) throw std::runtime_error("no Ys*.bfsha in " + content + "/shader/YsShader");
    load_content(content, plan.all);
    if (cancelled()) return false;

    // ---- the materials
    progress("reading the models' materials");
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(content))
        if (e.is_regular_file() && (e.path().extension() == ".gfa" || e.path().extension() == ".bfres"))
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::vector<std::set<Use>> perFile(files.size());
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> threads;
        for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency()); k++)
            threads.emplace_back([&] {
                for (size_t i; (i = next++) < files.size() && !cancelled();) perFile[i] = file_uses(files[i]);
            });
        for (auto& t : threads) t.join();
    }
    if (cancelled()) return false;
    std::map<Use, std::set<uint32_t>> uses;
    for (size_t i = 0; i < perFile.size(); i++)
        for (const Use& use : perFile[i]) uses[use].insert(uint32_t(i));
    const auto jobs = material_jobs(uses, libraries);
    plan.jobs = jobs.size();

    // ---- the pipelines
    std::map<std::tuple<uint64_t, uint64_t, DriverState>, size_t> made;
    std::vector<std::set<uint32_t>> users;
    auto add = [&](const Stage* vs, const Stage* ps, uint32_t alpha, uint64_t vh, uint64_t ph,
                   const DriverState& state, const std::set<uint32_t>* from) {
        auto [it, fresh] = made.try_emplace({vh, ph, state}, plan.items.size());
        if (fresh) {
            plan.items.push_back({vs, ps, alpha, state, vh, ph});
            users.emplace_back();
        }
        if (from) users[it->second].insert(from->begin(), from->end());
        else plan.items[it->second].uses = ~0u;
    };
    std::set<std::tuple<uint64_t, uint64_t, uint64_t, DriverState>> geometryMade;
    std::map<std::string, uint64_t> done;  // stage and registers -> GLSL hash
    auto glsl = [&](const std::string& id, const Stage& stage, bool vertex, const Input& in) {
        auto [it, fresh] = done.try_emplace(id, 0);
        if (fresh) {
            const std::string text = translate(vertex, plan.program(vertex, stage.program), stage.program, in);
            if (text.empty()) plan.failedTranslations++;
            else it->second = text_hash(text);
            if (done.size() % 250 == 0) {
                char line[96];
                snprintf(line, sizeof line, "translating shaders: %zu", done.size());
                progress(line);
            }
        }
        return it->second;
    };
    auto id = [](const Stage& s) {
        std::string k = std::to_string(s.program);
        for (const auto& [r, v] : s.regs) k += ' ' + std::to_string(r) + ':' + std::to_string(v);
        for (const auto& [u, d] : s.dims) k += " t" + std::to_string(u) + ':' + std::to_string(d);
        return k;
    };

    // the fixed set: every pair no material shader archive holds
    progress("translating shaders");
    for (const auto& [v, p] : plan.all.pairs) {
        if (material.programs[1].count(v->program)) continue;
        const Bytes& vc = plan.all.programs[1].at(v->program);
        const Stage* a = plan.fixed.add(true, vc.data(), vc.size(), v->regs, v->dims, v->listed);
        const Stage* b = nullptr;
        if (p) {
            const Bytes& pc = plan.all.programs[0].at(p->program);
            b = plan.fixed.add(false, pc.data(), pc.size(), p->regs, p->dims);
        }
        plan.fixed.pair(a, b);
    }
    // the pairs are sets of pointers: walk them in an order that is the same in every run
    std::vector<std::pair<std::string, std::pair<const Stage*, const Stage*>>> fixedPairs;
    for (const auto& pair : plan.fixed.pairs)
        fixedPairs.push_back({id(*pair.first) + '|' + (pair.second ? id(*pair.second) : ""), pair});
    std::sort(fixedPairs.begin(), fixedPairs.end());
    for (const auto& [name, pair] : fixedPairs) {
        if (cancelled()) return false;
        const auto [v, p] = pair;
        const uint64_t vh = glsl("v" + name, *v, true, prepared_input(*v, p, true, 0));
        if (!vh) continue;
        if (!p) {
            add(v, nullptr, 0, vh, 0, DriverState{}, nullptr);
            continue;
        }
        const auto mask = p->regs.find(mmCB_SHADER_MASK - 0xA000);
        for (uint32_t alpha : {0u, 8u | 4u, 8u | 6u}) {
            const uint64_t ph = glsl("p" + id(*p) + " a" + std::to_string(alpha), *p, false,
                                     prepared_input(*p, nullptr, false, alpha));
            if (!ph) continue;
            // no material says how these blend: over, over in alpha too, and additive (what a
            // recorded run used)
            for (DriverState s : guesses(mask == p->regs.end() ? 0 : mask->second, 2))
                for (uint32_t control : {kBlendOver, 0x00000504u, 0x00000104u}) {
                    s.control = s.blend ? control : 0;
                    add(v, p, alpha, vh, ph, s, nullptr);  // states without blending are one
                }
        }
    }
    plan.fixedItems = plan.items.size();

    // the materials' programs
    std::map<std::pair<std::string, size_t>, Entry> entries;
    std::deque<Stage> widened;
    std::map<std::string, const Stage*> widenedById;
    for (const auto& [job, from] : jobs) {
        if (cancelled()) return false;
        auto [it, fresh] = entries.try_emplace({job.archive, job.entry});
        if (fresh) try {
            it->second = read_entry(archives.at(job.archive), job.entry, plan.materials);
        } catch (const std::exception&) {}
        const Entry& e = it->second;
        if (!e.vs) continue;
        uint64_t ph = 0;
        uint32_t mask = 0;
        std::string linkage;
        if (e.ps) {
            ph = glsl("p" + id(*e.ps) + " a" + std::to_string(job.alpha), *e.ps, false,
                      prepared_input(*e.ps, nullptr, false, job.alpha));
            const auto m = e.ps->regs.find(mmCB_SHADER_MASK - 0xA000);
            mask = m == e.ps->regs.end() ? 0 : m->second;
            linkage = id(*e.ps);
            if (!ph) continue;
        }
        for (const auto& extra : additions(job, e)) {
            const Stage v = with_locations(*e.vs, extra);
            const std::string name = id(v);
            auto [kept, isNew] = widenedById.try_emplace(name, nullptr);
            if (isNew) widened.push_back(v), kept->second = &widened.back();
            const uint64_t vh = glsl("v" + name + '|' + linkage, v, true,
                                     prepared_input(v, e.ps, true, 0));
            if (!vh) continue;
            std::vector<DriverState> states;
            if (!e.ps) {
                states.push_back(DriverState{});
            } else {
                DriverState own = guesses(mask, 0)[0];
                own.depthTest = job.depth;
                own.blend = job.blend ? own.defined : 0;
                own.control = job.control;
                states.push_back(own);
                DriverState opaque = own, depthOnly;
                opaque.depthTest = 1;
                opaque.blend = 0;
                opaque.control = 0;
                depthOnly.depthTest = 1;
                if (!(opaque == own)) states.push_back(opaque);
                if (own.count) states.push_back(depthOnly);
            }
            for (const DriverState& s : states) add(kept->second, e.ps, job.alpha, vh, ph, s, &from);
        }
    }
    plan.materials.widened = std::move(widened);

    // programs with a geometry shader, all of them: few, and their materials are not followed
    const size_t geometryFirst = plan.items.size();
    for (const auto& [name, geometry] : plan.all.geometry) {
        if (cancelled()) return false;
        Input in = geometry_input(geometry);
        auto textures = [&](const Stage& stage) {
            for (uint32_t u = 0; u < 18; u++) {
                const auto dim = stage.dims.find(int(u));
                in.textures[u * 7] = dim == stage.dims.end() ? 1 : dim->second;
            }
            return in;
        };
        uint32_t ring = 0;
        const std::string vs = translate(true, plan.program(true, geometry.vs->program), geometry.vs->program,
                                         textures(*geometry.vs), &ring);
        const std::string gs = translate_geometry(plan.all.geometryPrograms.at(geometry.gs.program), geometry.gs.program,
                                                  plan.all.geometryPrograms.at(geometry.copy), textures(geometry.gs), ring);
        if (vs.empty() || gs.empty() || !geometry.ps) {
            plan.failedTranslations += geometry.ps != nullptr;
            continue;
        }
        const auto mask = geometry.ps->regs.find(mmCB_SHADER_MASK - 0xA000);
        for (uint32_t alpha : {0u, 8u | 4u, 8u | 6u}) {
            const uint64_t ph = glsl("p" + id(*geometry.ps) + " a" + std::to_string(alpha), *geometry.ps, false,
                                     prepared_input(*geometry.ps, nullptr, false, alpha));
            if (!ph) continue;
            // opaque, blended (over) and depth only, with and without depth test
            for (const DriverState& state : guesses(mask == geometry.ps->regs.end() ? 0 : mask->second, 2)) {
                PlanItem item{geometry.vs, geometry.ps, alpha, state, text_hash(vs), ph};
                item.geometry = &geometry;
                item.gh = text_hash(gs);
                if (geometryMade.insert({item.vh, item.gh, item.ph, state}).second) plan.items.push_back(item);
            }
        }
    }
    plan.geometryItems = plan.items.size() - geometryFirst;

    // the fixed set first, then what most of the game's files ask for
    for (size_t i = geometryFirst; i < plan.items.size(); i++) plan.items[i].uses = ~0u;
    for (size_t i = plan.fixedItems; i < geometryFirst; i++) plan.items[i].uses = uint32_t(users[i].size());
    std::stable_sort(plan.items.begin(), plan.items.end(),
                     [](const PlanItem& a, const PlanItem& b) { return a.uses > b.uses; });
    return true;
}

}  // namespace gfxvk::prep
