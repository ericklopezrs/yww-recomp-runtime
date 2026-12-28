// How much of a recorded run (WWHD_PIPELINE_RECORD, gfx/vulkan/pipeline_record.h) could have been
// prepared from the game files alone.
//
//   shader_coverage <content folder> <record folder>
//   shader_coverage <content folder> --cache <spirv.bin>   (GLSL only, against a disk cache)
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
#include "gfx/vulkan/pipeline_record.h"
#include "util/helpers/StringBuf.h"

std::unique_ptr<Renderer> g_renderer;
void cemu_shim_log(const std::string&) {}

namespace fs = std::filesystem;
namespace precord = gfxvk::precord;

namespace {

using Bytes = std::vector<uint8_t>;
using Regs = std::map<uint32_t, uint32_t>;  // context register offset (from 0xA000) -> value

uint32_t be(const uint8_t* p) { return uint32_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; }
uint32_t le(const uint8_t* p) { return uint32_t(p[3]) << 24 | p[2] << 16 | p[1] << 8 | p[0]; }

// the runtime's program hash (gfx/vulkan/shaders.cpp hash_bytes)
uint64_t hash_bytes(const void* bytes, size_t size) {
    uint64_t hash = 0x9E3779B97F4A7C15ull;
    const auto* p = static_cast<const uint8_t*>(bytes);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t word;
        std::memcpy(&word, p + i, 8);
        hash = (hash ^ word) * 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 32;
    }
    for (; i < size; ++i) hash = (hash ^ p[i]) * 0x100000001B3ull;
    return hash ^ (hash >> 29);
}

// ------------------------------------------------------------ content/

// The byte pair encoding of the game's GFAC archives (GFCP type 1)
Bytes unpack(const uint8_t* in, size_t n, size_t expected) {
    Bytes out;
    out.reserve(expected);
    size_t p = 0;
    uint8_t left[256], right[256], stack[512];
    while (p < n && out.size() < expected) {
        for (int i = 0; i < 256; i++) left[i] = uint8_t(i);
        int c = 0, count = in[p++];
        while (c < 256 && p < n) {
            if (count > 127) {
                c += count - 127;
                count = 0;
            }
            if (c >= 256) break;
            for (int i = 0; i <= count && c < 256 && p < n; i++, c++) {
                left[c] = in[p++];
                if (c != left[c] && p < n) right[c] = in[p++];
            }
            if (c < 256 && p < n) count = in[p++];
        }
        if (p + 2 > n) break;
        int size = in[p] << 8 | in[p + 1];
        p += 2;
        int depth = 0;
        for (;;) {
            int b;
            if (depth) b = stack[--depth];
            else {
                if (!size-- || p >= n) break;
                b = in[p++];
            }
            if (b == left[b]) out.push_back(uint8_t(b));
            else {
                if (depth > 500) return out;
                stack[depth++] = right[b];
                stack[depth++] = left[b];
            }
        }
    }
    return out;
}

struct Stage {
    uint64_t program = 0;
    Regs regs;
    std::map<int, int> dims;  // texture unit -> Latte dimension, when it is not 2D
    bool listed = false;      // some file stores exactly this register list (nothing was added to it)
};
struct Content {
    std::mutex lock;
    std::map<uint64_t, Bytes> programs[2];  // [vertex]
    std::map<std::string, Stage> stages[2];  // by content (regs, dims), so repeats are one
    std::set<std::pair<const Stage*, const Stage*>> pairs;  // vertex, pixel (null: stream-out or none)

    const Stage* add(bool vertex, const uint8_t* code, size_t size, const Regs& regs, const std::map<int, int>& dims,
                     bool listed = true) {
        Stage stage{hash_bytes(code, size), regs, dims};
        std::string id(reinterpret_cast<const char*>(&stage.program), 8);
        for (const auto& [r, v] : regs) id += std::to_string(r) + ':' + std::to_string(v) + ' ';
        for (const auto& [u, d] : dims) id += 't' + std::to_string(u) + ':' + std::to_string(d);
        std::lock_guard<std::mutex> guard(lock);
        programs[vertex].try_emplace(stage.program, code, code + size);
        Stage& kept = stages[vertex].try_emplace(std::move(id), std::move(stage)).first->second;
        kept.listed |= listed;
        return &kept;
    }
    void pair(const Stage* vs, const Stage* ps) {
        std::lock_guard<std::mutex> guard(lock);
        pairs.insert({vs, ps});
    }
};

// GX2 sampler variable type -> Latte texture dimension
int latte_dim(uint32_t type) { return type == 0 ? 0 : type == 2 ? 5 : type == 3 ? 2 : type == 4 ? 3 : 1; }

// register writes of a PM4 list (IT_SET_CONTEXT_REG)
Regs pm4(const uint8_t* p, size_t size) {
    Regs regs;
    for (size_t i = 0; i + 8 <= size;) {
        const uint32_t header = be(p + i), count = ((header >> 16) & 0x3FFF) + 1;
        if (header >> 30 != 3 || i + 4 + 4 * size_t(count) > size) break;
        if (((header >> 8) & 0xFF) == 0x69)
            for (uint32_t k = 0, first = be(p + i + 4); k + 1 < count; k++) regs[first + k] = be(p + i + 8 + 4 * k);
        i += 4 + 4 * count;
    }
    return regs;
}

// registers of a raw GX2VertexShader / GX2PixelShader structure, as GX2SetVertexShader writes them
Regs gx2_regs(const uint8_t* p, bool vertex) {
    Regs r;
    auto w = [&](int i) { return be(p + 4 * i); };
    if (vertex) {
        r[mmSPI_VS_OUT_CONFIG - 0xA000] = w(2);
        r[mmPA_CL_VS_OUT_CNTL - 0xA000] = w(14);
        for (uint32_t i = 0; i < w(3) && i < 10; i++) r[mmSPI_VS_OUT_ID_0 - 0xA000 + i] = w(4 + i);
        for (uint32_t i = 0; i < w(16) && i < 32; i++) r[mmSQ_VTX_SEMANTIC_0 - 0xA000 + i] = w(17 + i);
    } else {
        r[mmSPI_PS_IN_CONTROL_0 - 0xA000] = w(2);
        r[mmSPI_PS_IN_CONTROL_1 - 0xA000] = w(3);
        for (uint32_t i = 0; i < w(4) && i < 32; i++) r[mmSPI_PS_INPUT_CNTL_0 - 0xA000 + i] = w(5 + i);
        r[mmCB_SHADER_MASK - 0xA000] = w(37);
        r[mmCB_SHADER_CONTROL - 0xA000] = w(38);
        r[mmDB_SHADER_CONTROL - 0xA000] = w(39);
        r[mmSPI_INPUT_Z - 0xA000] = w(40);
    }
    return r;
}

// One FSHA (NintendoWare shader archive, Wii U). A program table entry points at its vertex record
// (+0x34) and pixel record (+0x40) and back at its shading model (+0x48). A record is
// {stage, 0, size, list size, program, register list}. The shading model names the vertex attributes
// and sampler types; the entry gives each sampler's texture unit.
//
// At run time some vertex shaders list semantics after the ones their register list holds: attribute
// locations of the shading model, which ones depends on what is drawn. Guessed: none, any one, any
// two, or all the locations the list lacks, in ascending order.
void parse_fsha(const uint8_t* d, size_t n, Content& content) {
    auto word = [&](size_t i) { return i + 4 <= n ? be(d + i) : 0u; };
    auto target = [&](size_t i) { return int64_t(i) + int32_t(word(i)); };
    struct Record { const uint8_t* code; size_t size; const uint8_t* list; size_t listSize; };
    auto record = [&](int64_t at, uint32_t stage, Record& out) {
        if (at < 0 || at + 24 > int64_t(n) || word(at) != (stage << 24 | 0x010000) || word(at + 4)) return false;
        const uint32_t size = word(at + 8), listSize = word(at + 12);
        const int64_t code = target(at + 16), list = target(at + 20);
        if (size < 16 || size > 0x80000 || size % 8 || listSize < 32 || listSize > 0x400 || code < 0 ||
            list < 0 || code + size > int64_t(n) || list + listSize > int64_t(n))
            return false;
        out = {d + code, size, d + list, listSize};
        return true;
    };
    for (size_t x = 0x34; x + 0x18 <= n; x += 4) {
        Record v, p;
        if (!word(x) || !record(target(x), 2, v)) continue;
        const bool hasPixel = word(x + 12) && record(target(x + 12), 5, p);
        const int64_t model = target(x + 0x14);
        if (model < 0 || model + 0x50 > int64_t(n)) continue;
        const size_t entry = x - 0x34;
        Regs vr = pm4(v.list, v.listSize), pr = hasPixel ? pm4(p.list, p.listSize) : Regs{};
        std::map<int, int> vdims, pdims;
        const uint32_t attributes = d[model + 8];
        const int64_t table = target(model + 0x3C);
        const uint32_t semantic0 = mmSQ_VTX_SEMANTIC_0 - 0xA000;
        uint32_t slots = 0;
        while (slots < 32 && vr.count(semantic0 + slots)) slots++;
        std::set<uint32_t> absent;
        if (attributes <= 32 && table >= 0 && table + 4 * int64_t(attributes) <= int64_t(n))
            for (uint32_t a = 0; a < attributes; a++) absent.insert(d[table + 4 * a + 3]);
        for (uint32_t i = 0; i < slots; i++) absent.erase(vr[semantic0 + i]);
        const std::vector<uint32_t> more(absent.begin(), absent.end());
        std::vector<std::vector<uint32_t>> additions{{}};
        for (size_t i = 0; i < more.size(); i++) {
            additions.push_back({more[i]});
            for (size_t j = i + 1; j < more.size(); j++) additions.push_back({more[i], more[j]});
        }
        if (more.size() > 2) additions.push_back(more);
        const uint32_t samplers = d[model + 9];
        const int64_t types = target(model + 0x44), units = target(entry + 0x2C);
        if (types >= 0 && units >= 0 && types + 8 * int64_t(samplers) <= int64_t(n) &&
            units + 4 * int64_t(samplers) <= int64_t(n))
            for (uint32_t s = 0; s < samplers; s++) {
                const int dim = latte_dim(d[types + 8 * s + 1]);
                if (dim == 1) continue;
                if (d[units + 4 * s] < 18) vdims[d[units + 4 * s]] = dim;
                if (d[units + 4 * s + 2] < 18) pdims[d[units + 4 * s + 2]] = dim;
            }
        const Stage* ps = hasPixel ? content.add(false, p.code, p.size, pr, pdims) : nullptr;
        for (const auto& extra : additions) {
            if (slots + extra.size() > 32) continue;
            Regs regs = vr;
            for (size_t i = 0; i < extra.size(); i++) regs[semantic0 + slots + i] = extra[i];
            content.pair(content.add(true, v.code, v.size, regs, vdims, extra.empty()), ps);
        }
    }
}

// stream-out vertex shaders are stored as raw GX2VertexShader structures, outside the program tables
void parse_streamout(const uint8_t* d, size_t n, Content& content) {
    for (size_t i = 208; i + 80 <= n; i += 4) {
        const uint32_t size = be(d + i);
        if (size < 16 || size > 0x80000 || size % 8) continue;
        const int64_t code = int64_t(i) + 4 + int32_t(be(d + i + 4));
        if (code < 0 || code % 256 || code + size > int64_t(n)) continue;
        const uint8_t* s = d + i - 208;
        if (be(s + 12) > 10 || !be(s + 64) || be(s + 64) > 32 || be(s + 4) > 1 || be(s + 272) != 1) continue;
        bool semantics = true;
        for (int q = 0; q < 32; q++)
            semantics &= be(s + 68 + 4 * q) <= 0xFF || be(s + 68 + 4 * q) == 0xFFFFFFFFu;
        if (!semantics) continue;
        Regs regs = gx2_regs(s, true);
        regs[mmVGT_STRMOUT_EN - 0xA000] = 1;
        for (int b = 0; b < 4; b++) regs[mmVGT_STRMOUT_VTX_STRIDE_0 - 0xA000 + 4 * b] = be(s + 276 + 4 * b) >> 2;
        content.pair(content.add(true, d + code, size, regs, {}), nullptr);
    }
}

// .gsh (GFD): header and program blocks; the n-th vertex shader goes with the n-th pixel shader
void parse_gfd(const uint8_t* d, size_t n, Content& content) {
    if (n < 32) return;
    size_t at = be(d + 4);
    std::vector<const Stage*> stages[2];
    const uint8_t* header[2] = {};
    size_t headerSize[2] = {};
    while (at + 32 <= n && !std::memcmp(d + at, "BLK{", 4)) {
        const uint32_t hs = be(d + at + 4), type = be(d + at + 16), size = be(d + at + 20);
        if (hs < 32 || at + hs + size > n) break;
        const uint8_t* data = d + at + hs;
        if (type == 3 && size >= 208) header[1] = data, headerSize[1] = size;
        if (type == 6 && size >= 164) header[0] = data, headerSize[0] = size;
        if ((type == 5 || type == 7) && header[type == 5]) {
            const bool vertex = type == 5;
            const uint8_t* h = header[vertex];
            const size_t hn = headerSize[vertex], samplers = vertex ? 252 : 208;
            std::map<int, int> dims;
            if (samplers + 8 <= hn) {
                const uint32_t count = be(h + samplers), table = be(h + samplers + 4) & 0xFFFFF;
                for (uint32_t s = 0; s < count && s < 18 && table + 12 * (s + 1) <= hn; s++) {
                    const uint32_t unit = be(h + table + 12 * s + 8);
                    const int dim = latte_dim(be(h + table + 12 * s + 4));
                    if (dim != 1 && unit < 18) dims[unit] = dim;
                }
            }
            stages[vertex].push_back(content.add(vertex, data, size, gx2_regs(h, vertex), dims));
        }
        at += hs + size;
        if (type == 1) break;
    }
    for (size_t i = 0; i < stages[1].size(); i++)
        content.pair(stages[1][i], i < stages[0].size() ? stages[0][i] : nullptr);
}

void scan(const Bytes& data, Content& content) {
    const uint8_t* p = data.data();
    const size_t n = data.size();
    auto find = [&](size_t from, const char* magic) {
        return size_t(std::search(p + from, p + n, magic, magic + 4) - p);
    };
    for (size_t at = find(0, "FSHA"); at < n; at = find(at + 4, "FSHA")) {
        const size_t end = find(at + 4, "FSHA");
        parse_fsha(p + at, end - at, content);
        parse_streamout(p + at, end - at, content);
    }
    for (size_t at = find(0, "Gfx2"); at < n; at = find(at + 4, "Gfx2")) parse_gfd(p + at, n - at, content);
}

size_t load_content(const std::string& folder, Content& content) {
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(folder))
        if (e.is_regular_file() && e.path().extension() != ".bfstm" && e.path().extension() != ".bfsar")
            files.push_back(e.path());
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    for (unsigned k = 0; k < std::max(1u, std::thread::hardware_concurrency()); k++)
        threads.emplace_back([&] {
            for (size_t i; (i = next++) < files.size();) {
                std::ifstream f(files[i], std::ios::binary);
                Bytes d((std::istreambuf_iterator<char>(f)), {});
                if (d.size() > 20 && !std::memcmp(d.data(), "GFAC", 4)) {
                    const char* magic = "GFCP";
                    const size_t at = std::search(d.begin(), d.end(), magic, magic + 4) - d.begin();
                    if (at + 20 > d.size()) {  // stored uncompressed (shader/keito)
                        scan(d, content);
                        continue;
                    }
                    const uint32_t size = le(&d[at + 12]), packed = le(&d[at + 16]);
                    scan(unpack(&d[at + 20], std::min<size_t>(packed, d.size() - at - 20), size), content);
                } else {
                    scan(d, content);
                }
            }
        });
    for (auto& t : threads) t.join();
    return files.size();
}

// ------------------------------------------------------------ translation

struct Input {
    std::array<uint32_t, precord::kContextWords> context{};
    std::array<uint32_t, precord::kTexWords> textures{};
    uint32_t primitive = 4;
};

// The runtime's decompile() (gfx/vulkan/shaders.cpp) without graphics packs, vertex shaders with
// generic fetch: the GLSL then does not depend on the fetch shader's formats.
std::string translate(bool vertex, const Bytes& program, uint64_t programHash, const Input& in) {
    static std::vector<uint32_t> regs(0x10000);
    std::fill(regs.begin(), regs.end(), 0);
    std::copy(in.context.begin(), in.context.end(), regs.begin() + precord::kContextBase);
    const uint32_t textures = vertex ? Latte::REGADDR::SQ_TEX_RESOURCE_WORD0_N_VS : Latte::REGADDR::SQ_TEX_RESOURCE_WORD0_N_PS;
    std::copy(in.textures.begin(), in.textures.end(), regs.begin() + textures);
    regs[Latte::REGADDR::VGT_PRIMITIVE_TYPE] = in.primitive;
    std::vector<LatteParsedFetchShaderAttribute> attributes;
    LatteFetchShader fetch;
    for (uint32_t i = 0; vertex && i < 32; i++) {
        const uint32_t semantic = regs[mmSQ_VTX_SEMANTIC_0 + i];
        if (semantic >= 0xFF) continue;
        LatteParsedFetchShaderAttribute a{};
        a.semanticId = semantic;
        a.format = Latte::E_HWFMT(0x23);  // four floats; any supported format gives the same GLSL
        a.nfa = 2;
        a.offset = uint32_t(attributes.size() * 16);
        a.fetchType = LatteConst::VertexFetchType2::VERTEX_DATA;
        for (int k = 0; k < 4; k++) a.ds[k] = uint8_t(k);
        attributes.push_back(a);
    }
    if (!attributes.empty()) {
        LatteParsedFetchShaderBufferGroup group{};
        group.attribCount = sint8(attributes.size());
        group.attrib = attributes.data();
        fetch.bufferGroups.push_back(group);
    }
    LatteShader_UpdatePSInputs(regs.data());
    LatteDecompilerOptions options;
    options.strictMul = true;
    options.genericFetch = vertex;
    options.useTFViaSSBO = vertex && regs[mmVGT_STRMOUT_EN];
    uint8_t* code = const_cast<uint8_t*>(program.data());
    const uint32_t size = uint32_t(program.size());
    if (!vertex) options.areaSampledTextures = gfx::area_sample::units_for_pixel_shader(code, size);
    const uint64_t base = programHash ^ (vertex ? 0x1111 : 0x2222);
    LatteDecompilerOutput_t output{};
    if (vertex) LatteDecompiler_DecompileVertexShader(base, regs.data(), code, size, &fetch, options, &output);
    else LatteDecompiler_DecompilePixelShader(base, regs.data(), code, size, options, &output);
    if (!output.shader || output.shader->hasError || !output.shader->strBuf_shaderSource) return {};
    std::string glsl = output.shader->strBuf_shaderSource->c_str();
    delete output.shader->strBuf_shaderSource;
    delete output.shader;
    if (options.areaSampledTextures) gfx::area_sample::rewrite(glsl, options.areaSampledTextures, false);
    if (vertex) {
        const size_t main = glsl.find("void main(");
        if (main != std::string::npos) glsl.insert(main, "invariant gl_Position;\n");
    }
    return glsl;
}

// The guesses: triangles, full viewport transform, GL clip space, no point sprites, 2D where no
// sampler type says otherwise, and for pixel shaders the three alpha tests seen so far.
constexpr uint32_t kAlphaTests[] = {0, 8 | 4, 8 | 6};

Input prepared_input(const Stage& own, const Stage* pixel, bool vertex, uint32_t alpha) {
    Input in;
    for (uint32_t i = 0; i < 32; i++) in.context[mmSQ_VTX_SEMANTIC_0 - 0xA000 + i] = 0xFF;
    for (uint32_t i = 0; i < 10; i++) in.context[mmSPI_VS_OUT_ID_0 - 0xA000 + i] = 0xFFFFFFFFu;
    auto put = [&](const Regs& regs) {
        for (const auto& [r, v] : regs)
            if (r < precord::kContextWords) in.context[r] = v;
    };
    if (vertex && pixel) put(pixel->regs);
    put(own.regs);
    in.context[Latte::REGADDR::PA_CL_VTE_CNTL - 0xA000] = 0x43F;
    in.context[Latte::REGADDR::SX_ALPHA_TEST_CONTROL - 0xA000] = alpha;
    for (uint32_t u = 0; u < 18; u++) {
        const auto d = own.dims.find(u);
        in.textures[u * 7] = d == own.dims.end() ? 1 : d->second;
    }
    return in;
}

uint64_t text_hash(const std::string& s) { return hash_bytes(s.data(), s.size()); }

struct Prepared {
    std::set<uint64_t> shaders[2];
    std::set<std::pair<uint64_t, uint64_t>> pairs;  // GLSL hashes; 0 for no pixel shader
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> outputs;  // pair -> CB_SHADER_MASK
    std::set<std::pair<uint64_t, uint64_t>> listed;  // pairs reachable without adding a semantic
    std::set<std::pair<uint64_t, uint64_t>> programPairs;
    std::map<uint64_t, std::vector<Input>> inputs[2];  // by program, to explain misses
    size_t failed = 0;
};

Prepared prepare(const Content& content) {
    Prepared out;
    std::map<std::pair<const Stage*, std::string>, uint64_t> vertexDone;
    std::map<const Stage*, std::vector<uint64_t>> pixelDone;
    auto run = [&](const Stage& stage, bool vertex, const Input& in) -> uint64_t {
        const std::string glsl = translate(vertex, content.programs[vertex].at(stage.program), stage.program, in);
        if (glsl.empty()) {
            out.failed++;
            return 0;
        }
        auto& candidates = out.inputs[vertex][stage.program];
        if (candidates.size() < 64) candidates.push_back(in);
        out.shaders[vertex].insert(text_hash(glsl));
        return text_hash(glsl);
    };
    for (const auto& [vs, ps] : content.pairs) {
        out.programPairs.insert({vs->program, ps ? ps->program : 0});
        // what of the pixel shader a vertex translation reads
        std::string linkage;
        if (ps)
            for (const auto& [r, v] : ps->regs) linkage += std::to_string(r) + ':' + std::to_string(v) + ' ';
        auto [v, newVertex] = vertexDone.try_emplace({vs, linkage}, 0);
        if (newVertex) v->second = run(*vs, true, prepared_input(*vs, ps, true, 0));
        if (!v->second) continue;
        if (!ps) {
            out.pairs.insert({v->second, 0});
            if (vs->listed) out.listed.insert({v->second, 0});
            continue;
        }
        auto [p, newPixel] = pixelDone.try_emplace(ps);
        if (newPixel)
            for (uint32_t alpha : kAlphaTests)
                if (uint64_t h = run(*ps, false, prepared_input(*ps, nullptr, false, alpha))) p->second.push_back(h);
        const auto mask = ps->regs.find(mmCB_SHADER_MASK - 0xA000);
        for (uint64_t h : p->second) {
            out.pairs.insert({v->second, h});
            if (vs->listed) out.listed.insert({v->second, h});
            out.outputs[{v->second, h}] = mask == ps->regs.end() ? 0 : mask->second;
        }
    }
    return out;
}

// ------------------------------------------------------------ state

// What the driver compiles a pipeline against, beyond the two shaders (measured on NVIDIA by creating
// pipelines that differ in one field): depth test, logic operation, and per color attachment whether
// it exists, its write mask and whether it blends. Formats, strides, culling, depth function, stencil,
// blend factors and topology cost nothing.
struct DriverState {
    uint32_t depthTest = 0, logic = 0, count = 0, defined = 0, mask = 0, blend = 0;
    auto tie() const { return std::tie(depthTest, logic, count, defined, mask, blend); }
    bool operator<(const DriverState& o) const { return tie() < o.tie(); }
    bool operator==(const DriverState& o) const { return tie() == o.tie(); }
    std::string text() const {
        char s[128];
        snprintf(s, sizeof s, "depth %u, targets %u (present %x, write %08x, blend %02x)%s", depthTest, count,
                 defined, mask, blend, logic ? ", logic op" : "");
        return s;
    }
};

DriverState driver_state(const precord::PipelineRecord& r) {
    DriverState s;
    s.depthTest = r.depthTest;
    s.logic = r.logicOpEnable ? r.logicOp + 1 : 0;
    s.count = r.colorCount;
    for (uint32_t i = 0; i < r.colorCount; i++)
        if (r.format[i]) {
            s.defined |= 1u << i;
            s.mask |= r.writeMask[i] << (4 * i);
            s.blend |= r.blendEnable[i] << i;
        }
    return s;
}

// guessed from the pixel shader's outputs
std::vector<DriverState> guesses(uint32_t shaderMask, int level) {
    DriverState color;
    color.depthTest = 1;
    for (uint32_t i = 0; i < 8; i++)
        if (shaderMask >> (4 * i) & 15) {
            color.count = i + 1;
            color.defined |= 1u << i;
            color.mask |= 15u << (4 * i);
        }
    DriverState none;
    none.depthTest = 1;
    std::vector<DriverState> out{color};
    if (level > 0)
        for (uint32_t blend : {0u, 1u})
            for (uint32_t depth : {0u, 1u}) {
                DriverState s = color;
                s.blend = blend ? color.defined : 0;
                s.depthTest = depth;
                if (!(s == color)) out.push_back(s);
            }
    if (level > 1 && color.count) out.push_back(none);
    return out;
}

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
        return cache ? report_cache(prepared, argv[3]) : report(content, prepared, argv[2]);
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
