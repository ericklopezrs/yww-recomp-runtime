// Generic vertex fetch (WWHD_VK_GENERIC_FETCH) against the specialized translation.
//
// A small vertex program (CALL_FS, exports that read R1..R8) is translated for many fetch layouts, both
// ways. The generic GLSL must be the same for all of them. Then every translation runs on the GPU
// with the vertex formats the renderer uses, writes the registers it imported to a storage buffer,
// and the two buffers must be equal bit for bit.
//
// Exit code 77: no usable Vulkan device.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>
#include <vulkan/vulkan.h>

#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "Cafe/HW/Latte/Core/LatteShader.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompiler.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompilerGenericFetch.h"
#include "Cafe/HW/Latte/Renderer/Vulkan/VulkanRenderer.h"
#include "gfx/vulkan/vertex_formats.h"
#include "util/helpers/StringBuf.h"

std::unique_ptr<Renderer> g_renderer;
void cemu_shim_log(const std::string& message) { fprintf(stderr, "[decompiler] %s\n", message.c_str()); }

#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);      \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

namespace {

using F = Latte::E_HWFMT;
using E = LatteConst::VertexFetchEndianMode;

constexpr uint32_t kRegisters = 8;          // R1..R8 take attributes
constexpr uint32_t kVertices = 131070;      // a multiple of 3 (triangle list)
constexpr uint32_t kStride = kRegisters * 16;
constexpr uint32_t kDummyBinding = 15;
// semantic ids of the slots, out of order: locations follow the ids, push constants the slots
constexpr uint8_t kSemantics[kRegisters] = {7, 3, 11, 0, 5, 30, 2, 19};

// ---------------------------------------------------------------- translation

// `integers` adds an ADD_INT on a scratch register, which makes the translator keep the registers as
// ivec4 (as for the game's large vertex shaders) and not vec4.
std::vector<uint32_t> program(bool integers) {
    std::vector<uint32_t> code;
    auto cf = [&](uint32_t word0, uint32_t word1) { code.push_back(word0); code.push_back(word1); };
    auto export_to = [&](uint32_t type, uint32_t base, uint32_t gpr, uint32_t burst, bool end) {
        cf(base | type << 13 | gpr << 15, 0 | 1 << 3 | 2 << 6 | 3 << 9 | (burst - 1) << 17 |
                                              (end ? 1u << 21 : 0) | 0x28u << 23 | 1u << 31);
    };
    cf(0, 0x13u << 23);  // CALL_FS
    if (integers) cf(4, 8u << 26 | 1u << 31);  // ALU clause: one instruction at qword 4
    export_to(1, 60, 1, 1, false);        // position = R1
    export_to(2, 0, 1, kRegisters, true); // params = R1..R8
    if (integers)  // R20.x = R0.x + 1 (integer)
        cf(0 | 250u << 13 | 1u << 31, 1u << 4 | 0x34u << 7 | 20u << 21);
    return code;
}

struct Layout {
    std::string name;
    LatteFetchShader fetch;
    std::vector<LatteParsedFetchShaderAttribute> attributes;  // the groups point into this
};

struct Translation {
    std::string glsl;
    LatteDecompilerShaderResourceMapping mapping;
};

Translation translate(Layout& layout, bool generic, bool integers) {
    static std::vector<uint32_t> regs(0x10000);
    std::fill(regs.begin(), regs.end(), 0);
    for (uint32_t f = 0; f < 32; ++f)
        regs[mmSQ_VTX_SEMANTIC_0 + f] = f < kRegisters ? kSemantics[f] : 0xFF;
    regs[Latte::REGADDR::VGT_PRIMITIVE_TYPE] = 4;  // triangles
    std::vector<uint32_t> code = program(integers);
    LatteShader_UpdatePSInputs(regs.data());
    LatteDecompilerOptions options;
    options.strictMul = true;
    options.genericFetch = generic;
    LatteDecompilerOutput_t output{};
    LatteDecompiler_DecompileVertexShader(0x1234, regs.data(), reinterpret_cast<uint8_t*>(code.data()),
                                          uint32_t(code.size() * 4), &layout.fetch, options, &output);
    CHECK(output.shader && !output.shader->hasError && output.shader->strBuf_shaderSource);
    return {output.shader->strBuf_shaderSource->c_str(), output.resourceMappingVK};
}

// The translation, plus a write of R1..R8 to a storage buffer at the end of main().
std::vector<uint32_t> compile(const std::string& translated) {
    std::string glsl = translated;
    const size_t main = glsl.find("void main()"), end = glsl.rfind('}');
    CHECK(main != std::string::npos && end != std::string::npos && end > main);
    const bool integers = glsl.find("ivec4 R1i = ivec4(0);") != std::string::npos;
    std::string writes;
    for (uint32_t r = 0; r < kRegisters; ++r) {
        const std::string n = std::to_string(r + 1);
        CHECK(glsl.find((integers ? "ivec4 R" + n + "i" : "vec4 R" + n + "f")) != std::string::npos);
        writes += "wwOut.v[gl_VertexIndex * " + std::to_string(kRegisters) + " + " + std::to_string(r) +
                  "] = " + (integers ? "R" + n + "i" : "floatBitsToInt(R" + n + "f)") + ";\n";
    }
    glsl.insert(end, writes);
    glsl.insert(main, "layout(set = 0, binding = 30, std430) writeonly buffer WwOut { ivec4 v[]; } wwOut;\n");

    glslang::TShader shader(EShLangVertex);
    const char* text = glsl.c_str();
    shader.setStrings(&text, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, EShLangVertex, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_1);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);
    const auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules);
    if (!shader.parse(GetDefaultResources(), 450, false, messages)) {
        fprintf(stderr, "%s\n%s\n", glsl.c_str(), shader.getInfoLog());
        std::exit(1);
    }
    glslang::TProgram linked;
    linked.addShader(&shader);
    CHECK(linked.link(messages));
    std::vector<uint32_t> words;
    glslang::SpvOptions options;
    options.disableOptimizer = true;
    glslang::GlslangToSpv(*linked.getIntermediate(EShLangVertex), words, &options);
    CHECK(!words.empty());
    return words;
}

// ---------------------------------------------------------------- fetch layouts

struct Combo {
    E endian;
    F format;
    uint8_t nfa, isSigned;
};

LatteParsedFetchShaderAttribute attribute(uint32_t slot, const Combo& c, uint32_t selectors) {
    LatteParsedFetchShaderAttribute a{};
    a.semanticId = kSemantics[slot];
    a.format = c.format;
    a.nfa = c.nfa;
    a.isSigned = c.isSigned;
    a.endianSwap = c.endian;
    a.offset = slot * 16;
    a.fetchType = LatteConst::VertexFetchType2::VERTEX_DATA;
    // rotations of x y z w 0 1
    for (uint32_t k = 0; k < 4; ++k) a.ds[k] = uint8_t((selectors + k) % 6);
    return a;
}

std::unique_ptr<Layout> layout(std::string name, std::vector<LatteParsedFetchShaderAttribute> attributes,
                               uint32_t invalid = 0) {
    auto result = std::make_unique<Layout>();
    result->name = std::move(name);
    result->attributes = std::move(attributes);
    const uint32_t valid = uint32_t(result->attributes.size()) - invalid;
    auto group = [&](uint32_t first, uint32_t count, uint8_t buffer) {
        LatteParsedFetchShaderBufferGroup g{};
        g.attributeBufferIndex = buffer;
        g.attribCount = sint8(count);
        g.attrib = result->attributes.data() + first;
        for (uint32_t i = 0; i < count; ++i) g.attrib[i].attributeBufferIndex = buffer;
        return g;
    };
    if (valid) result->fetch.bufferGroups.push_back(group(0, valid, 0));
    if (invalid) result->fetch.bufferGroupsInvalid.push_back(group(valid, invalid, 0x20));
    return result;
}

std::vector<std::unique_ptr<Layout>> layouts(size_t& comboCount) {
    std::vector<Combo> combos;
    bool covered[ww_fetch::kZero] = {};
    for (int e = 0; e < 3; ++e)
        for (int f = 0; f < 0x40; ++f)
            for (uint8_t nfa = 0; nfa < 3; ++nfa)
                for (uint8_t sign = 0; sign < 2; ++sign) {
                    const Combo c{E(e), F(f), nfa, sign};
                    const uint32_t mode = ww_fetch::mode(attribute(0, c, 0));
                    if (!mode) continue;
                    CHECK(mode < ww_fetch::kZero);
                    covered[mode] = true;
                    combos.push_back(c);
                }
    for (uint32_t mode = 1; mode < ww_fetch::kZero; ++mode) CHECK(covered[mode]);
    comboCount = combos.size();

    std::vector<std::unique_ptr<Layout>> result;
    // every combination with every selector rotation, eight attributes at a time
    std::vector<LatteParsedFetchShaderAttribute> batch;
    for (uint32_t rotation = 0; rotation < 6; ++rotation)
        for (const Combo& c : combos) {
            batch.push_back(attribute(uint32_t(batch.size()), c, rotation));
            if (batch.size() == kRegisters) {
                result.push_back(layout("batch " + std::to_string(result.size()), batch));
                batch.clear();
            }
        }
    if (!batch.empty()) result.push_back(layout("last batch", batch));
    const Combo bytes = combos.front();
    result.push_back(layout("only two attributes", {attribute(2, bytes, 0), attribute(6, bytes, 1)}));
    result.push_back(layout("no attributes", {}));
    result.push_back(layout("invalid buffer", {attribute(0, bytes, 0), attribute(4, bytes, 2)}, 1));
    return result;
}

// ---------------------------------------------------------------- Vulkan

struct Buffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
};

struct Gpu {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkDescriptorSetLayout setLayout{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set{};
    Buffer vertices, zeros, output;
};

Buffer buffer(const Gpu& g, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    VK(vkCreateBuffer(g.device, &ci, nullptr, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.device, b.buffer, &req);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(g.physical, &memory);
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < memory.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << type)) ||
            (memory.memoryTypes[type].propertyFlags & wanted) != wanted))
        ++type;
    CHECK(type < memory.memoryTypeCount);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, type};
    VK(vkAllocateMemory(g.device, &ai, nullptr, &b.memory));
    VK(vkBindBufferMemory(g.device, b.buffer, b.memory, 0));
    VK(vkMapMemory(g.device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    return b;
}

bool open(Gpu& g) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &g.instance) != VK_SUCCESS) return false;
    uint32_t count = 8;
    VkPhysicalDevice found[8];
    vkEnumeratePhysicalDevices(g.instance, &count, found);
    uint32_t family = 0;
    for (uint32_t i = 0; i < count && !g.physical; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(found[i], &p);
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v13};
        vkGetPhysicalDeviceFeatures2(found[i], &features);
        if (p.apiVersion < VK_API_VERSION_1_3 || !v13.dynamicRendering ||
            !features.features.vertexPipelineStoresAndAtomics)
            continue;
        uint32_t n = 16;
        VkQueueFamilyProperties families[16];
        vkGetPhysicalDeviceQueueFamilyProperties(found[i], &n, families);
        for (family = 0; family < n; ++family)
            if (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
        if (family == n) continue;
        g.physical = found[i];
        printf("device: %s\n", p.deviceName);
    }
    if (!g.physical) return false;
    const float priority = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.dynamicRendering = VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.vertexPipelineStoresAndAtomics = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &v13};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &features;
    if (vkCreateDevice(g.physical, &dci, nullptr, &g.device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(g.device, family, 0, &g.queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    VK(vkCreateCommandPool(g.device, &pci, nullptr, &g.pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, g.pool,
                                    VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(g.device, &cai, &g.cmd));

    const VkDescriptorSetLayoutBinding binding{30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                               VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.bindingCount = 1;
    lci.pBindings = &binding;
    VK(vkCreateDescriptorSetLayout(g.device, &lci, nullptr, &g.setLayout));
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &size;
    VK(vkCreateDescriptorPool(g.device, &dpci, nullptr, &g.descriptors));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g.descriptors,
                                    1, &g.setLayout};
    VK(vkAllocateDescriptorSets(g.device, &dai, &g.set));

    g.vertices = buffer(g, VkDeviceSize(kVertices) * kStride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    g.zeros = buffer(g, 16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    g.output = buffer(g, VkDeviceSize(kVertices) * kStride, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::memset(g.zeros.mapped, 0, 16);
    const VkDescriptorBufferInfo info{g.output.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = g.set;
    write.dstBinding = 30;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(g.device, 1, &write, 0, nullptr);

    // The first half walks every 16-bit value (and so every byte) through every half word; the
    // second half is pseudo-random.
    auto* data = static_cast<uint32_t*>(g.vertices.mapped);
    uint32_t random = 0x12345678;
    for (uint32_t v = 0; v < kVertices; ++v)
        for (uint32_t w = 0; w < kStride / 4; ++w) {
            if (v < 65536) {
                const uint32_t low = (v + w * 0x1111) & 0xFFFF, high = (v + w * 0x0F0F + 0x8000) & 0xFFFF;
                data[v * kStride / 4 + w] = low | high << 16;
            } else {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                data[v * kStride / 4 + w] = random;
            }
        }
    return true;
}

std::vector<uint8_t> run(const Gpu& g, const Layout& layout, const Translation& t) {
    const std::vector<uint32_t> words = compile(t.glsl);
    VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mci.codeSize = words.size() * 4;
    mci.pCode = words.data();
    VkShaderModule module;
    VK(vkCreateShaderModule(g.device, &mci, nullptr, &module));

    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkVertexInputBindingDescription> bindings{{0, kStride, VK_VERTEX_INPUT_RATE_VERTEX}};
    for (const auto& group : layout.fetch.bufferGroups)
        for (int i = 0; i < group.attribCount; ++i) {
            const auto& a = group.attrib[i];
            const int location = t.mapping.attributeMapping[a.semanticId];
            if (location >= 0)
                attributes.push_back({uint32_t(location), 0, gfxvk::vk::vertex_format(a.format), a.offset});
        }
    bool dummy = gfxvk::vk::add_generic_fetch_dummies(t.mapping, kDummyBinding, attributes, bindings);
    // The specialized translation declares the inputs of an invalid buffer too, without reading them.
    for (const auto& group : layout.fetch.bufferGroupsInvalid)
        for (int i = 0; i < group.attribCount; ++i) {
            const int location = t.mapping.attributeMapping[group.attrib[i].semanticId];
            if (location < 0 || t.mapping.genericFetch) continue;
            attributes.push_back({uint32_t(location), kDummyBinding, VK_FORMAT_R32G32B32A32_UINT, 0});
            if (!dummy) bindings.push_back({kDummyBinding, 0, VK_VERTEX_INPUT_RATE_VERTEX});
            dummy = true;
        }

    const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, t.mapping.genericFetchCount * 4u};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &g.setLayout;
    lci.pushConstantRangeCount = range.size ? 1 : 0;
    lci.pPushConstantRanges = &range;
    VkPipelineLayout pipelineLayout;
    VK(vkCreatePipelineLayout(g.device, &lci, nullptr, &pipelineLayout));

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stage.module = module;
    stage.pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = uint32_t(bindings.size());
    vi.pVertexBindingDescriptions = bindings.data();
    vi.vertexAttributeDescriptionCount = uint32_t(attributes.size());
    vi.pVertexAttributeDescriptions = attributes.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.rasterizerDiscardEnable = VK_TRUE;
    rs.lineWidth = 1;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
    pci.stageCount = 1;
    pci.pStages = &stage;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pRasterizationState = &rs;
    pci.layout = pipelineLayout;
    VkPipeline pipeline;
    VK(vkCreateGraphicsPipelines(g.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline));

    std::memset(g.output.mapped, 0xCD, size_t(kVertices) * kStride);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(g.cmd, &begin));
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.extent = {1, 1};
    ri.layerCount = 1;
    vkCmdBeginRendering(g.cmd, &ri);
    vkCmdBindPipeline(g.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(g.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &g.set, 0, nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(g.cmd, 0, 1, &g.vertices.buffer, &offset);
    if (dummy) vkCmdBindVertexBuffers(g.cmd, kDummyBinding, 1, &g.zeros.buffer, &offset);
    if (range.size) {
        uint32_t fetchWords[ww_fetch::kMaxSlots];
        for (uint32_t i = 0; i < t.mapping.genericFetchCount; ++i)
            fetchWords[i] = ww_fetch::word(layout.fetch, t.mapping.genericFetchSemantic[i]);
        vkCmdPushConstants(g.cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, range.size, fetchWords);
    }
    vkCmdDraw(g.cmd, kVertices, 1, 0, 0);
    vkCmdEndRendering(g.cmd);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(g.cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &g.cmd;
    VK(vkQueueSubmit(g.queue, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(g.queue));

    vkDestroyPipeline(g.device, pipeline, nullptr);
    vkDestroyPipelineLayout(g.device, pipelineLayout, nullptr);
    vkDestroyShaderModule(g.device, module, nullptr);
    const auto* out = static_cast<const uint8_t*>(g.output.mapped);
    return {out, out + size_t(kVertices) * kStride};
}

}  // namespace

int main() {
    g_renderer = std::make_unique<VulkanRenderer>();
    CHECK(glslang::InitializeProcess());
    size_t combos = 0;
    auto all = layouts(combos);

    // Formats the generic decoder does not cover are reported, so the renderer specializes them.
    auto uncovered = layout("uncovered", {attribute(0, {E::SWAP_U32, F::HWFMT_32_FLOAT, 2, 0}, 0)});
    CHECK(!ww_fetch::supported(uncovered->fetch));

    std::vector<Translation> generic[2], specialized[2];
    for (int integers = 0; integers < 2; ++integers) {
        size_t differentSpecialized = 0;
        for (auto& l : all) {
            CHECK(ww_fetch::supported(l->fetch));
            generic[integers].push_back(translate(*l, true, integers));
            specialized[integers].push_back(translate(*l, false, integers));
            const Translation& g = generic[integers].back();
            const Translation& first = generic[integers].front();
            CHECK(g.mapping.genericFetchCount == kRegisters);
            CHECK(g.glsl == first.glsl);
            CHECK(!std::memcmp(&g.mapping, &first.mapping, sizeof first.mapping));
            CHECK(!specialized[integers].back().mapping.genericFetch);
            differentSpecialized += specialized[integers].back().glsl != specialized[integers].front().glsl;
        }
        CHECK(differentSpecialized == all.size() - 1);
        CHECK((generic[integers].front().glsl.find("ivec4 R1i") != std::string::npos) == bool(integers));
    }
    printf("%zu fetch layouts, %zu format combinations: one generic GLSL, %zu specialized ones\n",
           all.size(), combos, all.size());

    Gpu gpu;
    if (!open(gpu)) {
        printf("skipped: no Vulkan 1.3 device with vertex stores\n");
        return 77;
    }
    int failures = 0;
    for (int integers = 0; integers < 2; ++integers)
        for (size_t i = 0; i < all.size(); ++i) {
            const auto expected = run(gpu, *all[i], specialized[integers][i]);
            const auto actual = run(gpu, *all[i], generic[integers][i]);
            if (expected == actual) continue;
            ++failures;
            const auto* e = reinterpret_cast<const uint32_t*>(expected.data());
            const auto* a = reinterpret_cast<const uint32_t*>(actual.data());
            size_t word = 0;
            while (e[word] == a[word]) ++word;
            const size_t reg = word / 4 % kRegisters;
            const uint32_t pushed = ww_fetch::word(all[i]->fetch, kSemantics[reg]);
            fprintf(stderr, "FAIL %s (%s): vertex %zu R%zu.%c mode %u: specialized %08x, generic %08x\n",
                    all[i]->name.c_str(), integers ? "int" : "float", word / 4 / kRegisters, reg + 1,
                    "xyzw"[word % 4], pushed & 255, e[word], a[word]);
        }
    // The comparison is only meaningful if the writes happened.
    const auto check = run(gpu, *all.front(), generic[1].front());
    size_t untouched = 0;
    for (uint8_t byte : check) untouched += byte == 0xCD;
    CHECK(untouched < check.size() / 8);
    glslang::FinalizeProcess();
    if (failures) return 1;
    printf("equal on the GPU: %zu layouts x %u vertices, int and float registers\n", all.size(), kVertices);
    return 0;
}
