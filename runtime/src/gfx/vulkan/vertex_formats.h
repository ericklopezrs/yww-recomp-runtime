// Adapted from Cemu VulkanPipelineCompiler.cpp (MPL-2.0).
// Raw UINT fetch; GLSL handles endian, signedness and normalization.
#pragma once
#include <vulkan/vulkan.h>
#include "Cafe/HW/Latte/Core/LatteConst.h"
#include "Cafe/HW/Latte/LegacyShaderDecompiler/LatteDecompiler.h"
#include <algorithm>
#include <vector>
namespace gfxvk::vk {
inline VkFormat vertex_format(Latte::E_HWFMT format)
{
	switch (format)
	{
	case Latte::E_HWFMT::HWFMT_32_32_32_32_FLOAT:
		return VK_FORMAT_R32G32B32A32_UINT;
	case Latte::E_HWFMT::HWFMT_32_32_32_FLOAT:
		return VK_FORMAT_R32G32B32_UINT;
	case Latte::E_HWFMT::HWFMT_32_32_FLOAT:
		return VK_FORMAT_R32G32_UINT;
	case Latte::E_HWFMT::HWFMT_32_FLOAT:
		return VK_FORMAT_R32_UINT;
	case Latte::E_HWFMT::HWFMT_8_8_8_8:
		return VK_FORMAT_R8G8B8A8_UINT;
	case Latte::E_HWFMT::HWFMT_8_8_8:
		return VK_FORMAT_R8G8B8_UINT;
	case Latte::E_HWFMT::HWFMT_8_8:
		return VK_FORMAT_R8G8_UINT;
	case Latte::E_HWFMT::HWFMT_8:
		return VK_FORMAT_R8_UINT;
	case Latte::E_HWFMT::HWFMT_32_32_32_32:
		return VK_FORMAT_R32G32B32A32_UINT;
	case Latte::E_HWFMT::HWFMT_32_32_32:
		return VK_FORMAT_R32G32B32_UINT;
	case Latte::E_HWFMT::HWFMT_32_32:
		return VK_FORMAT_R32G32_UINT;
	case Latte::E_HWFMT::HWFMT_32:
		return VK_FORMAT_R32_UINT;
	case Latte::E_HWFMT::HWFMT_16_16_16_16:
		return VK_FORMAT_R16G16B16A16_UINT; // verified to match OpenGL
	case Latte::E_HWFMT::HWFMT_16_16_16:
		return VK_FORMAT_R16G16B16_UINT;
	case Latte::E_HWFMT::HWFMT_16_16:
		return VK_FORMAT_R16G16_UINT;
	case Latte::E_HWFMT::HWFMT_16:
		return VK_FORMAT_R16_UINT;
	case Latte::E_HWFMT::HWFMT_16_16_16_16_FLOAT:
		return VK_FORMAT_R16G16B16A16_UINT; // verified to match OpenGL
	case Latte::E_HWFMT::HWFMT_16_16_16_FLOAT:
		return VK_FORMAT_R16G16B16_UINT;
	case Latte::E_HWFMT::HWFMT_16_16_FLOAT:
		return VK_FORMAT_R16G16_UINT;
	case Latte::E_HWFMT::HWFMT_16_FLOAT:
		return VK_FORMAT_R16_UINT;
	case Latte::E_HWFMT::HWFMT_2_10_10_10:
		return VK_FORMAT_R32_UINT; // verified to match OpenGL
	default:
		cemuLog_log(LogType::Force, "Unsupported vertex format: {:02x}", (uint32)format);
		assert_dbg();
		return VK_FORMAT_UNDEFINED;
	}
}
// Generic fetch: a vertex shader declares every input it can import; the ones that the fetch shader
// does not give an attribute read a buffer of zeros (stride 0) at `binding`. True if there are any.
inline bool add_generic_fetch_dummies(const LatteDecompilerShaderResourceMapping& mapping, uint32_t binding,
	std::vector<VkVertexInputAttributeDescription>& attributes,
	std::vector<VkVertexInputBindingDescription>& bindings)
{
	bool added = false;
	for (uint32_t i = 0; i < mapping.genericFetchCount; ++i)
	{
		const uint32_t location = uint32_t(mapping.attributeMapping[mapping.genericFetchSemantic[i]]);
		if (std::any_of(attributes.begin(), attributes.end(),
				[&](const auto& a) { return a.location == location; }))
			continue;
		attributes.push_back({location, binding, VK_FORMAT_R32G32B32A32_UINT, 0});
		added = true;
	}
	if (added)
		bindings.push_back({binding, 0, VK_VERTEX_INPUT_RATE_VERTEX});
	return added;
}
}
