#include "graphics/host_gpu/vulkanCommon.h"

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/pipelineInputAudit.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace Libs::Graphics {

namespace MemoryTelemetry {

namespace {
bool PipelineAuditEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PIPELINE_COMPILE_AUDIT");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}
vk::Result CreateAuditedCompute(vk::Device device, vk::PipelineCache cache,
                                const vk::ComputePipelineCreateInfo& info, vk::Pipeline& handle);
}

vk::Result Create(vk::Device device, const vk::DescriptorPoolCreateInfo& info, vk::DescriptorPool& handle) {
	const auto result = device.createDescriptorPool(&info, nullptr, &handle);
	if (result == vk::Result::eSuccess) live_objects<vk::DescriptorPool>.fetch_add(1, std::memory_order_relaxed);
	return result;
}

vk::Result Create(vk::Device device, const vk::CommandPoolCreateInfo& info, vk::CommandPool& handle) {
	const auto result = device.createCommandPool(&info, nullptr, &handle);
	if (result == vk::Result::eSuccess) live_objects<vk::CommandPool>.fetch_add(1, std::memory_order_relaxed);
	return result;
}

vk::Result Create(vk::Device device, const vk::PipelineCacheCreateInfo& info, vk::PipelineCache& handle) {
	const auto result = device.createPipelineCache(&info, nullptr, &handle);
	if (result == vk::Result::eSuccess) live_objects<vk::PipelineCache>.fetch_add(1, std::memory_order_relaxed);
	return result;
}

vk::Result Create(vk::Device device, vk::PipelineCache cache, const vk::GraphicsPipelineCreateInfo& info, vk::Pipeline& handle) {
	const auto result = device.createGraphicsPipelines(cache, 1, &info, nullptr, &handle);
	if (result == vk::Result::eSuccess) live_objects<vk::Pipeline>.fetch_add(1, std::memory_order_relaxed);
	return result;
}

vk::Result Create(vk::Device device, vk::PipelineCache cache, const vk::ComputePipelineCreateInfo& info, vk::Pipeline& handle) {
	const auto result = PipelineAuditEnabled() ? CreateAuditedCompute(device, cache, info, handle)
	                                           : device.createComputePipelines(cache, 1, &info, nullptr, &handle);
	if (result == vk::Result::eSuccess) live_objects<vk::Pipeline>.fetch_add(1, std::memory_order_relaxed);
	return result;
}

namespace {

struct ShaderModuleCounter {
	PFN_vkCreateShaderModule                     create  = nullptr;
	PFN_vkDestroyShaderModule                    destroy = nullptr;
	std::mutex                                   mutex;
	std::unordered_map<VkShaderModule, uint64_t> bytes;
	ShaderModuleTotals                           totals;
	PFN_vkCreateDescriptorSetLayout              create_set = nullptr;
	PFN_vkDestroyDescriptorSetLayout             destroy_set = nullptr;
	PFN_vkCreatePipelineLayout                   create_layout = nullptr;
	PFN_vkDestroyPipelineLayout                  destroy_layout = nullptr;
	std::map<std::pair<VkDevice, VkShaderModule>, std::pair<uint64_t, size_t>> spirv;
	std::map<std::pair<VkDevice, VkDescriptorSetLayout>, std::optional<uint64_t>> sets;
	std::map<std::pair<VkDevice, VkPipelineLayout>, std::optional<uint64_t>> layouts;
};

ShaderModuleCounter& ModuleCounter() {
	static ShaderModuleCounter counter;
	return counter;
}

VKAPI_ATTR VkResult VKAPI_CALL CountedCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                         const VkAllocationCallbacks* allocator, VkShaderModule* module) {
	auto&      counter = ModuleCounter();
	const auto result  = counter.create(device, info, allocator, module);
	if (result == VK_SUCCESS && module != nullptr && *module != VK_NULL_HANDLE) {
		std::scoped_lock lock(counter.mutex);
		if (PipelineAuditEnabled()) {
			counter.spirv[{device, *module}] = {XXH3_64bits(info->pCode, info->codeSize), info->codeSize / sizeof(uint32_t)};
		}
		if (counter.bytes.try_emplace(*module, info->codeSize).second) {
			counter.totals.count++;
			counter.totals.bytes += info->codeSize;
		}
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL CountedDestroyShaderModule(VkDevice device, VkShaderModule module,
                                                      const VkAllocationCallbacks* allocator) {
	auto& counter = ModuleCounter();
	if (module != VK_NULL_HANDLE) {
		std::scoped_lock lock(counter.mutex);
		if (PipelineAuditEnabled()) counter.spirv.erase({device, module});
		if (const auto found = counter.bytes.find(module); found != counter.bytes.end()) {
			counter.totals.count--;
			counter.totals.bytes -= found->second;
			counter.bytes.erase(found);
		}
	}
	counter.destroy(device, module, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL AuditedCreateSet(VkDevice device, const VkDescriptorSetLayoutCreateInfo* info,
                                                const VkAllocationCallbacks* allocator, VkDescriptorSetLayout* layout) {
	auto& counter = ModuleCounter();
	const auto result = counter.create_set(device, info, allocator, layout);
	if (result == VK_SUCCESS) {
		std::scoped_lock lock(counter.mutex);
		counter.sets[{device, *layout}] = PipelineInputAudit::DescriptorLayout(*info);
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL AuditedDestroySet(VkDevice device, VkDescriptorSetLayout layout,
                                             const VkAllocationCallbacks* allocator) {
	auto& counter = ModuleCounter();
	{
		std::scoped_lock lock(counter.mutex);
		counter.sets.erase({device, layout});
	}
	counter.destroy_set(device, layout, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL AuditedCreateLayout(VkDevice device, const VkPipelineLayoutCreateInfo* info,
                                                   const VkAllocationCallbacks* allocator, VkPipelineLayout* layout) {
	auto& counter = ModuleCounter();
	const auto result = counter.create_layout(device, info, allocator, layout);
	if (result == VK_SUCCESS) {
		std::scoped_lock lock(counter.mutex);
		counter.layouts[{device, *layout}] = PipelineInputAudit::Layout(*info, [&](VkDescriptorSetLayout set) {
			const auto found = counter.sets.find({device, set});
			return found == counter.sets.end() ? std::optional<uint64_t> {} : found->second;
		});
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL AuditedDestroyLayout(VkDevice device, VkPipelineLayout layout,
                                                const VkAllocationCallbacks* allocator) {
	auto& counter = ModuleCounter();
	{
		std::scoped_lock lock(counter.mutex);
		counter.layouts.erase({device, layout});
	}
	counter.destroy_layout(device, layout, allocator);
}

vk::Result CreateAuditedCompute(vk::Device device, vk::PipelineCache cache,
                                const vk::ComputePipelineCreateInfo& info, vk::Pipeline& handle) {
	std::optional<uint64_t> spirv, layout;
	size_t spirv_words = 0;
	{
		auto& counter = ModuleCounter();
		std::scoped_lock lock(counter.mutex);
		if (const auto found = counter.spirv.find({device, info.stage.module}); found != counter.spirv.end()) {
			spirv = found->second.first;
			spirv_words = found->second.second;
		}
		if (const auto found = counter.layouts.find({device, info.layout}); found != counter.layouts.end()) layout = found->second;
	}
	const auto specialization = PipelineInputAudit::Specialization(
	    reinterpret_cast<const VkSpecializationInfo*>(info.stage.pSpecializationInfo));
	vk::PipelineCreationFeedback local_feedback {};
	vk::PipelineCreationFeedbackCreateInfo feedback_info {};
	feedback_info.pNext = info.pNext;
	feedback_info.pPipelineCreationFeedback = &local_feedback;
	const VkPipelineCreationFeedback* feedback = reinterpret_cast<const VkPipelineCreationFeedback*>(&local_feedback);
	uint64_t flags = static_cast<VkPipelineCreateFlags>(info.flags);
	bool has_feedback = false;
	bool pipeline_chain_known = true;
	uint32_t binary_count = 0;
	for (auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next != nullptr; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
			flags = reinterpret_cast<const VkPipelineCreateFlags2CreateInfoKHR*>(next)->flags;
		} else if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO) {
			feedback = reinterpret_cast<const VkPipelineCreationFeedbackCreateInfo*>(next)->pPipelineCreationFeedback;
			has_feedback = true;
		} else if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR) {
			binary_count = reinterpret_cast<const VkPipelineBinaryInfoKHR*>(next)->binaryCount;
		} else {
			pipeline_chain_known = false;
		}
	}
	uint32_t subgroup_size = 0;
	bool stage_chain_known = true;
	for (auto* next = static_cast<const VkBaseInStructure*>(info.stage.pNext); next != nullptr; next = next->pNext) {
		if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
			subgroup_size = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(next)->requiredSubgroupSize;
		} else {
			stage_chain_known = false;
		}
	}
	auto audited = info;
	if (!has_feedback) audited.pNext = &feedback_info;
	const auto result = device.createComputePipelines(cache, 1, &audited, nullptr, &handle);
	const bool feedback_valid = result == vk::Result::eSuccess && feedback != nullptr &&
	                            (feedback->flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0;
	std::fprintf(stderr,
	             "[kyty-pipeline-input] compute spirv=%016llx spirv_known=%d spirv_words=%zu layout=%016llx layout_known=%d "
	             "specialization=%016llx specialization_known=%d entry=%s stage_flags=%u subgroup_size=%u stage_chain_known=%d "
	             "flags=%016llx binary_count=%u pipeline_chain_known=%d app_cache=%d "
	             "feedback_valid=%d app_cache_hit=%d feedback_ns=%llu result=%d\n",
	             static_cast<unsigned long long>(spirv.value_or(0)), spirv.has_value(), spirv_words,
	             static_cast<unsigned long long>(layout.value_or(0)), layout.has_value(),
	             static_cast<unsigned long long>(specialization.value_or(0)), specialization.has_value(),
	             info.stage.pName ? info.stage.pName : "", static_cast<VkPipelineShaderStageCreateFlags>(info.stage.flags),
	             subgroup_size, stage_chain_known, static_cast<unsigned long long>(flags), binary_count, pipeline_chain_known,
	             cache != nullptr, feedback_valid,
	             feedback_valid && (feedback->flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0,
	             static_cast<unsigned long long>(feedback_valid ? feedback->duration : 0), static_cast<int>(result));
	return result;
}

}

void CountShaderModules() {
	auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	auto& counter    = ModuleCounter();
	if (dispatcher.vkCreateShaderModule == nullptr || dispatcher.vkDestroyShaderModule == nullptr) return;
	std::scoped_lock lock(counter.mutex);
	if (dispatcher.vkCreateShaderModule != &CountedCreateShaderModule) {
		counter.create                  = dispatcher.vkCreateShaderModule;
		dispatcher.vkCreateShaderModule = &CountedCreateShaderModule;
	}
	if (dispatcher.vkDestroyShaderModule != &CountedDestroyShaderModule) {
		counter.destroy                  = dispatcher.vkDestroyShaderModule;
		dispatcher.vkDestroyShaderModule = &CountedDestroyShaderModule;
	}
	if (PipelineAuditEnabled()) {
		const auto install = [](auto& entry, auto& forward, auto audited) {
			if (entry != nullptr && entry != audited) { forward = entry; entry = audited; }
		};
		install(dispatcher.vkCreateDescriptorSetLayout, counter.create_set, &AuditedCreateSet);
		install(dispatcher.vkDestroyDescriptorSetLayout, counter.destroy_set, &AuditedDestroySet);
		install(dispatcher.vkCreatePipelineLayout, counter.create_layout, &AuditedCreateLayout);
		install(dispatcher.vkDestroyPipelineLayout, counter.destroy_layout, &AuditedDestroyLayout);
	}
}

ShaderModuleTotals LiveShaderModules() {
	auto&            counter = ModuleCounter();
	std::scoped_lock lock(counter.mutex);
	return counter.totals;
}

}

namespace {

struct FormatMapping {
	Prospero::BufferFormat guest;
	vk::Format             host;
};

constexpr FormatMapping kFormatMappings[] = {
    {Prospero::BufferFormat::k8UNorm, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8SNorm, vk::Format::eR8Snorm},
    {Prospero::BufferFormat::k8UScaled, vk::Format::eR8Uscaled},
    {Prospero::BufferFormat::k8SScaled, vk::Format::eR8Sscaled},
    {Prospero::BufferFormat::k8UInt, vk::Format::eR8Uint},
    {Prospero::BufferFormat::k8SInt, vk::Format::eR8Sint},
    {Prospero::BufferFormat::k16UNorm, vk::Format::eR16Unorm},
    {Prospero::BufferFormat::k16SNorm, vk::Format::eR16Snorm},
    {Prospero::BufferFormat::k16UScaled, vk::Format::eR16Uscaled},
    {Prospero::BufferFormat::k16SScaled, vk::Format::eR16Sscaled},
    {Prospero::BufferFormat::k16UInt, vk::Format::eR16Uint},
    {Prospero::BufferFormat::k16SInt, vk::Format::eR16Sint},
    {Prospero::BufferFormat::k16Float, vk::Format::eR16Sfloat},
    {Prospero::BufferFormat::k8_8UNorm, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8SNorm, vk::Format::eR8G8Snorm},
    {Prospero::BufferFormat::k8_8UScaled, vk::Format::eR8G8Uscaled},
    {Prospero::BufferFormat::k8_8SScaled, vk::Format::eR8G8Sscaled},
    {Prospero::BufferFormat::k8_8UInt, vk::Format::eR8G8Uint},
    {Prospero::BufferFormat::k8_8SInt, vk::Format::eR8G8Sint},
    {Prospero::BufferFormat::k32UInt, vk::Format::eR32Uint},
    {Prospero::BufferFormat::k32SInt, vk::Format::eR32Sint},
    {Prospero::BufferFormat::k32Float, vk::Format::eR32Sfloat},
    {Prospero::BufferFormat::k16_16UNorm, vk::Format::eR16G16Unorm},
    {Prospero::BufferFormat::k16_16SNorm, vk::Format::eR16G16Snorm},
    {Prospero::BufferFormat::k16_16UScaled, vk::Format::eR16G16Uscaled},
    {Prospero::BufferFormat::k16_16SScaled, vk::Format::eR16G16Sscaled},
    {Prospero::BufferFormat::k16_16UInt, vk::Format::eR16G16Uint},
    {Prospero::BufferFormat::k16_16SInt, vk::Format::eR16G16Sint},
    {Prospero::BufferFormat::k16_16Float, vk::Format::eR16G16Sfloat},
    {Prospero::BufferFormat::k11_11_10Float, vk::Format::eB10G11R11UfloatPack32},
    {Prospero::BufferFormat::k10_10_10_2UNorm, vk::Format::eA2B10G10R10UnormPack32},
    {Prospero::BufferFormat::k10_10_10_2SNorm, vk::Format::eA2B10G10R10SnormPack32},
    {Prospero::BufferFormat::k10_10_10_2UScaled, vk::Format::eA2B10G10R10UscaledPack32},
    {Prospero::BufferFormat::k10_10_10_2UInt, vk::Format::eA2B10G10R10UintPack32},
    {Prospero::BufferFormat::k8_8_8_8UNorm, vk::Format::eR8G8B8A8Unorm},
    {Prospero::BufferFormat::k8_8_8_8SNorm, vk::Format::eR8G8B8A8Snorm},
    {Prospero::BufferFormat::k8_8_8_8UScaled, vk::Format::eR8G8B8A8Uscaled},
    {Prospero::BufferFormat::k8_8_8_8SScaled, vk::Format::eR8G8B8A8Sscaled},
    {Prospero::BufferFormat::k8_8_8_8UInt, vk::Format::eR8G8B8A8Uint},
    {Prospero::BufferFormat::k8_8_8_8SInt, vk::Format::eR8G8B8A8Sint},
    {Prospero::BufferFormat::k32_32UInt, vk::Format::eR32G32Uint},
    {Prospero::BufferFormat::k32_32SInt, vk::Format::eR32G32Sint},
    {Prospero::BufferFormat::k32_32Float, vk::Format::eR32G32Sfloat},
    {Prospero::BufferFormat::k16_16_16_16UNorm, vk::Format::eR16G16B16A16Unorm},
    {Prospero::BufferFormat::k16_16_16_16SNorm, vk::Format::eR16G16B16A16Snorm},
    {Prospero::BufferFormat::k16_16_16_16UScaled, vk::Format::eR16G16B16A16Uscaled},
    {Prospero::BufferFormat::k16_16_16_16SScaled, vk::Format::eR16G16B16A16Sscaled},
    {Prospero::BufferFormat::k16_16_16_16UInt, vk::Format::eR16G16B16A16Uint},
    {Prospero::BufferFormat::k16_16_16_16SInt, vk::Format::eR16G16B16A16Sint},
    {Prospero::BufferFormat::k16_16_16_16Float, vk::Format::eR16G16B16A16Sfloat},
    {Prospero::BufferFormat::k32_32_32UInt, vk::Format::eR32G32B32Uint},
    {Prospero::BufferFormat::k32_32_32SInt, vk::Format::eR32G32B32Sint},
    {Prospero::BufferFormat::k32_32_32Float, vk::Format::eR32G32B32Sfloat},
    {Prospero::BufferFormat::k32_32_32_32UInt, vk::Format::eR32G32B32A32Uint},
    {Prospero::BufferFormat::k32_32_32_32SInt, vk::Format::eR32G32B32A32Sint},
    {Prospero::BufferFormat::k32_32_32_32Float, vk::Format::eR32G32B32A32Sfloat},
    {Prospero::BufferFormat::k8Srgb, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8_8Srgb, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8_8_8Srgb, vk::Format::eR8G8B8A8Srgb},
    {Prospero::BufferFormat::k9_9_9_5Float, vk::Format::eE5B9G9R9UfloatPack32},
    {Prospero::BufferFormat::k5_6_5UNorm, vk::Format::eB5G6R5UnormPack16},
    {Prospero::BufferFormat::k5_5_5_1UNorm, vk::Format::eA1R5G5B5UnormPack16},
    {Prospero::BufferFormat::k1_5_5_5UNorm, vk::Format::eR5G5B5A1UnormPack16},
    {Prospero::BufferFormat::k4_4_4_4UNorm, vk::Format::eR4G4B4A4UnormPack16},
    {Prospero::BufferFormat::kBc1UNorm, vk::Format::eBc1RgbaUnormBlock},
    {Prospero::BufferFormat::kBc1Srgb, vk::Format::eBc1RgbaSrgbBlock},
    {Prospero::BufferFormat::kBc2UNorm, vk::Format::eBc2UnormBlock},
    {Prospero::BufferFormat::kBc2Srgb, vk::Format::eBc2SrgbBlock},
    {Prospero::BufferFormat::kBc3UNorm, vk::Format::eBc3UnormBlock},
    {Prospero::BufferFormat::kBc3Srgb, vk::Format::eBc3SrgbBlock},
    {Prospero::BufferFormat::kBc4UNorm, vk::Format::eBc4UnormBlock},
    {Prospero::BufferFormat::kBc4SNorm, vk::Format::eBc4SnormBlock},
    {Prospero::BufferFormat::kBc5UNorm, vk::Format::eBc5UnormBlock},
    {Prospero::BufferFormat::kBc5SNorm, vk::Format::eBc5SnormBlock},
    {Prospero::BufferFormat::kBc6UFloat, vk::Format::eBc6HUfloatBlock},
    {Prospero::BufferFormat::kBc6SFloat, vk::Format::eBc6HSfloatBlock},
    {Prospero::BufferFormat::kBc7UNorm, vk::Format::eBc7UnormBlock},
    {Prospero::BufferFormat::kBc7Srgb, vk::Format::eBc7SrgbBlock},
};

constexpr auto MakeFormatLookup() {
	constexpr auto kMaxFormat = static_cast<size_t>(Prospero::BufferFormat::kBc7Srgb);
	std::array<vk::Format, kMaxFormat + 1> lookup {};
	lookup.fill(vk::Format::eUndefined);
	for (const auto& mapping: kFormatMappings) {
		lookup[static_cast<size_t>(mapping.guest)] = mapping.host;
	}
	return lookup;
}

constexpr auto kFormatLookup = MakeFormatLookup();

}

vk::Format VulkanFormat(Prospero::BufferFormat guest_format) {
	const auto index = static_cast<size_t>(guest_format);
	return index < kFormatLookup.size() ? kFormatLookup[index] : vk::Format::eUndefined;
}

void RequireVulkanSuccess(vk::Result result, const char* operation) {
	if (result != vk::Result::eSuccess) {
		EXIT("%s failed: %s (%d)\n", operation, vk::to_string(result).c_str(),
		     static_cast<int>(result));
	}
}

vk::ShaderModule CompileSPV(std::span<const uint32_t> code, vk::Device device) {
	vk::ShaderModuleCreateInfo create_info {};
	create_info.codeSize    = code.size_bytes();
	create_info.pCode       = code.data();
	vk::ShaderModule module = nullptr;
	RequireVulkanSuccess(device.createShaderModule(&create_info, nullptr, &module),
	                     "create SPIR-V shader module");
	return module;
}

vk::Pipeline CreateComputePipeline(vk::Device device, std::span<const uint32_t> code,
                                   vk::PipelineLayout layout, const char* operation) {
	const auto                    shader = CompileSPV(code, device);
	vk::ComputePipelineCreateInfo create {};
	create.stage.stage    = vk::ShaderStageFlagBits::eCompute;
	create.stage.module   = shader;
	create.stage.pName    = "main";
	create.layout         = layout;
	vk::Pipeline pipeline = nullptr;
	const auto   result   = MemoryTelemetry::Create(device, nullptr, create, pipeline);
	device.destroyShaderModule(shader, nullptr);
	RequireVulkanSuccess(result, operation);
	return pipeline;
}

}
