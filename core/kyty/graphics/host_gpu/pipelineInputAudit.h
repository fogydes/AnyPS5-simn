#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vulkan/vulkan.h>
#include <xxhash.h>

namespace Libs::Graphics::PipelineInputAudit {

struct Hash {
	uint64_t value = 0;
	void Add(uint64_t field) { value = XXH3_64bits_withSeed(&field, sizeof(field), value); }
	void Bytes(const void* data, size_t size) { value = XXH3_64bits_withSeed(data, size, value); }
};

inline std::optional<uint64_t> DescriptorLayout(const VkDescriptorSetLayoutCreateInfo& info) {
	Hash hash;
	hash.Add(info.flags);
	hash.Add(info.bindingCount);
	if (info.bindingCount != 0 && info.pBindings == nullptr) return std::nullopt;
	for (uint32_t i = 0; i < info.bindingCount; ++i) {
		const auto& binding = info.pBindings[i];
		if (binding.pImmutableSamplers != nullptr) return std::nullopt;
		hash.Add(binding.binding);
		hash.Add(binding.descriptorType);
		hash.Add(binding.descriptorCount);
		hash.Add(binding.stageFlags);
	}
	for (auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next != nullptr; next = next->pNext) {
		if (next->sType != VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) return std::nullopt;
		const auto& flags = *reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(next);
		if (flags.bindingCount != info.bindingCount || (flags.bindingCount != 0 && flags.pBindingFlags == nullptr)) {
			return std::nullopt;
		}
		hash.Add(flags.sType);
		for (uint32_t i = 0; i < flags.bindingCount; ++i) hash.Add(flags.pBindingFlags[i]);
	}
	return hash.value;
}

template <class Lookup>
std::optional<uint64_t> Layout(const VkPipelineLayoutCreateInfo& info, Lookup lookup) {
	if (info.pNext != nullptr || (info.setLayoutCount != 0 && info.pSetLayouts == nullptr) ||
	    (info.pushConstantRangeCount != 0 && info.pPushConstantRanges == nullptr)) return std::nullopt;
	Hash hash;
	hash.Add(info.flags);
	hash.Add(info.setLayoutCount);
	for (uint32_t i = 0; i < info.setLayoutCount; ++i) {
		const auto set = lookup(info.pSetLayouts[i]);
		if (!set) return std::nullopt;
		hash.Add(*set);
	}
	hash.Add(info.pushConstantRangeCount);
	for (uint32_t i = 0; i < info.pushConstantRangeCount; ++i) {
		const auto& range = info.pPushConstantRanges[i];
		hash.Add(range.stageFlags);
		hash.Add(range.offset);
		hash.Add(range.size);
	}
	return hash.value;
}

inline std::optional<uint64_t> Specialization(const VkSpecializationInfo* info) {
	Hash hash;
	if (info == nullptr) return hash.value;
	if ((info->mapEntryCount != 0 && info->pMapEntries == nullptr) ||
	    (info->dataSize != 0 && info->pData == nullptr)) return std::nullopt;
	hash.Add(info->mapEntryCount);
	hash.Add(info->dataSize);
	for (uint32_t i = 0; i < info->mapEntryCount; ++i) {
		const auto& entry = info->pMapEntries[i];
		if (entry.offset > info->dataSize || entry.size > info->dataSize - entry.offset) return std::nullopt;
		hash.Add(entry.constantID);
		hash.Add(entry.offset);
		hash.Add(entry.size);
	}
	hash.Bytes(info->pData, info->dataSize);
	return hash.value;
}

}
