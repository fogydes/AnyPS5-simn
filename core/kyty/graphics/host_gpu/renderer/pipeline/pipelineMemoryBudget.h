#pragma once

#include "common/hostStats.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"

namespace Libs::Graphics {

inline bool ShaderWarmupMemoryFits(const GraphicContext& graphics, uint64_t extra = 0) {
	const auto host = Common::ReadSystemMemory();
	if (!host || !graphics.CanReportMemoryUsage()) return false;
	std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
	const auto count = graphics.GetHeapUsage(heaps);
	bool local = false;
	for (uint32_t i = 0; i < count; ++i) {
		if (!heaps[i].device_local) continue;
		local = true;
		const auto free = heaps[i].budget > heaps[i].usage ? heaps[i].budget - heaps[i].usage : 0;
		if (!ShaderWarmupBudgetFits(host->available, host->commit_available, free, extra)) return false;
	}
	return local;
}

}
