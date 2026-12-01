#ifndef KYTY_PIPELINE_MEMORY_AUDIT_H_
#define KYTY_PIPELINE_MEMORY_AUDIT_H_

#include "common/hostStats.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string_view>
#include <thread>

namespace Libs::Graphics {

class PipelineMemoryAudit final {
public:
	PipelineMemoryAudit(const char* phase, uint64_t key = 0, uint64_t bytes = 0)
	    : m_phase(phase), m_key(key), m_bytes(bytes) {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_PIPELINE_COMPILE_AUDIT");
			return value != nullptr && std::string_view(value) == "1";
		}();
		if (enabled) {
			static std::atomic<uint64_t> next {0};
			m_id = ++next;
			Log("begin");
		}
	}
	~PipelineMemoryAudit() { if (m_id != 0) Log("end"); }
	PipelineMemoryAudit(const PipelineMemoryAudit&) = delete;
	PipelineMemoryAudit& operator=(const PipelineMemoryAudit&) = delete;

private:
	void Log(const char* event) const {
		thread_local Common::HostStatsSampler sampler;
		const auto sample = sampler.Sample();
		const auto epoch = std::chrono::duration_cast<std::chrono::milliseconds>(
		    std::chrono::system_clock::now().time_since_epoch()).count();
		const auto monotonic = std::chrono::duration_cast<std::chrono::nanoseconds>(
		    std::chrono::steady_clock::now().time_since_epoch()).count();
		std::fprintf(stderr, "[shader-memory] epoch_ms=%lld monotonic_ns=%lld thread=%zu id=%llu phase=%s event=%s key=%016llx bytes=%llu resident=%llu available=%llu\n",
		             static_cast<long long>(epoch), static_cast<long long>(monotonic),
		             std::hash<std::thread::id> {}(std::this_thread::get_id()),
		             static_cast<unsigned long long>(m_id), m_phase, event,
		             static_cast<unsigned long long>(m_key), static_cast<unsigned long long>(m_bytes),
		             static_cast<unsigned long long>(sample.process_resident.value_or(0)),
		             static_cast<unsigned long long>(sample.system_free.value_or(0)));
		std::fflush(stderr);
	}
	const char* m_phase;
	uint64_t m_key;
	uint64_t m_bytes;
	uint64_t m_id = 0;
};

}

#endif
