#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Libs::Graphics {

inline std::vector<std::filesystem::path> FindManifestFiles(std::span<const std::filesystem::path> folders,
                                                            const std::string& title, const std::string& stem) {
	std::vector<std::filesystem::path> files;
	if (folders.empty()) return files;

	const auto append = [&](const std::filesystem::path& path) {
		std::error_code error;
		if (std::filesystem::is_regular_file(path, error) && std::ranges::find(files, path) == files.end()) {
			files.push_back(path);
		}
	};
	for (const auto& folder: folders) {
		append(folder / (stem + ".kpm"));
	}
	if (files.empty()) {
		const auto prefix = std::filesystem::path(title + "_");
		for (const auto& folder: folders) {
			std::error_code error;
			for (const auto& entry: std::filesystem::directory_iterator(folder, error)) {
				const auto path = entry.path();
				if (path.filename().native().starts_with(prefix.native()) && path.extension() == ".kpm") {
					append(path);
				}
			}
		}
	}
	append(folders.back() / (stem + ".shared.kpm"));
	for (const auto& folder: folders) {
		append(folder / (stem + ".compute.kpm"));
	}
	return files;
}

inline auto NextManifestModule(std::deque<uint32_t>& jobs, std::span<const uint32_t> ranks,
                               std::span<const std::size_t> guest_words, bool allow_large, bool prefer_large) {
	constexpr std::size_t SmallGuestWords = 2048;
	const auto small = [&](uint32_t job) { return guest_words[job] <= SmallGuestWords; };
	if (!allow_large) return std::ranges::find_if(jobs, small);
	if (prefer_large && !jobs.empty()) {
		const auto rank = [&](uint32_t job) { return ranks[job]; };
		const auto last = std::prev(std::ranges::upper_bound(jobs, rank(jobs.front()), {}, rank));
		if (!small(*last)) return last;
	}
	return jobs.begin();
}

struct ManifestStartupWait {
	using Clock = std::chrono::steady_clock;

	ManifestStartupWait(Clock::time_point now, std::chrono::seconds maximum)
	    : limit(now + maximum), last_progress(now) {}

	[[nodiscard]] Clock::time_point Deadline() const {
		return std::min(limit, last_progress + std::chrono::seconds(120));
	}

	[[nodiscard]] std::string_view ReleaseReason(Clock::time_point now) const {
		if (now >= limit) return "timed out";
		if (now >= Deadline()) return "stalled";
		return {};
	}

	Clock::time_point limit;
	Clock::time_point last_progress;
};

inline bool ShaderWarmupBudgetFits(uint64_t physical, uint64_t commit, uint64_t gpu, uint64_t extra = 0) {
	constexpr uint64_t MiB = 1ull << 20;
	constexpr uint64_t slack = 256 * MiB;
	return physical > 2048 * MiB + slack && extra <= physical - 2048 * MiB - slack &&
	       commit > 3072 * MiB + slack && extra <= commit - 3072 * MiB - slack &&
	       gpu > 1024 * MiB + slack && extra <= gpu - 1024 * MiB - slack;
}

inline constexpr uint64_t LowHostRam = uint64_t {18} << 30;

inline std::pair<uint64_t, uint64_t> ManifestPauseThresholds() {
	constexpr uint64_t MiB = uint64_t {1} << 20;
	return {2304 * MiB, 2816 * MiB};
}

struct ManifestMemoryPause {
	using Clock = std::chrono::steady_clock;

	std::optional<Clock::time_point> since;
	std::thread::id worker;

	void Sample(Clock::time_point now, uint64_t available) {
		const auto [low, high] = ManifestPauseThresholds();
		if (!since && available < low) {
			since = now;
		} else if (since && available > high) {
			since.reset();
		}
	}

	bool Admit(Clock::time_point now, std::thread::id id) {
		(void) now;
		if (since || (worker != std::thread::id {} && worker != id)) return false;
		worker = id;
		return true;
	}

	void Finished(std::thread::id id) {
		if (worker == id) worker = {};
	}
};

enum class ManifestPipelineClaim { Claimed, Known, Stopped };

template <typename Keys, typename Probe, typename Wait>
ManifestPipelineClaim ClaimManifestPipeline(const typename Keys::key_type& key, std::mutex& mutex,
                                            Keys& claimed, Keys& pending, const std::stop_token& stop,
                                            bool& owns, Probe probe, Wait wait) {
	owns = false;
	{
		std::scoped_lock lock(mutex);
		if (claimed.contains(key)) return ManifestPipelineClaim::Known;
		if (stop.stop_requested()) return ManifestPipelineClaim::Stopped;
		claimed.insert(key);
		owns = true;
		pending.insert(key);
	}
	if (probe()) return ManifestPipelineClaim::Claimed;
	{
		std::scoped_lock lock(mutex);
		claimed.erase(key);
		pending.erase(key);
		owns = false;
	}
	if (!wait()) return ManifestPipelineClaim::Stopped;
	std::scoped_lock lock(mutex);
	if (stop.stop_requested()) return ManifestPipelineClaim::Stopped;
	if (!claimed.insert(key).second) return ManifestPipelineClaim::Known;
	owns = true;
	pending.insert(key);
	return ManifestPipelineClaim::Claimed;
}

inline std::pair<size_t, size_t> ManifestWorkerLimits(size_t total_threads, uint64_t total_ram, size_t max_large) {
	if (total_ram != 0 && total_ram <= LowHostRam) {
		const size_t workers = std::min<size_t>(total_threads, 6);
		const size_t large   = std::min<size_t>(max_large, std::max<size_t>(1, workers / 3));
		return {workers, large};
	}
	return {total_threads, max_large};
}

}
