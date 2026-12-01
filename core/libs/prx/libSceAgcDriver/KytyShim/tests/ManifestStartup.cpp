#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unordered_set>

namespace {

using namespace Libs::Graphics;
using namespace std::chrono_literals;

void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(1);
	}
}

void ManifestDiscovery() {
	namespace fs = std::filesystem;
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto root = fs::temp_directory_path() / ("kyty_manifest_startup_" + std::to_string(stamp));
	Check(fs::create_directory(root), "new manifest fixture directory");
	const std::array folders {root / "packaged", root / "local"};
	for (const auto& folder: folders) Check(fs::create_directory(folder), "manifest fixture subdirectory");
	const auto write = [](const fs::path& path) {
		std::ofstream file(path);
		file << "# kyty pipeline manifest v1\n";
		file.close();
		Check(static_cast<bool>(file), "manifest fixture file");
	};

	const auto local_compute = folders[1] / "fixture.compute.kpm";
	Check(FindManifestFiles(folders, "fixture", "fixture").empty(), "no startup data with empty cache directories");
	write(local_compute);
	Check(FindManifestFiles(folders, "fixture", "fixture") == std::vector {local_compute},
	      "an unversioned compute-only cache counts as startup data");
	const auto packaged_compute = folders[0] / "fixture_1.compute.kpm";
	write(packaged_compute);
	Check(FindManifestFiles(folders, "fixture", "fixture_1") == std::vector {packaged_compute},
	      "a packaged compute-only cache is discovered once");
	const auto primary = folders[1] / "fixture_1.kpm";
	const auto shared = folders[1] / "fixture_1.shared.kpm";
	const auto versioned_compute = folders[1] / "fixture_1.compute.kpm";
	write(primary);
	write(shared);
	write(versioned_compute);
	Check(FindManifestFiles(folders, "fixture", "fixture_1") ==
	          std::vector {primary, shared, packaged_compute, versioned_compute},
	      "primary and shared manifests preserve priority and both compute manifests are loaded");
	fs::remove_all(root);
}

void ModuleScheduling() {
	const std::array<uint32_t, 4> ranks {0, 0, 1, 1};
	const std::array<size_t, 4> words {2048, 4000, 16, 8000};
	std::deque<uint32_t> jobs {0, 1, 2, 3};
	const auto next = [&](bool allow_large, bool prefer_large) {
		return NextManifestModule(jobs, ranks, words, allow_large, prefer_large);
	};
	Check(*next(true, true) == 1, "a large worker overlaps work within the first rank");
	Check(*next(true, false) == 0, "a small pool preserves normal priority");
	Check(*next(false, false) == 0, "a 2048-word input qualifies as small");
	jobs.pop_front();
	Check(*next(false, false) == 2, "a small worker can pass a large job");
	jobs.erase(next(false, false));
	Check(next(false, false) == jobs.end(), "only large workers can take the remaining jobs");
}

void VideoWait() {
	const auto start = ManifestStartupWait::Clock::time_point {};
	Check(ManifestStartupWait(start, 0s).ReleaseReason(start) == "timed out", "zero wait releases immediately");
	Check(ManifestStartupWait(start, 5s).ReleaseReason(start + 5s) == "timed out", "a short user limit wins over the stall timeout");
	ManifestStartupWait wait(start, 900s);
	Check(wait.ReleaseReason(start + 119s).empty(), "a running job has time to finish");
	Check(wait.ReleaseReason(start + 120s) == "stalled", "a stalled job releases video");
	for (auto time = start + 100s; time < start + 900s; time += 100s) {
		wait.last_progress = time;
		Check(wait.ReleaseReason(time + 99s).empty(), "ongoing progress extends the stall deadline");
	}
	Check(wait.ReleaseReason(start + 900s) == "timed out", "progress cannot extend the maximum wait");
}

void WarmupBudget() {
	constexpr uint64_t MiB = 1ull << 20;
	Check(ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 4096 * MiB), "healthy warmup admitted");
	Check(!ShaderWarmupBudgetFits(2304 * MiB, 8192 * MiB, 4096 * MiB), "physical reserve boundary");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 3328 * MiB, 4096 * MiB), "commit reserve boundary");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 1280 * MiB), "GPU reserve boundary");
	Check(!ShaderWarmupBudgetFits(0, 8192 * MiB, 4096 * MiB), "missing physical telemetry fails closed");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 0, 4096 * MiB), "missing commit telemetry fails closed");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 0), "missing GPU telemetry fails closed");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 4096 * MiB, UINT64_MAX), "oversized request cannot overflow");
	Check(!ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 4096 * MiB, 1792 * MiB + 1), "decoded record must fit");
	Check(ShaderWarmupBudgetFits(4096 * MiB, 8192 * MiB, 4096 * MiB, 1792 * MiB), "exact headroom fits");
}

void MemoryPause() {
	constexpr uint64_t MiB = 1ull << 20;
	constexpr uint64_t GiB = uint64_t {1} << 30;
	const auto now = ManifestMemoryPause::Clock::time_point {};
	const auto first = std::this_thread::get_id();
	std::thread second_thread([] {});
	const auto second = second_thread.get_id();
	second_thread.join();
	const auto [low, high] = Libs::Graphics::ManifestPauseThresholds();
	Check(low == 2304 * MiB && high == 2816 * MiB, "pause thresholds track the enforced reserve");
	ManifestMemoryPause memory;
	memory.Sample(now, low);
	Check(memory.Admit(now, first), "work starts at the low threshold");
	memory.Sample(now, low - 1);
	Check(!memory.Admit(now + 29s, first), "work pauses below the low threshold");
	memory.Sample(now + 30s, high - 1);
	Check(!memory.Admit(now + 30s, first), "hysteresis keeps work paused below recovery threshold");
	Check(!memory.Admit(now + 31s, second), "all workers wait under pressure");
	memory.Finished(first);
	Check(!memory.Admit(now + 31s, second), "workers remain gated until recovery");
	memory.Sample(now + 32s, high + 1);
	Check(memory.Admit(now + 32s, first), "all workers resume above the high threshold");
	ManifestMemoryPause recovered;
	recovered.Sample(now, low - 1);
	recovered.Sample(now + 1s, 2867 * MiB);
	Check(recovered.Admit(now + 1s, first), "2.8 GiB free resumes work above the 2.75 GiB threshold");
	ManifestMemoryPause serialized;
	serialized.Admit(now, first);
	serialized.Sample(now, 4 * GiB - 1);
	serialized.Sample(now + 1s, 16 * GiB / 3 + 1);
	Check(!serialized.Admit(now + 1s, second), "recovered memory does not admit a second concurrent worker");
	Check(serialized.Admit(now + 1s, first), "the admitted worker can resume after recovery");
	serialized.Finished(first);
	Check(serialized.Admit(now + 1s, second), "the next worker starts after the previous job finishes");
	const auto [low_workers, low_large] = Libs::Graphics::ManifestWorkerLimits(24, 16 * GiB, 6);
	Check(low_workers == 6 && low_large == 2, "16 GiB hosts cap manifest and large workers");
	const auto [high_workers, high_large] = Libs::Graphics::ManifestWorkerLimits(24, 32 * GiB, 6);
	Check(high_workers == 24 && high_large == 6, "larger hosts keep configured manifest worker counts");
	Check(ManifestWorkerLimits(24, 18 * GiB, 6) == std::pair<size_t, size_t> {6, 2},
	      "the constrained tier includes its upper boundary");
	Check(ManifestWorkerLimits(24, 18 * GiB + 1, 6) == std::pair<size_t, size_t> {24, 6},
	      "hosts above the constrained tier retain their configuration");
	Check(ManifestWorkerLimits(2, 16 * GiB, 6) == std::pair<size_t, size_t> {2, 1},
	      "a small pool retains one large worker");
	Check(ManifestWorkerLimits(24, 16 * GiB, 0) == std::pair<size_t, size_t> {6, 0},
	      "the constrained tier respects disabled large workers");
	Check(ManifestWorkerLimits(24, 0, 6) == std::pair<size_t, size_t> {24, 6},
	      "an unavailable memory sample preserves configured limits");
}

void PipelineAdmission() {
	using Claim = ManifestPipelineClaim;
	constexpr uint64_t key = 1;
	std::mutex mutex;
	std::unordered_set<uint64_t> claimed;
	std::unordered_set<uint64_t> pending;
	std::stop_source stop;
	bool owns = false;
	const auto claim = [&](auto probe, auto wait) {
		return ClaimManifestPipeline(key, mutex, claimed, pending, stop.get_token(), owns, probe, wait);
	};
	int probes = 0;
	int waits = 0;
	Check(claim([&] {
		++probes;
		std::unique_lock lock(mutex, std::try_to_lock);
		Check(lock.owns_lock() && claimed.contains(key) && pending.contains(key),
		      "the cache probe has a pending claim without holding its mutex");
		return true;
	}, [&] {
		++waits;
		return false;
	}) == Claim::Claimed && owns && probes == 1 && waits == 0,
	      "a cached pipeline bypasses memory admission");
	claimed.clear();
	pending.clear();
	Check(claim([&] {
		++probes;
		return false;
	}, [&] {
		++waits;
		std::jthread foreground([&] {
			std::unique_lock lock(mutex, std::try_to_lock);
			Check(lock.owns_lock() && !claimed.contains(key) && !pending.contains(key),
			      "a cache miss releases its claim before memory admission");
			claimed.insert(key);
			pending.insert(key);
		});
		return true;
	}) == Claim::Known && !owns && probes == 2 && waits == 1,
	      "foreground can claim a missed pipeline during memory admission");
	Check(claim([&] { ++probes; return false; }, [&] { ++waits; return false; }) == Claim::Known &&
	      probes == 2 && waits == 1, "already claimed pipelines skip the probe and admission");
	claimed.clear();
	pending.clear();
	Check(claim([] { return false; }, [] { return false; }) == Claim::Stopped && !owns &&
	      claimed.empty() && pending.empty(),
	      "cancelled memory admission leaves the pipeline unclaimed");
	Check(claim([] { return false; }, [&] {
		stop.request_stop();
		return true;
	}) == Claim::Stopped && !owns && claimed.empty() && pending.empty(), "shutdown cannot leave a pending pipeline");
	stop = std::stop_source {};
	Check(claim([] { return false; }, [&] {
		Check(claimed.empty() && pending.empty(), "memory admission sees no pending claim");
		return true;
	}) == Claim::Claimed && owns && claimed.contains(key) && pending.contains(key),
	      "admitted warmup claims and marks the pipeline pending");
}

}

int main() {
	ManifestDiscovery();
	ModuleScheduling();
	VideoWait();
	WarmupBudget();
	MemoryPause();
	PipelineAdmission();
	return 0;
}
