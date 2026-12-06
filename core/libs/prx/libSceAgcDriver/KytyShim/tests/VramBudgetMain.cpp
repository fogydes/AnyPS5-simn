#include <string_view>

extern "C" int RunKytyVramBudgetTest(bool guest_eviction, bool wait_for_minute);
extern "C" int RunKytyTextureSpillContentTest();
extern "C" int RunKytyTextureSpillThresholdTest();
extern "C" int RunKytyBufferBudgetPreflightTest();
#if defined(_WIN32)
extern "C" int RunKytyDepthAttachmentSpillTest();
#endif

int main(int argc, char** argv) {
	const std::string_view mode = argc == 2 ? argv[1] : "";
#if defined(_WIN32)
	if (mode == "depth-attachment-spill") return RunKytyDepthAttachmentSpillTest();
#endif
	if (mode == "buffer-budget-preflight") return RunKytyBufferBudgetPreflightTest();
	if (mode == "spill-content") return RunKytyTextureSpillContentTest();
	if (mode == "spill-threshold") return RunKytyTextureSpillThresholdTest();
	return RunKytyVramBudgetTest(mode == "guest-eviction", mode == "--minute");
}
