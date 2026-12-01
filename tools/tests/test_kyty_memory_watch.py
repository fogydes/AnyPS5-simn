import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("kyty_memory_watch", Path(__file__).resolve().parents[1] / "kyty_memory_watch.py")
watch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watch)


def healthy():
    return dict(commit_free_bytes=10 * watch.GIB, ram_free_bytes=10 * watch.GIB,
                gpu_free_bytes=10 * watch.GIB, gpu_monotonic=time.monotonic())


class PolicyTests(unittest.TestCase):
    def test_launch_reserves_are_stricter_than_runtime(self):
        sample = healthy()
        self.assertIsNone(watch.pressure(sample, launch=True))
        for key, reserve in watch.RESERVE.items():
            with self.subTest(key=key):
                changed = dict(sample, **{key: reserve})
                self.assertIsNone(watch.pressure(changed))
                self.assertEqual(watch.pressure(changed, launch=True), "reserve_" + key)
                changed[key] -= 1
                self.assertEqual(watch.pressure(changed), "reserve_" + key)

    def test_missing_and_invalid_samples_fail_closed(self):
        for key in watch.RESERVE:
            for value in (None, True, "12", -1, math.nan, math.inf):
                with self.subTest(key=key, value=value):
                    self.assertEqual(watch.pressure(dict(healthy(), **{key: value})), "invalid_" + key)

    def test_stale_or_future_gpu_sample_fails_closed(self):
        for stamp in (None, math.nan, math.inf, 8.99, 10.01):
            self.assertEqual(watch.pressure(dict(healthy(), gpu_monotonic=stamp), now=10), "stale_gpu")
        self.assertIsNone(watch.pressure(dict(healthy(), gpu_monotonic=9), now=10))

    def test_gpu_query_is_bounded_and_validated(self):
        with patch.object(watch.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "GPU-abc, 8192, 1000, 7192\n")) as run:
            self.assertEqual(watch.gpu_sample(1)["gpu_free_bytes"], 7192 * 1024 ** 2)
            self.assertEqual(run.call_args.kwargs["timeout"], 0.7)
        for text in ("", "GPU-a, 1, 2, 0", "GPU-a, 4, 0, 5", "GPU-a, 4, 0, 4\nGPU-b, 4, 0, 4"):
            with patch.object(watch.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, text)):
                with self.assertRaises(ValueError):
                    watch.gpu_sample(0)

    def test_invalid_timeout_does_not_launch(self):
        for timeout in ("nan", "inf", "-1", "0", "3601"):
            with self.subTest(timeout=timeout), self.assertRaises(SystemExit):
                watch.main(["--output", "unused", "--timeout", timeout, "--", "unused"])


@unittest.skipUnless(os.name == "nt", "Windows Job Objects required")
class WindowsTests(unittest.TestCase):
    def test_native_memory_counters(self):
        sample = watch.Windows().memory()
        self.assertGreater(sample["ram_total_bytes"], 0)
        self.assertGreater(sample["commit_limit_bytes"], sample["commit_bytes"])

    def test_independent_watchdog_terminates_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            args = argparse.Namespace(output=str(directory), timeout=0.7, gpu_index=0,
                                      command=[sys.executable, "-c", "import time; time.sleep(60)"])
            started = time.monotonic()
            with patch.object(watch.Windows, "memory", side_effect=lambda process=None: healthy()), patch.object(watch, "gpu_sample", side_effect=lambda index: healthy()):
                self.assertEqual(watch.capture(args), 2)
            self.assertLess(time.monotonic() - started, 8)
            result = json.loads((directory / "result.json").read_text())
            self.assertIsNotNone(result["exit_code"])
            self.assertTrue((directory / "samples.jsonl").read_text().strip())
            self.assertTrue((directory / "watchdog.json").exists())

    def test_abrupt_monitor_death_kills_child_and_descendant(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "capture"
            descendant = Path(temporary) / "descendant.json"
            child_code = (
                "import subprocess,sys,time,json,os; from pathlib import Path; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                f"Path({str(descendant)!r}).write_text(json.dumps([os.getpid(),p.pid])); time.sleep(60)"
            )
            monitor_code = f"""
import argparse, importlib.util, os, threading, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('watch', {str(Path(watch.__file__))!r})
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)
def healthy(*args):
    return dict(commit_free_bytes=10*watch.GIB, ram_free_bytes=10*watch.GIB, gpu_free_bytes=10*watch.GIB, gpu_monotonic=time.monotonic())
watch.Windows.memory = healthy
watch.gpu_sample = healthy
def crash():
    while not Path({str(descendant)!r}).exists():
        time.sleep(.05)
    os._exit(17)
threading.Thread(target=crash, daemon=True).start()
watch.capture(argparse.Namespace(output={str(directory)!r}, timeout=5, gpu_index=0, command={[sys.executable, '-c', child_code]!r}))
"""
            completed = subprocess.run([sys.executable, "-c", monitor_code], timeout=10, capture_output=True)
            self.assertEqual(completed.returncode, 17, completed.stderr)
            api = watch.Windows()
            for pid in json.loads(descendant.read_text()):
                handle = api.kernel.OpenProcess(0x100000, False, pid)
                if handle:
                    try:
                        self.assertEqual(api.kernel.WaitForSingleObject(handle, 5000), 0)
                    finally:
                        api.kernel.CloseHandle(handle)
            deadline = time.monotonic() + 5
            while not (directory / "watchdog.json").exists() and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual(json.loads((directory / "watchdog.json").read_text())["reason"], "monitor_exit")


if __name__ == "__main__":
    unittest.main()
