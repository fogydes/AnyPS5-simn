import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid


GIB = 1024 ** 3
PREFLIGHT = {"commit_free_bytes": 6 * GIB, "ram_free_bytes": 3 * GIB, "gpu_free_bytes": 2 * GIB}
RESERVE = {"commit_free_bytes": 3 * GIB, "ram_free_bytes": 2 * GIB, "gpu_free_bytes": GIB}


def pressure(sample, launch=False, now=None):
    now = time.monotonic() if now is None else now
    for key, minimum in (PREFLIGHT if launch else RESERVE).items():
        value = sample.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            return "invalid_" + key
        if value < minimum:
            return "reserve_" + key
    stamp = sample.get("gpu_monotonic")
    if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or not 0 <= now - stamp <= 1:
        return "stale_gpu"
    return None


def gpu_sample(index):
    completed = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=0.7, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
    rows = completed.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError("GPU query must select exactly one device")
    identifier, total, used, free = (item.strip() for item in rows[0].split(","))
    total, used, free = (int(item) * 1024 ** 2 for item in (total, used, free))
    if not identifier or min(total, used, free) < 0 or free > total or used > total:
        raise ValueError("Invalid GPU memory query")
    return {"gpu_uuid": identifier, "gpu_total_bytes": total, "gpu_used_bytes": used,
            "gpu_free_bytes": free, "gpu_monotonic": time.monotonic()}


class Windows:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Windows memory and Job Object monitoring required")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            "OpenJobObjectW": ([wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "SetInformationJobObject": ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
            "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            "TerminateJobObject": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "CreateEventW": ([ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "OpenEventW": ([wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "OpenProcess": ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            "WaitForSingleObject": ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            "SetEvent": ([wintypes.HANDLE], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "GlobalMemoryStatusEx": ([ctypes.c_void_p], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.kernel, name)
            function.argtypes, function.restype = arguments, result
        self.psapi.GetPerformanceInfo.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        self.psapi.GetPerformanceInfo.restype = wintypes.BOOL
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        self.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    def checked(self, result):
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())
        return result

    def memory(self, process=None):
        class Status(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in ("physical", "available", "page_total", "page_free", "virtual", "virtual_free", "extended")]

        class Performance(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
                "commit", "limit", "peak", "physical", "available", "cache", "kernel", "paged", "nonpaged", "page_size")] + [
                (name, wintypes.DWORD) for name in ("handles", "processes", "threads")]

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]

        status, performance = Status(), Performance()
        status.length, performance.size = ctypes.sizeof(status), ctypes.sizeof(performance)
        self.checked(self.kernel.GlobalMemoryStatusEx(ctypes.byref(status)))
        self.checked(self.psapi.GetPerformanceInfo(ctypes.byref(performance), performance.size))
        sample = {"epoch_ms": time.time_ns() // 1000000, "monotonic": time.monotonic(),
                  "ram_free_bytes": status.available, "ram_total_bytes": status.physical,
                  "commit_bytes": performance.commit * performance.page_size,
                  "commit_limit_bytes": performance.limit * performance.page_size,
                  "commit_free_bytes": (performance.limit - performance.commit) * performance.page_size}
        if process is not None:
            counters = Counters()
            counters.size = ctypes.sizeof(counters)
            self.checked(self.psapi.GetProcessMemoryInfo(int(process._handle), ctypes.byref(counters), counters.size))
            sample.update(process_private_bytes=counters.private, process_working_set_bytes=counters.working,
                          process_peak_working_set_bytes=counters.peak_working)
        return sample

    def job(self, name):
        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
                        ("min_working", ctypes.c_size_t), ("max_working", ctypes.c_size_t), ("active", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6)] + [
                (item, ctypes.c_size_t) for item in ("process_limit", "job_limit", "peak_process", "peak_job")]

        handle = self.checked(self.kernel.CreateJobObjectW(None, name))
        info = Extended()
        info.basic.flags = 0x2000
        try:
            self.checked(self.kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)))
        except BaseException:
            self.kernel.CloseHandle(handle)
            raise
        return handle


def watchdog(name, parent_pid, seconds, output):
    api = Windows()
    job = api.checked(api.kernel.OpenJobObjectW(0x0008, False, name))
    event = api.checked(api.kernel.OpenEventW(0x100000, False, name + "-stop"))
    parent = api.checked(api.kernel.OpenProcess(0x100000, False, parent_pid))
    deadline = time.monotonic() + seconds
    reason = "monitor_finished"
    print("READY", flush=True)
    try:
        while api.kernel.WaitForSingleObject(event, 100) == 258:
            if api.kernel.WaitForSingleObject(parent, 0) != 258:
                reason = "monitor_exit"
                break
            if time.monotonic() >= deadline:
                reason = "hard_timeout"
                break
        if reason != "monitor_finished":
            api.checked(api.kernel.TerminateJobObject(job, 124))
    finally:
        Path(output).write_text(json.dumps({"reason": reason, "epoch_ms": time.time_ns() // 1000000}), encoding="utf-8")
        for handle in (parent, event, job):
            api.kernel.CloseHandle(handle)


def capture(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    api = Windows()
    job = event = None
    child = watcher = None
    gpu = {}
    gpu_error = []
    stop_gpu = threading.Event()
    result = {"reason": "monitor_error", "command": args.command, "cwd": os.getcwd(),
              "timeout_s": args.timeout, "launch_reserves": PREFLIGHT, "stop_reserves": RESERVE,
              "gpu_index": args.gpu_index, "pid": None}
    started = time.monotonic()
    try:
        with (output / "samples.jsonl").open("x", encoding="utf-8", buffering=1) as samples:
            initial = api.memory()
            initial.update(gpu_sample(args.gpu_index))
            samples.write(json.dumps(dict(initial, phase="preflight")) + "\n")
            problem = pressure(initial, launch=True)
            if problem:
                result["reason"] = "preflight_" + problem
                return 2
            gpu.update({key: value for key, value in initial.items() if key.startswith("gpu_")})

            def poll_gpu():
                while not stop_gpu.wait(0.25):
                    try:
                        gpu.update(gpu_sample(args.gpu_index))
                    except Exception as error:
                        gpu_error.append(str(error))
                        return

            threading.Thread(target=poll_gpu, daemon=True).start()
            name = "Local\\AnyPS5-memory-" + uuid.uuid4().hex
            job = api.job(name)
            event = api.checked(api.kernel.CreateEventW(None, True, False, name + "-stop"))
            with (output / "watchdog.stdout").open("x") as watcher_out, (output / "watchdog.stderr").open("x") as watcher_err:
                watcher = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--watchdog", name,
                                            str(os.getpid()), str(args.timeout), str(output / "watchdog.json")],
                                           stdout=watcher_out, stderr=watcher_err, creationflags=subprocess.CREATE_NO_WINDOW)
                ready_deadline = time.monotonic() + 5
                while "READY" not in (output / "watchdog.stdout").read_text():
                    if watcher.poll() is not None or time.monotonic() >= ready_deadline:
                        raise RuntimeError("Independent watchdog failed to arm")
                    time.sleep(0.05)
                launch_sample = api.memory()
                launch_sample.update(gpu)
                problem = pressure(launch_sample, launch=True)
                if gpu_error or problem:
                    result["reason"] = "preflight_" + (problem or "telemetry_error")
                    return 2
                with (output / "stdout.log").open("xb") as stdout, (output / "stderr.log").open("xb") as stderr:
                    child = subprocess.Popen(args.command, stdout=stdout, stderr=stderr, creationflags=0x00000004)
                    api.checked(api.kernel.AssignProcessToJobObject(job, int(child._handle)))
                    result["pid"] = child.pid
                    (output / "launch.json").write_text(json.dumps(dict(result, watchdog_pid=watcher.pid)), encoding="utf-8")
                    ntdll = ctypes.WinDLL("ntdll")
                    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
                    ntdll.NtResumeProcess.restype = wintypes.LONG
                    if ntdll.NtResumeProcess(int(child._handle)) != 0:
                        raise OSError("Failed to resume guarded child")
                    while child.poll() is None:
                        tick = time.monotonic()
                        if watcher.poll() is not None:
                            result["reason"] = "watchdog_exit"
                            break
                        if tick - started >= args.timeout:
                            result["reason"] = "timeout"
                            break
                        sample = api.memory(child)
                        sample.update(gpu)
                        samples.write(json.dumps(dict(sample, phase="running", pid=child.pid, elapsed_s=tick - started)) + "\n")
                        problem = pressure(sample)
                        if gpu_error or problem:
                            result["reason"] = "telemetry_error" if gpu_error else problem
                            result["telemetry_errors"] = gpu_error[:1]
                            break
                        time.sleep(max(0, 0.25 - (time.monotonic() - tick)))
                    else:
                        result["reason"] = "process_exit"
            return 0 if result["reason"] == "process_exit" and child.poll() == 0 else 2
    except Exception as error:
        result["error"] = str(error)
        return 2
    finally:
        stop_gpu.set()
        if job:
            api.kernel.TerminateJobObject(job, 124)
        if child:
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                result["cleanup_error"] = "Child did not exit after termination"
            result["exit_code"] = child.poll()
        if event:
            api.kernel.SetEvent(event)
        if watcher:
            try:
                watcher.wait(timeout=3)
            except subprocess.TimeoutExpired:
                result["watchdog_pending"] = True
        watchdog_result = output / "watchdog.json"
        if watchdog_result.exists():
            result["watchdog"] = json.loads(watchdog_result.read_text(encoding="utf-8"))
            if result["watchdog"]["reason"] != "monitor_finished":
                result["reason"] = result["watchdog"]["reason"]
        for handle in (event, job):
            if handle:
                api.kernel.CloseHandle(handle)
        result["elapsed_s"] = time.monotonic() - started
        (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "--watchdog":
        watchdog(arguments[1], int(arguments[2]), float(arguments[3]), arguments[4])
        return 0
    parser = argparse.ArgumentParser(description="Guard a Windows title process tree with independent memory and timeout monitoring.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(arguments)
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or not math.isfinite(args.timeout) or not 0 < args.timeout <= 3600 or args.gpu_index < 0:
        parser.error("require command, positive timeout <=3600 seconds, and nonnegative GPU index")
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())
