# Samples host and application process utilization during the steady load period.

from collections.abc import Iterable
from time import monotonic

import psutil


class ResourceMonitor:
    def __init__(self, pids: Iterable[int] = ()):
        self.processes = {pid: psutil.Process(pid) for pid in dict.fromkeys(pids)}
        self.started = monotonic()
        psutil.cpu_percent()
        for process in self.processes.values():
            process.cpu_percent()

    def sample(self) -> dict:
        processes = {}
        for pid, process in self.processes.items():
            try:
                processes[pid] = {
                    "cpu_percent": process.cpu_percent(),
                    "rss_bytes": process.memory_info().rss,
                    "threads": process.num_threads(),
                }
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                processes[pid] = None
        return {
            "elapsed_seconds": round(monotonic() - self.started, 3),
            "host_cpu_percent": psutil.cpu_percent(),
            "host_available_bytes": psutil.virtual_memory().available,
            "processes": processes,
        }
