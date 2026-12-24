"""What the benchmarks have in common: setup, timed runs, a check."""
import time
import tracemalloc

import numpy as np


class BenchmarkBase:
    """Override run() and validate(), and setup() and teardown() if needed.

    size is 'small', 'medium' or 'large'.
    """
    name = None
    description = ""
    workload_type = "mixed"

    def __init__(self, size="small"):
        self.size = size

    def setup(self):
        """Make what run() needs; not timed."""

    def run(self):
        raise NotImplementedError

    def validate(self):
        """Whether run() gave something that can be right."""
        return True

    def teardown(self):
        """Remove what setup() left behind."""

    def benchmark(self, iterations=3, warmup=1):
        """Time run(), and measure the memory of one more run.

        Returns:
            dict with mean_ms, std_ms and min_ms, run_peak_mb (what numpy
            allocated at the worst moment, in 2**20 bytes; the few buffers
            that a kernel makes for itself are not in it) and valid.
        """
        self.setup()
        try:
            for _ in range(warmup):
                self.run()
            times = []
            for _ in range(iterations):
                start = time.perf_counter()
                self.run()
                times.append(1000 * (time.perf_counter() - start))
            tracemalloc.start()
            try:
                self.run()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            return {"mean_ms": float(np.mean(times)),
                    "std_ms": float(np.std(times)),
                    "min_ms": float(np.min(times)),
                    "run_peak_mb": peak / 2**20,
                    "valid": bool(self.validate())}
        finally:
            self.teardown()
