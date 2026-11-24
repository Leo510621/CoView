"""Per-rollout wall-clock timings, including failed stages.

Elapsed time includes queueing, transport and synchronization inside a stage.
It is not a claim of GPU kernel time. No extra GPU synchronization is injected.
"""

from contextlib import contextmanager
import math
import time


class RolloutTimings:
    def __init__(self, clock=None):
        self.clock = time.perf_counter if clock is None else clock
        self.started = self.clock()
        self.events = []
        self.backend_generation = {}

    @contextmanager
    def stage(self, name):
        started = self.clock()
        status, error_type = "complete", None
        try:
            yield
        except BaseException as error:
            status, error_type = "failed", type(error).__name__
            raise
        finally:
            row = {"stage": name, "wall_seconds": self.clock() - started, "status": status}
            if error_type is not None:
                row["error_type"] = error_type
            self.events.append(row)

    def generation(self, name, value):
        elapsed = value.elapsed_seconds
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("backend generation duration must be finite and nonnegative")
        self.backend_generation[name] = {
            "backend": value.backend,
            "reported_elapsed_seconds": elapsed,
            "generated_tokens": len(value.token_ids),
            "generation_batch_id": value.generation_batch_id,
            "batch_size": value.batch_size,
            "duration_scope": "backend_reported_may_be_shared_batch_duration",
            "additive_across_requests": False,
            "request_wall_latency_source": "stage_seconds",
        }

    def snapshot(self, status="complete"):
        totals = {}
        for row in self.events:
            totals[row["stage"]] = totals.get(row["stage"], 0.0) + row["wall_seconds"]
        return {
            "schema": "coview-rollout-wall-clock-v1",
            "clock": "perf_counter",
            "measurement": "elapsed_wall_time_not_gpu_kernel_time",
            "status": status,
            "total_seconds": self.clock() - self.started,
            "stage_seconds": totals,
            "stages": [dict(row) for row in self.events],
            "backend_generation": dict(self.backend_generation),
        }
