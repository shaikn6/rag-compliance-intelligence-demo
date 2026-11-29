"""RAG Compliance Intelligence — core pipeline package."""

import os

# Pin model revisions for reproducible results.
MODEL_REVISIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "cross-encoder/ms-marco-MiniLM-L-12-v2": "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}


def _cpu_quota() -> int:
    """CPUs this container may use. os.cpu_count() reports the host's cores, and
    running that many torch threads on a 2-vCPU quota makes generation crawl."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, period = fh.read().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


# Set thread defaults before Torch loads so the embedder and reranker respect the CPU quota.
os.environ.setdefault("OMP_NUM_THREADS", str(_cpu_quota()))
os.environ.setdefault("MKL_NUM_THREADS", str(_cpu_quota()))
