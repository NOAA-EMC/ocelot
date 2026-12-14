"""Opt-in wall-time and peak-GPU-memory records for FSOI stages.

Inactive unless the environment variable FSOI_TIMING_FILE names a file; each
timed stage then appends one JSON line to it. Stages must not be nested,
because each one resets the CUDA peak-memory counter.

Recorded per stage: wall seconds (CUDA-synchronized), peak allocated and peak
reserved GPU memory during the stage (GiB), and the tags set with set_tags()
(pair index, instrument, path position, ...).
"""
import contextlib
import json
import os
import time

import torch

_TAGS: dict = {}


def enabled() -> bool:
    return bool(os.environ.get("FSOI_TIMING_FILE"))


def set_tags(**tags) -> None:
    _TAGS.update(tags)


@contextlib.contextmanager
def stage(name: str, **tags):
    path = os.environ.get("FSOI_TIMING_FILE")
    if not path:
        yield
        return
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if cuda:
            torch.cuda.synchronize()
        rec = {
            "stage": name,
            "seconds": time.perf_counter() - t0,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
            "device": torch.cuda.get_device_name(0) if cuda else "cpu",
            # numerical settings, so the cost table can state the precision actually used
            "default_dtype": str(torch.get_default_dtype()),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            **_TAGS,
            **tags,
        }
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
