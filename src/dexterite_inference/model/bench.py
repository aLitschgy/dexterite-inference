# SPDX-License-Identifier: AGPL-3.0-only
"""CPU benchmark of the ONNX image encoders: seconds per image and resident memory.

Each encoder runs in its own subprocess so that the memory reading is not polluted by the
other one. The CPU provider is forced: this is what the inference service runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROBE = r"""
import json, resource, sys, time
import numpy as np
import onnxruntime as ort
from dexterite_inference.model.preprocess import preprocess, synthetic_images

path, runs = sys.argv[1], int(sys.argv[2])
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
images = [preprocess(image)[None] for image in synthetic_images(4)]
session.run(["embedding"], {"pixels": images[0]})  # warm-up
timings = []
for i in range(runs):
    started = time.perf_counter()
    session.run(["embedding"], {"pixels": images[i % len(images)]})
    timings.append(time.perf_counter() - started)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps({"median_s": float(np.median(timings)), "p90_s": float(np.percentile(timings, 90)),
                  "peak_rss_mb": round(rss)}))
"""


def bench(encoder: Path, runs: int = 20, threads: int | None = None) -> dict:
    env = None
    if threads:
        import os

        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    result = subprocess.run(
        [sys.executable, "-c", PROBE, str(encoder), str(runs)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return {
        "file": encoder.name,
        "size_mb": round(encoder.stat().st_size / 1e6),
        **json.loads(result.stdout.strip().splitlines()[-1]),
    }
