"""Windows-only CPU microbenchmark for the buffered fallback in upstream #12."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import tracemalloc
from unittest.mock import patch

import torch


def load(folder, name):
    path = folder / "backend" / "pread_safetensors.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(reader, dst, digest):
    dst.fill_(0)
    t = time.perf_counter_ns()
    value = reader.read_slice0_range("x", 0, dst.numel(), device="cpu", out=dst)
    ms = (time.perf_counter_ns() - t) / 1e6
    if value.data_ptr() != dst.data_ptr() or hashlib.sha256(dst.numpy()).digest() != digest:
        raise ValueError("Output verification failed")
    return round(ms, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Trusted upstream checkout")
    parser.add_argument("after", type=Path, help="Trusted patched checkout")
    args = parser.parse_args()
    if sys.platform != "win32" or hasattr(os, "pread") or hasattr(os, "preadv"):
        parser.error("Requires the Windows seek/read branch")
    engines = [load(args.before, "baseline"), load(args.after, "candidate")]
    torch.set_num_threads(1)
    n = 64 << 20
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.safetensors"
        header = json.dumps({"x": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
        data = bytes(range(256)) * (n // 256)
        path.write_bytes(len(header).to_bytes(8, "little") + header + data)
        digest = hashlib.sha256(data).digest()
        readers = []
        try:
            with patch.object(engines[0].mmap, "mmap", side_effect=OSError("simulate mapping failure")):
                for engine in engines:
                    readers.append(engine.PreadSafetensors(path, direct_io=False))
            if any(r._get_shard("x")._mm is not None for r in readers):
                raise RuntimeError("mmap fallback was not exercised")
            dst = torch.zeros(n, dtype=torch.uint8)
            for reader in readers:
                run(reader, dst, digest)
            times = [[], []]
            for i in [0, 1, 1, 0] * 5:
                times[i].append(run(readers[i], dst, digest))
            for label, reader, series in zip(("before", "after"), readers, times):
                tracemalloc.start()
                try:
                    reader.read_slice0_range("x", 0, n, device="cpu", out=dst)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                print(label, "ms", series, "median", median(series), "peak bytes", peak)
        finally:
            for reader in readers:
                reader.close()


if __name__ == "__main__":
    main()
