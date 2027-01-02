"""Compare fixed stripes with adaptive routing using an actual tensor. JSONL on stdout."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_ssd as ds


def delayed(fn, seconds):
    def call(*args, **kwargs):
        if seconds:
            time.sleep(seconds)
        return fn(*args, **kwargs)
    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument("tensor")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--delay-ms", type=float, default=30)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--profile", type=Path, help="Also measure the calibrated choice")
    ns = parser.parse_args()
    if min(ns.rows, ns.repeat, ns.delay_ms) <= 0:
        parser.error("Expected positive rows, repeats and delay")
    spec = importlib.util.spec_from_file_location("pread_safetensors",
            ns.upstream / "backend" / "pread_safetensors.py")
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    buf = reader.AlignedPinnedBuffer(pin_memory=False)

    def read(model):
        if not model.has_direct_io:
            raise RuntimeError("Direct I/O required")
        if buf.aligned is not None:
            buf.aligned.fill_(0xA5)
        start = time.perf_counter()
        data = model.read_slice0_range_direct(ns.tensor, 0, ns.rows, buf)
        duration = time.perf_counter() - start
        raw = memoryview(data.view(reader.torch.uint8).numpy()).cast("B")
        return duration, len(raw), hashlib.sha256(raw).hexdigest()

    with reader.PreadSafetensors(ns.primary, direct_io=True) as native:
        _, size, expected = read(native)
    for rep in range(1, ns.repeat + 1):
        with reader.PreadSafetensors(ns.primary, direct_io=True) as native:
            duration, length, digest = read(native)
            if length != size or digest != expected:
                raise RuntimeError("Native tensor changed")
            print(json.dumps(dict(rep=rep, kind="native", phase="normal",
                injected_ms=0, seconds=duration, tensor_bytes=size, sha256=digest,
                primary_bytes=size, replica_bytes=0, late=0, errors=0)), flush=True)
        modes = ["fixed", "adaptive"] if rep % 2 else ["adaptive", "fixed"]
        if ns.profile:
            modes.insert(rep % 3, "calibrated")
        for mode in modes:
            with ds.Router(ns.primary, ns.secondary, workers=12, adaptive=mode=="adaptive",
                           profile=ns.profile if mode=="calibrated" else None) as route, \
                 reader.PreadSafetensors(ns.primary, direct_io=True, direct_read=route,
                                         on_primary_read=route.on_primary_read) as model:
                shard = model._get_shard(ns.tensor)
                if not route.files[shard.path.resolve()][1]["mirror"]:
                    raise ValueError("Use a full mirror")
                # Process-local delays inside the measured operations. No device changes.
                obj, attr = (shard, "_get_win_direct_handle") if os.name == "nt" else (os, "preadv")
                phases = ("normal",) if route.primary_only else ("normal", "primary_slow", "replica_slow", "return")
                for phase in phases:
                    before = route.stats.copy()
                    delay = ns.delay_ms / 1000
                    p = delayed(getattr(obj, attr), delay if phase == "primary_slow" else 0)
                    r = delayed(ds.read_copy, delay if phase == "replica_slow" else 0)
                    with patch.object(obj, attr, p), patch.object(ds, "read_copy", r):
                        duration, length, digest = read(model)
                    counts = route.stats - before
                    if length != size or digest != expected:
                        raise RuntimeError("Tensor differs from native reader")
                    if (not counts["hits"] and not route.primary_only) or not counts["primary_reads"]:
                        raise RuntimeError("Both paths required")
                    print(json.dumps(dict(rep=rep, kind=mode, phase=phase,
                        injected_ms=ns.delay_ms if phase.endswith("_slow") else 0,
                        seconds=duration, tensor_bytes=size, sha256=digest,
                        primary_bytes=counts["primary_bytes"], replica_bytes=counts["replica_bytes"],
                        late=counts["late"], errors=counts["errors"])), flush=True)


if __name__ == "__main__":
    main()
