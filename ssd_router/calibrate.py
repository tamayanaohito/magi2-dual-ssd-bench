"""Read-only calibration on an existing full mirror. Writes one new JSON profile."""
import argparse
import importlib.util
import inspect
import json
import math
import random
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_ssd as ds
from device_io import read_bytes

SIZE = 128 * ds.MIB
CHOICES = (1, 4, 12)


def choose(rows):
    if any(not r.get("device_ok", True) for r in rows if r["workers"] <= 0):
        return 0
    baseline = [v["seconds"] for v in rows if v["workers"] == 0]
    if len(baseline) != 3:
        raise ValueError("Three rounds required")
    candidates = []
    for w in CHOICES:
        trials = [v for v in rows if v["workers"] == w]
        if len(trials) != 3 or any(r["late"] or r["errors"] or not r["hits"]
                                  or not r.get("device_ok", True) for r in trials):
            continue
        times = [v["seconds"] for v in trials]
        if median(times) < .97 * median(baseline) and sum(t < b for t, b in zip(times, baseline)) >= 2:
            candidates.append((median(times), w))
    return min(candidates)[1] if candidates else 0


def windows(files):
    # Vary regions across runs and never reuse a region in the same calibration.
    candidates = []
    for p, (side, rec) in files.items():
        if not rec["mirror"]:
            raise ValueError("Calibration requires prepare --mirror")
        for pos in range(0, rec["src"][2] - SIZE + 1, SIZE):
            candidates.append((pos, p, side, rec))
    if len(candidates) < 15:
        raise ValueError("Need 15 different 128 MiB regions in the mirror")
    return random.SystemRandom().sample(candidates, min(len(candidates), 24))


def run(source, target, upstream, output):
    if output.exists():
        raise FileExistsError("Choose a new profile name")
    spec = importlib.util.spec_from_file_location("pread_safetensors",
            upstream / "backend" / "pread_safetensors.py")
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    if "on_primary_read" not in inspect.signature(reader.PreadSafetensors).parameters:
        raise RuntimeError("The upstream timing callback is required")
    identity = ds.profile_id(target)
    files = ds.catalog(source, target)
    regions = windows(files)
    shards = {p:i for i,p in enumerate(files)}
    buf = reader.AlignedPinnedBuffer(pin_memory=False)
    costs = [[], []]
    rows = []
    excluded = []

    def measure(workers, router=None):
        start, p, side, rec = regions.pop()
        if ds.stamp(p) != rec["src"] or ds.stamp(side) != rec["dst"]:
            raise ValueError("Inputs changed")
        dst = memoryview(buf.ensure(SIZE).numpy())[:SIZE]
        dst[:] = b"\xa5" * SIZE
        before = [read_bytes(p), read_bytes(side)]
        def observe(path, offset, n, seconds):
            if workers == -1:
                # Include verification in the secondary service time. Both
                # standalone trials use the same native direct I/O pool.
                t = time.perf_counter()
                i = offset-start
                if ds.hashes(dst[i:i+n]) != rec["sha256"][offset//ds.UNIT:(offset+n)//ds.UNIT]:
                    raise IOError("Replica verification failed")
                seconds += time.perf_counter()-t
            costs[int(workers == -1)].append(seconds * ds.MIB / n)

        with reader.PreadSafetensors(side if workers == -1 else p, direct_io=True, direct_read=router,
                on_primary_read=router.on_primary_read if router else observe) as model:
            shard = model._single
            if not shard.has_direct_io:
                raise RuntimeError("Direct I/O unavailable on this filesystem")
            finish, jobs = shard._prepare_direct_job(start, SIZE, reader.torch.uint8, 1, [SIZE], buf)
            t = time.perf_counter()
            reader._run_direct_jobs(jobs)
            finish()
            elapsed = time.perf_counter()-t
        after = [read_bytes(p), read_bytes(side)]
        if (ds.hashes(dst) != rec["sha256"][start//ds.UNIT:(start+SIZE)//ds.UNIT]
                or ds.stamp(p) != rec["src"] or ds.stamp(side) != rec["dst"]):
            raise IOError("Input changed or hash mismatch")
        stats = router.stats if router else {}
        actual = [None if a is None or b is None else a-b for a,b in zip(after,before)]
        copied = SIZE if workers == -1 else stats.get("replica_bytes", 0)
        device_ok = (p.stat().st_dev != side.stat().st_dev and
                     all(n == 0 or (v is not None and v >= .8*n)
                         for n,v in zip((SIZE-copied,copied), actual)))
        if stats.get("errors"):
            raise IOError("Replica error during calibration")
        print(f"  {workers:3d}   {elapsed*1000:7.1f} ms   {128/elapsed:7.0f} MiB/s", flush=True)
        rows.append(dict(workers=workers, seconds=elapsed, device_ok=device_ok, shard=shards[p], offset=start,
                         device_bytes=actual, replica_bytes=copied, hits=stats.get("hits",0),
                         late=stats.get("late",0), errors=stats.get("errors",0)))

    for i in range(3):
        print(f"Round {i+1}/3    0 primary, -1 replica, positive = worker limit", flush=True)
        for w in ((0,-1) if i%2 == 0 else (-1,0)):
            measure(w)
    initial = [max(1e-6,median(c)) for c in costs]
    # p95 seconds/MiB, normalized to a 4 MiB request with 4x headroom.
    high = sorted(costs[1])[math.ceil(.95 * len(costs[1]))-1]
    deadline = max(32, min(240, math.ceil(16000 * high)))
    for i in range(3):
        print(f"Adaptive round {i+1}/3", flush=True)
        for w in CHOICES[i:]+CHOICES[:i]:
            for attempt in range(3):
                with ds.Router(source, target, workers=w, deadline_ms=deadline, adaptive=True) as route:
                    route.balance.cost = initial[:]
                    route.balance.window = w
                    measure(w, route)
                if (rows[-1]["device_ok"] or rows[-1]["late"] or attempt == 2
                        or len(regions) <= 15 - len(rows)):
                    break
                excluded.append(rows.pop())
                print("Device reads unconfirmed, trying a different region", flush=True)
    workers = choose(rows)
    if any(not r["device_ok"] for r in rows):
        print("Some samples had cached or unconfirmed device reads and were excluded.")
    status = "adaptive" if workers else ("inconclusive" if any(not r["device_ok"] for r in rows) else "native")
    result = dict(version=1, id=identity, workers=workers, deadline_ms=deadline, status=status,
                  seconds_per_mib=initial, sample_mib=128, trials=rows, excluded=excluded)
    if ds.profile_id(target) != identity or not all(0 < v <= 60 for v in initial):
        raise RuntimeError("Invalid calibration")
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print("Selected", f"adaptive, up to {workers} workers, {deadline} ms" if workers else "primary only", status)
    print("Saved", output)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "target", "upstream", "output"):
        ap.add_argument(key, type=Path)
    opts = ap.parse_args()
    run(**vars(opts))
