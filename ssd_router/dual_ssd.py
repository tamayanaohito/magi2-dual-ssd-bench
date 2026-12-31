"""Opt-in MAGI-2 direct_read adapter. Python 3.10+, standard library only."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError

MIB = 1 << 20
STRIPE = 32 * MIB
UNIT = MIB
INDEX = "replicas.json"


def identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def stamp(path):
    return identity(path.stat())


def inputs(source):
    source = Path(source).resolve(strict=True)
    files = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    if not files or any(p.is_symlink() or not p.is_file() or p.suffix != ".safetensors" for p in files):
        raise ValueError("Expected a regular .safetensors file or a flat directory of shards")
    return files


def replica_size(size):
    # Alternate full stripes. All partial tails stay on the primary.
    return ((size // STRIPE + 1) // 2) * STRIPE


def plan(source, target):
    files = inputs(source)
    total = sum(replica_size(p.stat().st_size) for p in files)
    dest = Path(target).resolve()
    if not total:
        raise ValueError("No file contains a full 32 MiB stripe")
    if dest.exists():
        raise FileExistsError("Use a new, empty destination name; refusing to overwrite " + str(dest))
    parent = dest.parent.resolve(strict=True)
    if parent.stat().st_dev == files[0].stat().st_dev:
        print("Warning: same volume. Use separate physical SSDs for a speed test.", file=sys.stderr)
    free = shutil.disk_usage(parent).free
    print(f"{len(files)} file(s), {total / 2**30:.3f} GiB of replicas, {free / 2**30:.2f} GiB free")
    if free < total + max(16*MIB, total//100):
        raise OSError("Insufficient space for replicas and metadata")
    return files, dest


def hashes(data):
    view = memoryview(data)
    return [hashlib.sha256(view[i:i+UNIT]).hexdigest() for i in range(0, len(view), UNIT)]


def prepare(source, target):
    files, dest = plan(source, target)
    dest.mkdir()
    entries = {}
    for path in files:
        before = stamp(path)
        size = replica_size(before[2])
        if not size:
            continue
        replica = dest / (path.name + ".replica")
        checks = []
        with path.open("rb", buffering=0) as src, replica.open("xb") as out:
            for off in range(0, size, STRIPE):
                src.seek(2 * off)
                data = src.read(STRIPE)
                if len(data) != STRIPE:
                    raise OSError("Short primary read")
                checks.extend(hashes(data))
                out.write(data)
            out.flush()
            os.fsync(out.fileno())
        with replica.open("rb") as f:
            for off in range(0, size, STRIPE):
                if hashes(f.read(STRIPE)) != checks[off//UNIT:(off+STRIPE)//UNIT]:
                    raise OSError("Replica verification failed")
        if stamp(path) != before or replica.stat().st_size != size:
            raise OSError("Source or replica changed during preparation")
        entries[path.name] = dict(src=before, dst=stamp(replica), sha256=checks)
        print(f"Verified {path.name}", flush=True)
    # Only a completed build is discoverable. No deletion or overwrite.
    with (dest / INDEX).open("x", encoding="utf8") as f:
        json.dump(dict(version=1, files=entries), f, separators=(",", ":"))


def catalog(source, target):
    dest = Path(target).resolve(strict=True)
    meta = json.loads((dest / INDEX).read_text(encoding="utf8"))
    if meta["version"] != 1:
        raise ValueError("Unknown replica format")
    result = {}
    # Derive filenames and byte offsets exclusively from local source files.
    for p in inputs(source):
        src = stamp(p)
        size = replica_size(src[2])
        if not size:
            continue
        rec = meta["files"][p.name]
        if src != rec["src"] or len(rec["sha256"]) != size//UNIT or rec["dst"][2] != size:
            raise ValueError(f"Changed primary or invalid manifest for {p.name}; rebuild")
        result[p] = (dest / (p.name + ".replica"), rec)
    if not result or len(result) != len(meta["files"]):
        raise ValueError("Wrong model directory")
    return result


def verify(source, target):
    for p, (side, rec) in catalog(source, target).items():
        if stamp(side) != rec["dst"]:
            raise OSError(f"Replica changed: {side.name}")
        with p.open("rb") as original, side.open("rb") as copied:
            for off in range(0, rec["dst"][2], STRIPE):
                original.seek(2*off)
                data = copied.read(STRIPE)
                if (len(data) != STRIPE or original.read(STRIPE) != data or
                        hashes(data) != rec["sha256"][off//UNIT:(off+STRIPE)//UNIT]):
                    raise OSError(f"Mismatch at {side.name} + {off}")
        if stamp(p) != rec["src"] or stamp(side) != rec["dst"]:
            raise OSError("File changed during verification")
        print(f"Matched {p.name}", flush=True)


def read_copy(side, rec, pos, size):
    # Only worker-private immutable bytes. Never pass the caller's buffer here.
    lo, hi = pos//UNIT, (pos+size+UNIT-1)//UNIT
    with side.open("rb", buffering=0) as f:
        if identity(os.fstat(f.fileno())) != rec["dst"]:
            raise OSError("Replica changed")
        f.seek(lo*UNIT)
        data = f.read((hi-lo)*UNIT)
    if len(data) != (hi-lo)*UNIT or hashes(data) != rec["sha256"][lo:hi]:
        raise OSError("Short or corrupt replica read")
    return memoryview(data)[pos%UNIT:pos%UNIT+size]


def read_into(side, rec, pos, dst):
    """Synchronous only. On failure the primary must overwrite the whole range."""
    with side.open("rb", buffering=0) as f:
        if identity(os.fstat(f.fileno())) != rec["dst"]:
            raise OSError("Replica changed")
        f.seek(pos)
        if f.readinto(dst) != len(dst):
            raise OSError("Short replica read")
    if hashes(dst) != rec["sha256"][pos//UNIT:(pos+len(dst))//UNIT]:
        raise OSError("Corrupt replica read")


class Router:
    """Thread-safe callback for PreadSafetensors(direct_read=...)."""

    def __init__(self, source, target, workers=6, deadline_ms=240, cooldown=1.5, *, readinto=False):
        if (not 1 <= workers <= 32 or not math.isfinite(deadline_ms) or
                not math.isfinite(cooldown) or min(deadline_ms, cooldown) <= 0):
            raise ValueError("Use 1..32 workers and finite positive time limits")
        self.files = catalog(source, target)
        self.deadline = deadline_ms / 1000
        self.readinto = readinto
        self.cooldown = cooldown
        self.stats = Counter(primary=0, hits=0, replica_bytes=0, late=0, errors=0,
                             readinto_bytes=0, cooling=0, saturated=0, probes=0, recovered=0)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="replica")
        self.slots = threading.BoundedSemaphore(workers)
        self.lock = threading.Lock()
        self.blocked = 0.
        self.probing = False
        self.pending = self.failures = self.generation = 0

    def _drained(self, future):
        with self.lock:
            self.pending -= 1
        self.slots.release()

    def __call__(self, path, offset, dst):
        n = len(dst)
        p = Path(os.path.abspath(path))
        entry = self.files.get(p)
        block, inner = divmod(offset, STRIPE)
        if (not entry or offset < 0 or block % 2 or n <= 0 or inner+n > STRIPE
                or (block+1)*STRIPE > entry[1]["src"][2]):
            with self.lock:
                self.stats["primary"] += 1
            return None
        side, rec = entry
        with self.lock:
            if self.pending or self.probing or time.monotonic() < self.blocked:
                self.stats["cooling"] += 1
                return None
            if not self.slots.acquire(blocking=False):
                self.stats["saturated"] += 1
                return None
            generation = self.generation
            probe = self.probing = bool(self.blocked)
            if probe:
                self.stats["probes"] += 1
        release = True
        try:
            if stamp(p) != rec["src"]:
                raise ValueError("Primary changed while in use; stop and rebuild")
            pos = block//2*STRIPE + inner
            direct = self.readinto and not probe and pos % UNIT == n % UNIT == 0
            job = None
            try:
                if direct:
                    # A live read owns dst until it finishes, even after the deadline.
                    start = time.monotonic()
                    read_into(side, rec, pos, dst)
                    if time.monotonic() - start > self.deadline:
                        raise TimeoutError("Late synchronous replica read")
                else:
                    job = self.pool.submit(read_copy, side, rec, pos, n)
                    data = job.result(timeout=min(.090, self.deadline) if probe else self.deadline)
            except (TimeoutError, OSError) as error:
                late = isinstance(error, TimeoutError)
                with self.lock:
                    self.stats["late" if late else "errors"] += 1
                    self.generation += 1
                    if probe:
                        self.failures = min(self.failures+1, 3)
                    delay = self.cooldown * 2**self.failures if late else 45.
                    self.blocked = max(self.blocked, time.monotonic()+delay)
                    if job is not None:
                        self.pending += 1
                if job is not None:
                    release = False
                    job.add_done_callback(self._drained)
                return None
            if not direct:
                dst[:] = data
            with self.lock:
                if direct:
                    self.stats["readinto_bytes"] += n
                self.stats["hits"] += 1
                self.stats["replica_bytes"] += n
                if probe and generation == self.generation:
                    self.blocked = self.failures = 0
                    self.stats["recovered"] += 1
            return n
        finally:
            if probe:
                with self.lock:
                    self.probing = False
            if release:
                self.slots.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)


def run_cli(root, source, route, args):
    """Bind only the UNet reader in this CLI process. No source file edits."""
    root = Path(root).resolve(strict=True)
    if not (root / "cli_test.py").is_file():
        raise ValueError("--upstream must point to the MAGI-2-ComfyUI checkout")
    if any(a.split("=")[0] in ("--unet", "--no-direct-io") for a in args):
        raise ValueError("The launcher supplies --unet and requires direct I/O")
    old_argv, old_path = sys.argv, sys.path[:]
    try:
        sys.path.insert(0, str(root.parent))
        ops = importlib.import_module(root.name + ".backend.w4a8_ops")
        if Path(ops.__file__).resolve() != root / "backend" / "w4a8_ops.py":
            raise ImportError("Package name conflict: use a different checkout folder name")
        reader = ops.PreadSafetensors
        if "direct_read" not in inspect.signature(reader).parameters:
            raise RuntimeError("Use MAGI-2-ComfyUI with PR #5 (ec71ad3 or later)")

        def routed(*a, **kw):
            kw.setdefault("direct_read", route)
            return reader(*a, **kw)

        cli = importlib.import_module(root.name + ".cli_test")
        if Path(cli.__file__).resolve() != root / "cli_test.py":
            raise ImportError("Conflicting CLI module")
        argv = ["--unet", str(Path(source).resolve()), *args]
        if "direct_read" in inspect.signature(cli.main).parameters:
            return cli.main(argv, direct_read=route)
        # Compatibility with the original reader-only hook in PR #5.
        sys.argv = [str(root / "cli_test.py"), *argv]
        ops.PreadSafetensors = routed
        try:
            return cli.main()
        finally:
            ops.PreadSafetensors = reader
    finally:
        sys.argv, sys.path[:] = old_argv, old_path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description="Route verified stripes through MAGI-2-ComfyUI PR #5")
    ap.add_argument("command", choices=["plan", "prepare", "verify", "run"])
    ap.add_argument("source", type=Path, help="UNet file or directory of shards")
    ap.add_argument("target", type=Path, help="Dedicated replica directory on another SSD")
    ap.add_argument("--upstream", type=Path, help="Upstream checkout for run; put CLI flags after --")
    ap.add_argument("--deadline-ms", type=float, default=240.)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--readinto", action="store_true",
                    help="Read whole verification blocks synchronously into the destination")
    ns = ap.parse_args(argv[:split])
    if ns.command != "run":
        if split < len(argv) or ns.readinto:
            ap.error("Only run accepts --readinto or arguments after --")
        return {"plan": plan, "prepare": prepare, "verify": verify}[ns.command](ns.source, ns.target)
    if not ns.upstream:
        ap.error("run needs --upstream")
    with Router(ns.source, ns.target, ns.workers, ns.deadline_ms, readinto=ns.readinto) as route:
        try:
            return run_cli(ns.upstream, ns.source, route, argv[split+1:])
        finally:
            print("SSD router", json.dumps(route.stats, sort_keys=True), file=sys.stderr)
            if not route.stats["hits"]:
                print("No replica hits. Do not count this as a dual-SSD run.", file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as error:
        raise SystemExit(str(error)) from error
