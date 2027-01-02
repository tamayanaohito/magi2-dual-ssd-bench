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


def replica_size(size, mirror=False):
    if mirror:
        return size
    # Alternate full stripes. All partial tails stay on the primary.
    return ((size // STRIPE + 1) // 2) * STRIPE


def plan(source, target, *, mirror=False):
    files = inputs(source)
    total = sum(replica_size(p.stat().st_size, mirror) for p in files)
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


def prepare(source, target, *, mirror=False):
    files, dest = plan(source, target, mirror=mirror)
    dest.mkdir()
    entries = {}
    for path in files:
        before = stamp(path)
        size = replica_size(before[2], mirror)
        if not size:
            continue
        replica = dest / (path.name + ".replica")
        checks = []
        with path.open("rb", buffering=0) as src, replica.open("xb") as out:
            for off in range(0, size, STRIPE):
                src.seek(off if mirror else 2 * off)
                length = min(STRIPE, size-off)
                data = src.read(length)
                if len(data) != length:
                    raise OSError("Short primary read")
                checks.extend(hashes(data))
                if out.write(data) != length:
                    raise OSError("Short replica write")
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
        json.dump(dict(version=2 if mirror else 1, files=entries), f, separators=(",", ":"))


def catalog(source, target):
    dest = Path(target).resolve(strict=True)
    meta = json.loads((dest / INDEX).read_text(encoding="utf8"))
    if meta["version"] not in (1, 2):
        raise ValueError("Unknown replica format")
    mirror = meta["version"] == 2
    result = {}
    # Derive filenames and byte offsets exclusively from local source files.
    for p in inputs(source):
        src = stamp(p)
        size = replica_size(src[2], mirror)
        if not size:
            continue
        rec = meta["files"][p.name]
        if src != rec["src"] or len(rec["sha256"]) != (size+UNIT-1)//UNIT or rec["dst"][2] != size:
            raise ValueError(f"Changed primary or invalid manifest for {p.name}; rebuild")
        rec["mirror"] = mirror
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
                original.seek(off if rec["mirror"] else 2*off)
                data = copied.read(STRIPE)
                if (len(data) != min(STRIPE, rec["dst"][2]-off) or original.read(STRIPE) != data or
                        hashes(data) != rec["sha256"][off//UNIT:(off+STRIPE)//UNIT]):
                    raise OSError(f"Mismatch at {side.name} + {off}")
        if stamp(p) != rec["src"] or stamp(side) != rec["dst"]:
            raise OSError("File changed during verification")
        print(f"Matched {p.name}", flush=True)


class InvalidReplica(OSError):
    """One copy failed identity or integrity verification."""


def read_copy(side, rec, pos, size):
    # Only worker-private immutable bytes. Never pass the caller's buffer here.
    lo, hi = pos//UNIT, (pos+size+UNIT-1)//UNIT
    with side.open("rb", buffering=0) as f:
        if identity(os.fstat(f.fileno())) != rec["dst"]:
            raise InvalidReplica("Replica changed")
        f.seek(lo*UNIT)
        length = min(hi*UNIT, rec["dst"][2])-lo*UNIT
        data = f.read(length)
    if len(data) != length or hashes(data) != rec["sha256"][lo:hi]:
        raise InvalidReplica("Short or corrupt replica read")
    return memoryview(data)[pos%UNIT:pos%UNIT+size]


def read_into(side, rec, pos, dst):
    """Synchronous only. On failure the primary must overwrite the whole range."""
    with side.open("rb", buffering=0) as f:
        if identity(os.fstat(f.fileno())) != rec["dst"]:
            raise InvalidReplica("Replica changed")
        f.seek(pos)
        if f.readinto(dst) != len(dst):
            raise InvalidReplica("Short replica read")
    if hashes(dst) != rec["sha256"][pos//UNIT:(pos+len(dst))//UNIT]:
        raise InvalidReplica("Corrupt replica read")


def profile_id(target):
    root = Path(target).resolve(strict=True)
    digest = hashlib.sha256((root / INDEX).read_bytes()).hexdigest()
    return [sys.platform, root.stat().st_dev, digest]


def load_profile(path, target):
    p = json.loads(Path(path).read_text(encoding="utf8"))
    if not isinstance(p, dict) or p.get("version") != 1 or p.get("id") != profile_id(target):
        raise ValueError("Profile mismatch. Recalibrate this mirror.")
    costs = p.get("seconds_per_mib")
    if (type(p.get("workers")) is not int or p["workers"] not in (0, 1, 4, 12)
            or type(p.get("deadline_ms")) is not int or not 32 <= p["deadline_ms"] <= 240
            or not isinstance(costs, list) or len(costs) != 2
            or not all(type(v) in (int, float) and 0 < v <= 60 for v in costs)):
        raise ValueError("Invalid calibration values")
    return p


class Balance:
    """Per-reader feedback, protected by the caller's lock. No global device names."""

    def __init__(self):
        self.cost = [None, None]
        self.credit = 0.
        self.ramp = 1.
        self.active = 0
        self.native_active = 0
        self.window = 1
        self.redirected = 0

    def sample(self, index, size, seconds):
        if size < UNIT:
            return
        value = max(seconds, 1e-6) * UNIT / size
        last = self.cost[index]
        self.cost[index] = value if last is None else .875 * last + .125 * value

    @staticmethod
    def congested(cost, other, active):
        if cost is None or other is None:
            return False
        return (cost >= 3 * other and active >= 1) or (cost >= 2 * other and active >= 2)

    def at_limit(self):
        if self.cost[0] is None:
            return self.active >= min(2, self.window)
        return self.active >= self.window or self.congested(self.cost[1], self.cost[0], self.active)

    def select(self, mirror):
        # Cost is seconds per MiB. Keep sampling the slower path so it can recover.
        primary, side = self.cost
        if self.ramp == 1. and (self.congested(primary, side, self.native_active)
                               or (primary is None and side is not None and self.native_active)):
            # Even a missed completion must not prevent future native sampling.
            self.redirected = (self.redirected + 1) % 16
            return bool(self.redirected)
        self.redirected = 0
        if side is None:
            share = .5
        elif primary is None:
            # A replica read completed while still waiting for the native path.
            share = 15/16
        else:
            share = primary / (primary + side)
        share = min(15/16, max(1/16, share))
        # Alternating layouts already send at least half the bytes to the original.
        fraction = share if mirror else min(1., 2 * share)
        self.credit += min(self.ramp, fraction)
        if self.credit < 1.:
            return False
        self.credit -= 1.
        return True

    def success(self, size, seconds, probe):
        self.sample(1, size, seconds)
        self.window = 1 if probe else min(32, self.window + 1)
        primary, side = self.cost
        if primary is not None and side is not None and side >= 2 * primary:
            self.window = min(self.window, 2)
        if probe:
            self.ramp = .125
        elif self.ramp < 1.:
            self.ramp = min(1., self.ramp + 1/32)


class Router:
    """Thread-safe callback for PreadSafetensors(direct_read=...)."""

    def __init__(self, source, target, workers=6, deadline_ms=240, cooldown=1.5, *,
                 readinto=False, adaptive=False, profile=None):
        self.primary_only = False
        self.nominal = None
        if profile is not None:
            if readinto:
                raise ValueError("Calibrated profiles use staged reads")
            config = load_profile(profile, target)
            self.primary_only = config["workers"] == 0
            workers = config["workers"] or 1
            deadline_ms = config["deadline_ms"]
            adaptive = not self.primary_only
        if (not 1 <= workers <= 32 or not math.isfinite(deadline_ms) or
                not math.isfinite(cooldown) or min(deadline_ms, cooldown) <= 0):
            raise ValueError("Use 1..32 workers and finite positive time limits")
        self.files = catalog(source, target)
        # Upstream Python callers may keep the original mount/symlink spelling.
        # Resolve it once. stamp(p) below still checks the actual path in use.
        given = Path(os.path.abspath(source))
        if given != given.resolve(strict=True):
            folder = given.is_dir()
            self.files.update({(given / p.name if folder else given): item
                               for p, item in self.files.items()})
        self.balance = Balance() if adaptive else None
        self.worker = threading.local()
        if profile is not None and self.balance:
            self.balance.cost = config["seconds_per_mib"][:]
            self.balance.window = workers
            self.nominal = workers
            # A steady-state optimum of one worker must not lock out the
            # faster path when the primary later stalls. Threads start lazily.
            workers = 12
        self.deadline = deadline_ms / 1000
        self.readinto = readinto
        self.cooldown = cooldown
        self.stats = Counter(primary=0, hits=0, replica_bytes=0, late=0, errors=0,
                             readinto_bytes=0, cooling=0, saturated=0, probes=0, recovered=0)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="replica")
        self.slots = threading.BoundedSemaphore(workers)
        self.lock = threading.Lock()
        self.first_sample = threading.Condition(self.lock)
        self.quarantined = set()
        self.blocked = 0.
        self.probing = False
        self.pending = self.failures = self.generation = 0

    def on_primary_read(self, path, offset, size, seconds):
        """Native successful, unpadded direct reads, including replica fallback."""
        with self.lock:
            self.stats["primary_reads"] += 1
            self.stats["primary_bytes"] += size
            self.stats["primary_us"] += round(seconds * 1e6)
            if self.balance:
                if getattr(self.worker, "waiting", False):
                    self.balance.native_active -= 1
                    self.worker.waiting = False
                self.balance.sample(0, size, seconds)
                if self.balance.cost[1] is None:
                    self.first_sample.notify_all()

    def _drained(self, future):
        with self.lock:
            self.pending -= 1
        self.slots.release()

    def probe_limit(self, n):
        if self.failures >= 3:
            return self.deadline
        if not self.balance:
            return min(.090, self.deadline)
        cost = self.balance.cost[1] or 0.
        estimate = max(.016, n / (512*MIB), 2 * cost * n / UNIT)
        return min(self.deadline, estimate * 2**self.failures)

    def __call__(self, path, offset, dst):
        if self.primary_only:
            return None
        # Native fallback is synchronous on this same upstream worker. Its
        # next job retires an abandoned sample even if a read raised.
        if self.balance and getattr(self.worker, "waiting", False):
            with self.lock:
                self.balance.native_active -= 1
                self.worker.waiting = False
        result = self._route(path, offset, dst)
        if result is None and self.balance:
            with self.lock:
                self.balance.native_active += 1
                self.worker.waiting = True
        return result

    def _route(self, path, offset, dst):
        n = len(dst)
        p = Path(os.path.abspath(path))
        entry = self.files.get(p)
        block, inner = divmod(offset, STRIPE)
        mirror = entry and entry[1]["mirror"]
        if (not entry or offset < 0 or n <= 0 or offset+n > entry[1]["src"][2]
                or (not mirror and (block % 2 or inner+n > STRIPE or (block+1)*STRIPE > entry[1]["src"][2]))
                or (mirror and not self.balance and block % 2)):
            with self.lock:
                self.stats["primary"] += 1
            return None
        side, rec = entry
        with self.lock:
            if side in self.quarantined:
                self.stats["quarantined"] += 1
                return None
            # On a full mirror let one request on each path start first. Waiting
            # workers release the lock. Never depend on a completion for progress.
            b = self.balance
            if (mirror and b and n >= UNIT and b.active and b.native_active and
                    b.cost == [None, None] and not self.blocked):
                self.first_sample.wait_for(lambda: any(b.cost) or self.blocked or side in self.quarantined,
                                           timeout=min(.016, self.deadline))
                if side in self.quarantined:
                    self.stats["quarantined"] += 1
                    return None
            if self.pending or self.probing or time.monotonic() < self.blocked:
                self.stats["cooling"] += 1
                return None
            if self.balance and self.balance.at_limit():
                self.stats["throttled"] += 1
                return None
            if self.nominal and b.active >= self.nominal:
                primary, replica = b.cost
                if primary < 2 * replica or b.ramp < 1.:
                    self.stats["throttled"] += 1
                    return None
                self.stats["burst"] += 1
            if self.balance and not self.blocked and not self.balance.select(mirror):
                self.stats["balanced_primary"] += 1
                return None
            if not self.slots.acquire(blocking=False):
                self.stats["saturated"] += 1
                return None
            generation = self.generation
            if self.balance:
                self.balance.active += 1
            probe = self.probing = bool(self.blocked)
            if probe:
                self.stats["probes"] += 1
        release = True
        try:
            if stamp(p) != rec["src"]:
                raise ValueError("Primary changed while in use; stop and rebuild")
            pos = offset if mirror else block//2*STRIPE + inner
            direct = self.readinto and not probe and pos % UNIT == n % UNIT == 0
            job = None
            try:
                start = time.monotonic()
                if direct:
                    # A live read owns dst until it finishes, even after the deadline.
                    read_into(side, rec, pos, dst)
                    if time.monotonic() - start > self.deadline:
                        raise TimeoutError("Late synchronous replica read")
                else:
                    job = self.pool.submit(read_copy, side, rec, pos, n)
                    timeout = self.deadline
                    if probe:
                        timeout = self.probe_limit(n)
                    data = job.result(timeout=timeout)
            except (InvalidReplica, FileNotFoundError):
                with self.lock:
                    self.stats["errors"] += 1
                    self.quarantined.add(side)
                    self.first_sample.notify_all()
                return None
            except (TimeoutError, OSError) as error:
                late = isinstance(error, TimeoutError)
                with self.lock:
                    self.stats["late" if late else "errors"] += 1
                    self.generation += 1
                    if probe:
                        self.failures = min(self.failures+1, 4 if self.balance else 3)
                    delay = self.cooldown * 2**self.failures
                    if self.balance:
                        delay = min(delay, (.12, .25, .5, 1., 2.)[self.failures])
                    if not late:
                        delay = 45.
                    self.blocked = max(self.blocked, time.monotonic()+delay)
                    self.first_sample.notify_all()
                    if job is not None:
                        self.pending += 1
                if job is not None:
                    release = False
                    job.add_done_callback(self._drained)
                return None
            if not direct:
                dst[:] = data
            elapsed = time.monotonic() - start
            with self.lock:
                if self.balance and generation == self.generation:
                    self.stats["replica_us"] += round(elapsed * 1e6)
                    self.balance.success(n, elapsed, probe)
                    if self.balance.cost[0] is None:
                        self.first_sample.notify_all()
                if direct:
                    self.stats["readinto_bytes"] += n
                self.stats["hits"] += 1
                self.stats["replica_bytes"] += n
                if probe and generation == self.generation:
                    self.blocked = self.failures = 0
                    self.stats["recovered"] += 1
            return n
        finally:
            if probe or self.balance:
                with self.lock:
                    if probe:
                        self.probing = False
                    if self.balance:
                        self.balance.active -= 1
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
        if route.primary_only:
            print("Calibration selected native reads", file=sys.stderr)
            return cli.main(argv)
        if route.balance:
            if "on_primary_read" not in inspect.signature(cli.main).parameters:
                raise RuntimeError("--adaptive requires the upstream on_primary_read hook")
            return cli.main(argv, direct_read=route, on_primary_read=route.on_primary_read)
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
    ap.add_argument("--deadline-ms", type=float)
    ap.add_argument("--profile", type=Path, help="Apply the profile saved by calibrate.py")
    ap.add_argument("--mirror", action="store_true",
                    help="For plan/prepare: replicate all bytes, including partial stripes")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--adaptive", action="store_true",
                    help="Balance reads by observed cost on both drives (requires on_primary_read)")
    ap.add_argument("--readinto", action="store_true",
                    help="Read whole verification blocks synchronously into the destination")
    ns = ap.parse_args(argv[:split])
    if ns.command != "run":
        if split < len(argv) or ns.readinto or ns.adaptive or ns.profile:
            ap.error("Only run accepts --adaptive, --readinto or arguments after --")
        if ns.command == "verify":
            if ns.mirror:
                ap.error("verify detects the layout automatically")
            return verify(ns.source, ns.target)
        {"plan": plan, "prepare": prepare}[ns.command](ns.source, ns.target, mirror=ns.mirror)
        return 0
    if ns.mirror:
        ap.error("run detects the layout automatically")
    if not ns.upstream:
        ap.error("run needs --upstream")
    if ns.profile and (ns.workers is not None or ns.deadline_ms is not None or ns.readinto or ns.adaptive):
        ap.error("--profile replaces --workers, --deadline-ms, --adaptive and --readinto")
    workers = ns.workers if ns.workers is not None else (12 if ns.adaptive else 6)
    deadline = ns.deadline_ms if ns.deadline_ms is not None else 240.
    with Router(ns.source, ns.target, workers, deadline, readinto=ns.readinto,
                adaptive=ns.adaptive, profile=ns.profile) as route:
        try:
            return run_cli(ns.upstream, ns.source, route, argv[split+1:])
        finally:
            print("SSD router", json.dumps(route.stats, sort_keys=True), file=sys.stderr)
            if not route.primary_only and not route.stats["hits"]:
                print("No replica hits. Do not count this as a dual-SSD run.", file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as error:
        raise SystemExit(str(error)) from error
