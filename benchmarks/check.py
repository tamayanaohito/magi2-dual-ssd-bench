"""Recompute the Windows report. Optionally check one local render directory."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

data = json.loads(Path(__file__).with_name("windows.json").read_text(encoding="utf8"))
flow = data["dual_ssd"]
start = data["single_ssd_start"]
fusion = data["single_ssd_fusion"]
reference = flow["A1"]["sha256"]
runs = [*flow.values(), *start.values(), *fusion.values()]
if (len(runs) != 11 or len(reference) != 6 or
        any(r["sha256"] != reference for r in runs)):
    raise ValueError("Incomplete or inconsistent digest records")


def values(group, field):
    return [flow[f"{group}{i}"][field] for i in range(1, 4)]


for field in ("seconds", "steady", "copyGB", "GBps", "stall"):
    a, b = (median(values(g, field)) for g in "AB")
    print(f"{field:12} {a:9.3f} -> {b:9.3f}")
    if field == "seconds":
        print(f"Median reduction {a-b:.2f} s ({100*(a-b)/a:.2f}%)")
        pairs = [x-y for x,y in zip(values("A", field), values("B", field))]
        print(f"Median of paired reductions {median(pairs):.2f} s")
for name in ("baseline", "rolling1"):
    rows = start[name]["startup_trials"]
    if len(rows) != 3 or sum(r["full"] for r in rows) != 1:
        raise ValueError("Unexpected startup trial mix")
    print(name, "first streamed layer (s)", median(r["boundary"] for r in rows))
print(f"{len(runs)} sets of recorded digests agree. MP4 SHA-256", reference["mp4"])

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--outputs", type=Path, help="clip.mp4 and five single-tensor .safetensors files")
args = ap.parse_args()
if args.outputs:
    for key, digest in reference.items():
        path = args.outputs / ("clip.mp4" if key == "mp4" else key+".safetensors")
        with path.open("rb") as f:
            if key != "mp4":
                n = int.from_bytes(f.read(8), "little")
                if not 1 <= n <= 1 << 20:
                    raise ValueError(f"Invalid header in {path.name}")
                header = json.loads(f.read(n))
                if set(header) - {"__metadata__"} != {key}:
                    raise ValueError(f"Expected a single {key} tensor")
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"Mismatch in {path.name}")
    print("All six local outputs matched.")
