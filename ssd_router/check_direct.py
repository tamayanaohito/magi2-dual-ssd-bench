"""Read a synthetic tensor through the upstream public API on real filesystems."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_ssd import MIB, Router, prepare, verify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("upstream", type=Path)
    ap.add_argument("primary", type=Path, help="Existing scratch directory on primary SSD")
    ap.add_argument("secondary", type=Path, help="Existing scratch directory on secondary SSD")
    ap.add_argument("--readinto", action="store_true", help="Exercise synchronous replica reads")
    ns = ap.parse_args()
    spec = importlib.util.spec_from_file_location("pread_safetensors",
            ns.upstream / "backend" / "pread_safetensors.py")
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    with tempfile.TemporaryDirectory(dir=ns.primary) as a, tempfile.TemporaryDirectory(dir=ns.secondary) as b:
        root, target = Path(a), Path(b) / "copies"
        src = root / "sample.safetensors"
        size = 99*MIB+37
        info = {"sample": {"dtype": "U8", "shape": [size], "data_offsets": [0,size]}}
        header = json.dumps(info).encode().ljust(256,b" ")
        expected = hashlib.sha256()
        with src.open("xb") as f:
            f.write(len(header).to_bytes(8,"little")+header)
            for pos in range(0,size,MIB):
                part = os.urandom(min(MIB,size-pos))
                expected.update(part)
                f.write(part)
        (root/"model.safetensors.index.json").write_text(
            json.dumps({"weight_map":{"sample":src.name}}),encoding="utf8")
        prepare(root,target)
        verify(root,target)
        for path in (src,root):
            with Router(path,target,deadline_ms=2000,readinto=ns.readinto) as route:
                with reader.PreadSafetensors(path,direct_io=True,direct_read=route) as model:
                    if not model.has_direct_io:
                        raise RuntimeError("Primary filesystem has no direct I/O")
                    data = model.read_tensor_direct("sample")
                    if hashlib.sha256(data.numpy()).digest() != expected.digest():
                        raise RuntimeError("Tensor bytes differ")
                    if not route.stats["hits"] or not route.stats["primary"]:
                        raise RuntimeError(f"Both paths required, saw {route.stats}")
                    if ns.readinto and not route.stats["readinto_bytes"]:
                        raise RuntimeError("No eligible aligned request reached readinto")
                    print("SHA-256 matched", "single" if path==src else "sharded", dict(route.stats))
                    del data
        # A missing replica must still give the exact same result.
        (target/(src.name+".replica")).rename(target/"offline")
        with Router(root,target,readinto=ns.readinto) as route:
            with reader.PreadSafetensors(root,direct_io=True,direct_read=route) as model:
                data=model.read_tensor_direct("sample")
                if not route.stats["errors"] or hashlib.sha256(data.numpy()).digest()!=expected.digest():
                    raise RuntimeError("Fallback failed")
                print("SHA-256 matched after secondary file removal")


if __name__ == "__main__":
    main()
