"""Best-effort local device read counters. No writes, elevation or cache flush."""
import os
from pathlib import Path
import subprocess
import sys


def read_bytes(path):
    try:
        path = Path(path).resolve(strict=True)
        if sys.platform == "linux":
            node = Path("/sys/dev/block") / f"{os.major(path.stat().st_dev)}:{os.minor(path.stat().st_dev)}"
            if not node.exists():
                # FUSE mounts can have an anonymous device number.
                src = subprocess.check_output(["findmnt", "-n", "-o", "SOURCE", "--target", str(path)],
                                             text=True, timeout=3).split("[")[0].strip()
                if not src.startswith("/dev/"):
                    return None
                node = Path("/sys/class/block") / Path(src).resolve().name
            return 512 * int((node / "stat").read_text().split()[2])
        if os.name == "nt" and len(path.drive) == 2:
            import ctypes as c
            k = c.WinDLL("kernel32", use_last_error=True)
            k.CreateFileW.restype = c.c_void_p
            handle = c.c_void_p(k.CreateFileW("\\\\.\\" + path.drive, 0, 3, None, 3, 0, None))
            if handle.value == c.c_void_p(-1).value:
                return None
            try:
                buf, count = c.create_string_buffer(128), c.c_ulong()
                if k.DeviceIoControl(handle, 0x70020, None, 0, buf, len(buf), c.byref(count), None) and count.value >= 8:
                    return int.from_bytes(buf[:8], "little")
            finally:
                k.CloseHandle(handle)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return None
