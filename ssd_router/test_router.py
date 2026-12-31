"""Small CPU tests. No torch, GPU or model required."""
import os
import sys
import threading
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_ssd as ds


class RouterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.src, self.dest = self.base/"a.safetensors", self.base/"replicas"
        self.data = os.urandom(7*4096+53)
        self.src.write_bytes(self.data)
        for name, value in (("STRIPE",4096), ("UNIT",1024)):
            ctx = patch.object(ds,name,value)
            ctx.start()
            self.addCleanup(ctx.stop)
        ds.prepare(self.src,self.dest)
        self.side = self.dest/(self.src.name+".replica")

    def test_coverage_and_offsets(self):
        ds.verify(self.src,self.dest)
        with ds.Router(self.src,self.dest) as r:
            for pos in range(0,7*4096,4096):
                buf = bytearray(2048)
                result = r(self.src,pos+33,buf)
                if pos % 8192 == 0:
                    self.assertEqual(result,2048)
                    self.assertEqual(buf,self.data[pos+33:pos+2081])
                else:
                    self.assertIsNone(result)
            for pos in (-10,4000,7*4096,8*4096):
                self.assertIsNone(r(self.src,pos,buf))
            self.assertIsNone(r(self.base/"other",0,buf))

    def test_no_replacement(self):
        with self.assertRaises(FileExistsError):
            ds.prepare(self.src,self.dest)
        self.assertEqual(self.src.read_bytes(),self.data)

    def test_delayed_worker_cannot_overwrite_destination(self):
        release = threading.Event()
        def blocked(*a):
            release.wait(5)
            return b"x"*16
        with ds.Router(self.src,self.dest,workers=1,deadline_ms=10,cooldown=.03) as r:
            buf = bytearray(16)
            try:
                with patch.object(ds,"read_copy",blocked):
                    self.assertIsNone(r(self.src,0,buf))
                    self.assertEqual(r.stats["late"],1)
                    buf[:] = b"y"*16
                    self.assertIsNone(r(self.src,0,bytearray(16)))
            finally:
                release.set()
            r.pool.submit(lambda: None).result()
            self.assertEqual(buf,b"y"*16)
            with patch.object(ds.time,"monotonic",return_value=r.blocked+1):
                self.assertEqual(r(self.src,0,buf),16)
            self.assertEqual(r.stats["recovered"],1)
            self.assertEqual(buf,self.data[:16])

    def test_missing(self):
        self.side.unlink()
        with ds.Router(self.src,self.dest) as r:
            self.assertIsNone(r(self.src,0,bytearray(100)))
            self.assertEqual(r.stats["errors"],1)

    def test_corruption_even_with_restored_mtime(self):
        st=self.side.stat()
        with self.side.open("r+b") as f:
            f.write(bytes([self.data[0]^255]))
        os.utime(self.side,ns=(st.st_atime_ns,st.st_mtime_ns))
        with self.assertRaises(OSError):
            ds.verify(self.src,self.dest)
        with ds.Router(self.src,self.dest) as r:
            buf=bytearray(1024)
            self.assertIsNone(r(self.src,0,buf))
            self.assertEqual(buf,bytearray(1024))

    def test_stale_source(self):
        self.src.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ds.Router(self.src,self.dest)

    def test_aligned_and_partial(self):
        with ds.Router(self.src,self.dest,readinto=True) as r:
            buf=bytearray(2048)
            for off in (9216, 23):
                self.assertEqual(r(self.src,off,buf),len(buf))
                self.assertEqual(buf,self.data[off:off+len(buf)])
            self.assertEqual(r.stats["readinto_bytes"],2048)
            self.assertEqual(r.stats["replica_bytes"],4096)

    def test_sync_corruption(self):
        stat=self.side.stat()
        with self.side.open("r+b") as f:
            f.write(bytes([self.data[0]^1]))
        os.utime(self.side,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        with ds.Router(self.src,self.dest,readinto=True) as r:
            buf=bytearray(1024)
            self.assertIsNone(r(self.src,0,buf))
            self.assertEqual(r.stats["errors"],1)
            self.assertEqual(r.stats["readinto_bytes"],0)
            self.assertEqual(r.pending,0)

    def test_sync_timeout_and_probe(self):
        with ds.Router(self.src,self.dest,readinto=True,workers=1) as r:
            buf=bytearray(1024)
            with patch.object(ds.time,"monotonic",side_effect=[0.,1.,2.,3.]):
                self.assertIsNone(r(self.src,0,buf))
            self.assertEqual(r.stats["late"],1)
            self.assertEqual(r.pending,0)
            r.blocked=ds.time.monotonic()-.01
            with patch.object(ds,"read_into",side_effect=AssertionError("probe must stage")):
                self.assertEqual(r(self.src,0,buf),len(buf))
            self.assertEqual(r.stats["recovered"],1)
            self.assertEqual(buf,self.data[:1024])

    def test_native_binding(self):
        root=self.base/"native_example"
        package=root/"backend"
        package.mkdir(parents=True)
        (package/"w4a8_ops.py").write_text(
            "def PreadSafetensors(path, *, direct_read=None): return direct_read\n"
            "original=PreadSafetensors\n",encoding="utf8")
        (root/"cli_test.py").write_text(
            "from native_example.backend import w4a8_ops as ops\n"
            "def main(argv, *, direct_read=None):\n"
            "    assert ops.PreadSafetensors is ops.original\n"
            "    assert argv[0]=='--unet' and argv[2:]==['--seed','42']\n"
            "    return direct_read(argv[1],0,bytearray(1024))\n",encoding="utf8")
        try:
            with ds.Router(self.src,self.dest) as r:
                self.assertEqual(ds.run_cli(root,self.src,r,["--seed","42"]),1024)
        finally:
            for name in list(sys.modules):
                if name=="native_example" or name.startswith("native_example."):
                    sys.modules.pop(name)

    def test_process_binding_and_cleanup(self):
        # Miniature CLI stub exercises forwarding and restoration on SystemExit.
        root=self.base/"example_engine"
        package=root/"backend"
        package.mkdir(parents=True)
        (package/"w4a8_ops.py").write_text(
            "def PreadSafetensors(path, *, direct_read=None): return direct_read\n"
            "original=PreadSafetensors\n",encoding="utf8")
        (root/"cli_test.py").write_text(
            "from example_engine.backend import w4a8_ops as ops\n"
            "import sys\n"
            "def main():\n"
            "    assert sys.argv[1]=='--unet' and sys.argv[3:]==['--seed','42']\n"
            "    buf=bytearray(1024)\n"
            "    assert ops.PreadSafetensors(sys.argv[2])(sys.argv[2],0,buf)==1024\n"
            "    raise SystemExit(0)\n",encoding="utf8")
        old_path,old_argv=sys.path[:],sys.argv
        try:
            with ds.Router(self.src,self.dest) as r:
                with self.assertRaises(SystemExit) as result:
                    ds.run_cli(root,self.src,r,["--seed","42"])
                self.assertEqual(result.exception.code,0)
                self.assertEqual(r.stats["hits"],1)
                ops=sys.modules["example_engine.backend.w4a8_ops"]
                self.assertIs(ops.PreadSafetensors,ops.original)
                self.assertIs(sys.argv,old_argv)
                self.assertEqual(sys.path,old_path)
        finally:
            for name in list(sys.modules):
                if name=="example_engine" or name.startswith("example_engine."):
                    sys.modules.pop(name)

    def test_multi_shard_and_concurrency(self):
        other = self.base/"b.safetensors"
        other.write_bytes(self.data[::-1])
        out=self.base/"new"
        ds.prepare(self.base,out)
        ds.verify(self.base,out)
        with ds.Router(self.base,out,workers=2) as r:
            def get(i):
                p,expected=(self.src,self.data) if i%2 else (other,self.data[::-1])
                off=(i%4)*8192
                buf=bytearray(4096)
                if r(p,off,buf) is None:
                    buf[:]=p.read_bytes()[off:off+4096]
                self.assertEqual(buf,expected[off:off+4096])
            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(get,range(120)))
            self.assertGreater(r.stats['hits'],0)
            self.assertEqual(r.stats['hits']+r.stats['saturated'],120)


if __name__=="__main__":
    unittest.main()
