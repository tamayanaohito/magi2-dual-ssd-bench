import ctypes
import threading
import time
import unittest
from bounded import ReplicaPool


class ReplicaTest(unittest.TestCase):
    def setUp(self):
        self.p = ReplicaPool(16, workers=1, deadline=.05, cooldown=.06)
        self.addCleanup(self.p.close)
        self.buf = ctypes.create_string_buffer(16)
        self.dst = ctypes.addressof(self.buf)

    def primary(self):
        ctypes.memset(self.dst, 65, 16)

    def read(self, ptr):
        assert ptr % 4096 == 0
        ctypes.memset(ptr, 66, 16)
        return 16

    def test_deadline_and_recovery(self):
        done = threading.Event()
        def hang(ptr):
            done.wait(3)
            return self.read(ptr)
        try:
            self.p.routed(hang, self.dst, self.primary)
            self.assertEqual(self.buf.raw, b'A'*16)
            self.assertEqual(self.p.snapshot()['late'], 1)
            time.sleep(.08)
            self.p.routed(self.read, self.dst, self.primary)
            self.assertEqual(self.p.snapshot()['cooling'], 1)
        finally:
            done.set()
        for i in range(100):
            if self.p.snapshot()['pending']==0:
                break
            time.sleep(.01)
        self.assertEqual(self.buf.raw, b'A'*16)
        self.p.routed(self.read, self.dst, self.primary)
        self.assertEqual(self.buf.raw, b'B'*16)

    def test_partial(self):
        self.p.routed(lambda ptr: 8, self.dst, self.primary)
        self.assertEqual(self.buf.raw, b'A'*16)
        self.assertEqual(self.p.snapshot()['errors'], 1)

    def test_replica_error_then_cooldown(self):
        def broken(ptr):
            self.read(ptr)
            raise OSError('replica unavailable')
        self.p.cooldown = 60
        self.p.routed(broken, self.dst, self.primary)
        self.assertEqual(self.p.snapshot()['errors'], 1)
        self.assertEqual(self.buf.raw, b'A'*16)
        self.p.routed(self.read, self.dst, self.primary)
        self.assertEqual(self.p.snapshot()['cooling'], 1)
        self.assertEqual(self.buf.raw, b'A'*16)

    def test_busy(self):
        temp = self.p.free.get_nowait()
        self.p.routed(self.read, self.dst, self.primary)
        self.p.free.put_nowait(temp)
        self.assertEqual(self.p.snapshot()['saturated'], 1)
        self.assertEqual(self.buf.raw, b'A'*16)

    def test_source_errors_propagate(self):
        def bad():
            raise OSError('primary failed')
        with self.assertRaisesRegex(OSError, 'primary failed'):
            self.p.routed(lambda ptr: 0, self.dst, bad)


if __name__ == '__main__':
    unittest.main()
