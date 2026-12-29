"""Deadline for optional replicas. Only the caller writes into the model buffer."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import ctypes
from queue import LifoQueue, Empty
import threading
import time


class ReplicaPool:
    def __init__(self, size, workers=6, deadline=0.24, cooldown=45.0):
        if min(size, workers, deadline, cooldown) <= 0:
            raise ValueError("positive limits required")
        self.size, self.deadline, self.cooldown = size, deadline, cooldown
        self.lock = threading.Lock()
        self.free = LifoQueue(workers)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="replica")
        self.blocked_until = 0.0
        self.pending = 0
        self.metrics = dict(used=0, cooling=0, saturated=0, late=0, errors=0,
                            primary=0, primary_max_s=0., replica_max_s=0.)
        for _ in range(workers):
            self.free.put(ctypes.create_string_buffer(size+4095))

    def snapshot(self):
        with self.lock:
            return dict(self.metrics, pending=self.pending, seconds_left=round(
                max(0., self.blocked_until-time.monotonic()), 2))

    def primary(self, job):
        t = time.monotonic()
        job()
        dt = time.monotonic()-t
        with self.lock:
            self.metrics['primary'] += 1
            self.metrics['primary_max_s'] = max(self.metrics['primary_max_s'], dt)

    def _fill(self, read, ptr):
        t = time.monotonic()
        try:
            if read(ptr) != self.size:
                raise OSError('short replica read')
        finally:
            with self.lock:
                self.metrics['replica_max_s'] = max(self.metrics['replica_max_s'], time.monotonic()-t)

    def _resume(self, task, buffer):
        # A timed-out worker can only touch its private buffer until it exits.
        self.free.put_nowait(buffer)
        with self.lock:
            self.pending -= 1

    def routed(self, read, dst, original):
        with self.lock:
            skip = self.pending or time.monotonic() < self.blocked_until
            if skip:
                self.metrics['cooling'] += 1
        if skip:
            return self.primary(original)
        try:
            buf = self.free.get_nowait()
        except Empty:
            with self.lock:
                self.metrics['saturated'] += 1
            return self.primary(original)
        ptr = (ctypes.addressof(buf)+4095) & ~4095
        task = self.pool.submit(self._fill, read, ptr)
        try:
            task.result(timeout=self.deadline)
        except (OSError, TimeoutError) as exc:
            with self.lock:
                self.metrics['late' if isinstance(exc, TimeoutError) else 'errors'] += 1
                self.blocked_until = time.monotonic()+self.cooldown
                self.pending += 1
            task.add_done_callback(lambda done: self._resume(done, buf))
            print('replica fallback',type(exc).__name__,round(time.monotonic(),3),flush=True)
            return self.primary(original)
        except BaseException:
            task.add_done_callback(lambda done: self.free.put_nowait(buf))
            raise
        try:
            ctypes.memmove(dst, ptr, self.size)
            with self.lock:
                self.metrics['used'] += 1
        finally:
            self.free.put_nowait(buf)

    def close(self):
        self.pool.shutdown(wait=True)
