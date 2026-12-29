"""Portable, blocking reference reader. Python stdlib only. No CUDA or model imports.
A read returns only after both queues finish. It never writes to the source.
The MAGI-2 benchmark uses a separate Windows direct I/O implementation."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

BLOCK = 32 << 20

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def build(source, sidecar, block=BLOCK):
    """Duplicate even full blocks, preserving the entire primary file."""
    source, sidecar = Path(source), Path(sidecar)
    if block <= 0:
        raise ValueError('positive block size required')
    manifest = Path(str(sidecar)+'.json')
    if manifest.exists():
        raise FileExistsError(manifest)
    before = source.stat()
    ranges = []
    main, extra = hashlib.sha256(), hashlib.sha256()
    with source.open('rb') as src, sidecar.open('xb') as dst:
        for offset in range(0, before.st_size, block):
            buf = src.read(block)
            main.update(buf)
            if offset % (block*2) == 0 and len(buf) == block:
                dst.write(buf)
                extra.update(buf)
                ranges.append(offset)
        dst.flush()
        os.fsync(dst.fileno())
    if source.stat().st_mtime_ns != before.st_mtime_ns or digest(sidecar) != extra.hexdigest():
        raise IOError('source changed or sidecar failed verification')
    with manifest.open('x') as f:
        json.dump(dict(file=source.name,block=block,ranges=ranges,base=main.hexdigest(),
                       sha256=extra.hexdigest(),stamp=[before.st_mtime_ns,sidecar.stat().st_mtime_ns]),f)
    return manifest

class Reader:
    """Open immutable files, verify once and reuse for many range reads."""
    def __init__(self, source, sidecar, manifest=None):
        self.files = Path(source), Path(sidecar)
        j = json.loads(Path(manifest or str(sidecar)+'.json').read_bytes())
        self.stamp = j['stamp']
        self.size = self.files[0].stat().st_size
        self.block = j.get('block', BLOCK)
        ranges = j['ranges']
        if (self.block <= 0 or self.files[0].name != j['file']
            or self.files[1].stat().st_size != self.block * len(ranges)
            or any(o<0 or o+self.block>self.size for o in ranges)
            or any(y-x<self.block for x,y in zip(ranges,ranges[1:]))):
            raise ValueError('invalid manifest')
        self._check()
        # Check every mapping, not only the two individual file digests.
        with self.files[0].open('rb') as a, self.files[1].open('rb') as b:
            for o in ranges:
                a.seek(o)
                if a.read(self.block) != b.read(self.block):
                    raise IOError('mismatched block')
        if digest(self.files[0]) != j['base'] or digest(self.files[1]) != j['sha256']:
            raise IOError('digest mismatch')
        self._check()
        self.ranges = ranges
        self.pool = ThreadPoolExecutor(max_workers=2)
    def _check(self):
        if [p.stat().st_mtime_ns for p in self.files] != self.stamp:
            raise IOError('file changed')
    def readinto(self, offset, buf):
        # Each worker opens an independent handle and writes disjoint regions.
        import bisect
        view = memoryview(buf).cast('B')
        end = offset + len(view)
        if view.readonly or offset<0 or end>self.size:
            raise ValueError('invalid destination or range')
        self._check()
        jobs = [[],[]]
        cur = offset
        i = bisect.bisect_right(self.ranges,offset-self.block)
        while i<len(self.ranges) and self.ranges[i]<end:
            pos = self.ranges[i]
            if cur<pos:
                jobs[0].append((cur,cur-offset,pos-offset))
            start,cur = max(pos,cur), min(pos+self.block,end)
            jobs[1].append((i*self.block+start-pos,start-offset,cur-offset))
            i+=1
        if cur<end:
            jobs[0].append((cur,cur-offset,end-offset))
        def copy(index):
            with self.files[index].open('rb',buffering=0) as f:
                for off,a,b in jobs[index]:
                    f.seek(off)
                    while a<b:
                        n=f.readinto(view[a:b])
                        if not n:raise EOFError(self.files[index].name)
                        a+=n
        tasks = []
        try:
            for k in (0,1):
                if jobs[k]:tasks.append(self.pool.submit(copy,k))
        finally:
            wait(tasks)
        for task in tasks:task.result()
        self._check()
        return tuple(sum(b-a for _,a,b in part) for part in jobs)
    def __enter__(self):return self
    def __exit__(self,*args):self.pool.shutdown()
