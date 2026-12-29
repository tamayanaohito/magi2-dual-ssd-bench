import json
import random
import tempfile
import unittest
from pathlib import Path
from ssd_pair import Reader, build

class Ranges(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a=Path(temp.name)/'weights'
        self.b=Path(temp.name)/'replica'
        self.data=random.Random(42).randbytes(79)
        self.a.write_bytes(self.data)
        self.m=build(self.a,self.b,8)
    def test_every_interval(self):
        with Reader(self.a,self.b) as r:
            for i in range(80):
                for j in range(i,80):
                    b=bytearray(j-i)
                    self.assertEqual(sum(r.readinto(i,b)),len(b))
                    self.assertEqual(b,self.data[i:j])
            self.assertEqual(r.readinto(0,bytearray(79)),(39,40))
            for i in (-1,79):
                with self.assertRaises(ValueError):r.readinto(i,bytearray(1))
    def test_corrupt(self):
        self.b.write_bytes(bytes(40))
        with self.assertRaises(IOError):Reader(self.a,self.b)
    def test_bad_mapping(self):
        d=json.loads(self.m.read_bytes())
        d['ranges'][1]=1
        self.m.write_text(json.dumps(d))
        with self.assertRaises(ValueError):Reader(self.a,self.b)
    def test_existing(self):
        with self.assertRaises(FileExistsError):build(self.a,self.b,8)
        self.assertEqual(self.a.read_bytes(),self.data)
if __name__=='__main__':unittest.main()
