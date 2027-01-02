import json
from pathlib import Path
import tempfile
import unittest

import calibrate as cal
import dual_ssd as ds


class CalibrationTests(unittest.TestCase):
    def test_selection(self):
        baseline = [dict(workers=0, seconds=1.) for _ in range(3)]
        def result(times, **opts):
            trials = [dict(dict(workers=4, seconds=t, hits=2, errors=0, late=0), **opts) for t in times]
            return cal.choose(baseline + trials)
        self.assertEqual(result([.5, .6, 1.1]),4)
        self.assertEqual(result([.5, 1., 1.1]),0)
        self.assertEqual(result([.98]*3),0)
        self.assertEqual(result([.5]*3,device_ok=False),0)
        for field, value in (("errors",1), ("late",1), ("hits",0)):
            self.assertEqual(result([.5]*3, **{field:value}),0)

    def test_fresh_regions(self):
        p = Path("w")
        def windows(n,mirror):
            return cal.windows({p:(p,dict(mirror=mirror,src=[0,0,cal.SIZE*n,0]))})
        with self.assertRaises(ValueError):
            windows(20,False)
        with self.assertRaises(ValueError):
            windows(14,True)
        self.assertEqual(len({w[0] for w in windows(15,True)}),15)

    def test_profile_guards(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/"sample.safetensors"
            src.write_bytes(bytes(1024))
            target = Path(d)/"mirror"
            ds.prepare(src,target,mirror=True)
            path = Path(d)/"profile.json"
            def configure(**kw):
                cfg = dict(version=1,id=ds.profile_id(target),workers=4,deadline_ms=56,
                           seconds_per_mib=[.001,.002])
                path.write_text(json.dumps(dict(cfg,**kw)))
                return ds.Router(src,target,profile=path)
            with configure() as r:
                self.assertEqual(r.balance.cost,[.001,.002])
                self.assertEqual(r.deadline,.056)
            with configure(workers=0) as r:
                self.assertTrue(r.primary_only)
                self.assertIsNone(r(src,0,bytearray(10)))
            with configure(workers=1) as r:
                r.balance.window = 2
                r.balance.active = 1
                r.balance.cost = [.001,.001]
                self.assertIsNone(r(src,0,bytearray(10)))
                r.balance.cost = [.010,.001]
                r.balance.credit = .5
                self.assertEqual(r(src,0,bytearray(10)),10)
                self.assertEqual(r.stats["burst"],1)
            for bad in (dict(workers=-1),dict(workers=True),dict(deadline_ms=0),dict(id=[]),
                        dict(seconds_per_mib=[float('nan'),1.])):
                with self.assertRaises(ValueError):
                    configure(**bad)


if __name__ == "__main__":
    unittest.main()
