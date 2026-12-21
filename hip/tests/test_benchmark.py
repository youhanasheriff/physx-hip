# Copyright (c) 2026 Youhana Sheriff
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark import CASES, summarize


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.lines = [
            f"sample,{solver},{scene},{count},{trial},{cpu},2"
            for solver, scene, count in CASES
            for trial, cpu in enumerate([1, 3, 100, 2, 4])
        ]

    def test_medians_and_speedup(self):
        rows = list(summarize(["Device: test", *self.lines]))
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0][3:6], ("3.000000", "2.000000", "1.500000"))

    def test_invalid_results(self):
        for lines in (self.lines[:-1], self.lines * 2,
                      *([*self.lines[:-1], f"sample,TGS,contacts,8192,4,1,{bad}"]
                        for bad in ("nan", "inf", "-1", "0", "invalid"))):
            with self.assertRaises(ValueError):
                list(summarize(lines))


if __name__ == "__main__":
    unittest.main()
