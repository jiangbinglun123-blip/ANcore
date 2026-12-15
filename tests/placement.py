import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
from placement import choose


class PlacementTest(unittest.TestCase):
    def test_exact_and_rounding(self):
        self.assertEqual(choose(10, 7), (96, (960,1607)))
        self.assertEqual(choose(10, 7, budgets=(1209, 1367)), (120, (1200,1367)))
        self.assertEqual(choose(10, 7, budgets=(1800, 1007)), (156, (1560,1007)))
        self.assertEqual(choose(10, 7, budgets=(2000, 2000))[0], 128)

    def test_impossible(self):
        for budgets in [(1200, 1366), (9, 10000), (10000, 16)]:
            with self.assertRaises(ValueError):
                choose(10, 7, budgets=budgets)
        with self.assertRaises(ValueError):
            choose(10, 7, 128, (1200, 1400))

    def test_against_enumeration(self):
        for cuda in range(0,1000,17):
            for hip in range(0,1000,19):
                valid = [k for k in range(1,256) if 3*k<=cuda and 3*(256-k)+11<=hip]
                if valid:
                    expected = min(valid,key=lambda k: abs(k-128))
                    self.assertEqual(choose(3,11,budgets=(cuda,hip))[0],expected)
                else:
                    with self.assertRaises(ValueError):
                        choose(3,11,budgets=(cuda,hip))


if __name__ == "__main__":
    unittest.main()
