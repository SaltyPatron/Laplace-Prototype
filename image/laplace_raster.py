"""Count new trajectory vertices for opaque RGB rasters with cached pixel IDs.

Run python3 image/laplace_raster.py. Exact tuples stand in for IDs. The model
covers non-singleton rows and one row group, with identical role fields.
"""
import csv
import sys
from itertools import groupby
from random import Random


def runs(items):
    return sum(1 for _ in groupby(items))


class Store:
    def __init__(self):
        self.rows = set()
        self.roots = set()

    def record(self, rows):
        root = tuple(rows)
        if not 2 <= len(root) <= 4096 or len(root[0]) < 2:
            raise ValueError("expected 2..4096 rows of width >= 2")
        if any(len(row) != len(root[0]) for row in root):
            raise ValueError("inconsistent row widths")
        if root in self.roots:
            return 0, 0, 0, 0
        new_rows = set(root) - self.rows
        pixels = sum(map(runs, new_rows))
        row_runs = runs(root)
        self.rows.update(new_rows)
        self.roots.add(root)
        return len(new_rows), pixels, row_runs, 32 * (pixels + row_runs)


def main():
    blue, white = 0x87CEEB, 0xFFFFFF
    solid = [(blue,) * 1000] * 100
    stripes = [(blue, white) * 500] * 100
    diagonal = [tuple(white if x == y else blue for x in range(1000))
                for y in range(100)]
    rng = Random(42)
    noise = [tuple(rng.randrange(1 << 24) for _ in range(1000))
             for _ in range(100)]
    mixed = solid[:50] + stripes[50:]
    store = Store()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['case', 'new_rows', 'new_pixel_runs', 'new_row_runs', 'new_bytes'])
    for name, rows, expected in [
        ('solid', solid, 64),
        ('stripes', stripes, 32032),
        ('diagonal', diagonal, 12768),
        ('random', noise, 3203200),
        ('mixed_cold', mixed, 32096),
        ('mixed_shared', mixed, 64),
        ('mixed_repeat', mixed, 0),
    ]:
        result = (Store() if name == 'mixed_cold' else store).record(rows)
        if result[-1] != expected:
            raise AssertionError((name, result, expected))
        out.writerow([name, *result])


if __name__ == '__main__':
    main()
