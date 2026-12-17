"""Store only the differences between a backend inventory and the CPU baseline."""
import csv
import sys

import libtorch


def inventory(path):
    with open(path) as src:
        reader = csv.reader(src, delimiter="\t")
        columns = next(reader)
        if columns != ["cpp", "type", "header", "line", "ruby_candidates"]:
            raise ValueError(f"Unexpected columns in {path}")
        rows = set(map(tuple, reader))
        if not rows:
            raise ValueError(f"Empty inventory in {path}")
        return columns, rows


columns, cpu = inventory(libtorch.inventory())
_, backend = inventory(sys.argv[1])
writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
writer.writerow(["change", *columns])
for sign, rows in [("+", backend - cpu), ("-", cpu - backend)]:
    for row in sorted(rows):
        writer.writerow([sign, *row])
