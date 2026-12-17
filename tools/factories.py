"""Generate factory allowlist and signature table from the pinned headers."""
import csv

import libtorch
import re
from pathlib import Path

ext = Path("ext/rbtorch_ai")
registered = set(re.findall(r'^\{"(\w+)"', (ext / "operators.inc").read_text(), re.M))
names = set()
with open(libtorch.inventory()) as src, open("audit/factories.tsv", "w") as dst:
    writer = csv.writer(dst, delimiter="\t", lineterminator="\n")
    writer.writerow(["cpp", "type", "ruby"])
    for row in csv.DictReader(src, delimiter="\t"):
        name = row["cpp"].removeprefix("torch::")
        if (row["header"].endswith("/variable_factories.h") and "TensorOptions" in row["type"]
                and not name.startswith(("_", "sparse_")) and name in registered):
            names.add(name)
            writer.writerow([row["cpp"], row["type"], "RbTorchAI." + name])
(ext / "factories.inc").write_text("".join(f'"{name}",\n' for name in sorted(names)))
