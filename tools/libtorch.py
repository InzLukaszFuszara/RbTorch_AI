"""Pinned LibTorch version and helpers shared by the audit tools.

The pinned version lives in LIBTORCH_VERSION at the repository root. Generators and checks read it
from here instead of hard-coding a release, so an upgrade changes one file (see ROADMAP.md, 2.1).
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = (ROOT / "LIBTORCH_VERSION").read_text(encoding="utf-8").strip()
TAG = "v" + VERSION
VERSION_HEADERS = ("torch/headeronly/version.h", "torch/csrc/api/include/torch/version.h")


def home(path=None):
    """LibTorch directory: the argument or $LIBTORCH."""
    return Path(path or os.environ["LIBTORCH"]).resolve()


def version_of(path=None):
    """Read MAJOR.MINOR.PATCH from the headers of a LibTorch (or torch wheel) directory."""
    include = home(path) / "include"
    for header in VERSION_HEADERS:
        file = include / header
        if file.is_file():
            text = file.read_text(encoding="utf-8")
            parts = [re.search(rf"#define TORCH_VERSION_{p}\s+(\d+)", text) for p in ("MAJOR", "MINOR", "PATCH")]
            if all(parts):
                return ".".join(m[1] for m in parts)
    raise SystemExit(f"No TORCH_VERSION_* macros under {include}")


def expect(version=None, path=None):
    """Stop unless the LibTorch in path/$LIBTORCH is the expected release.

    LIBTORCH_EXPECTED overrides the pin while a newer release is scanned for an upgrade.
    """
    version = version or os.environ.get("LIBTORCH_EXPECTED", VERSION)
    found = version_of(path)
    if found != version:
        raise SystemExit(f"Expected LibTorch {version}, found {found} in {home(path)}")
    return found


def cxx_standard(path=None):
    """C++ standard required by the LibTorch headers (TorchConfig.cmake forces C++20 since 2.10)."""
    config = home(path) / "share/cmake/Torch/TorchConfig.cmake"
    if config.is_file() and "cxx_std_20" in config.read_text(encoding="utf-8"):
        return "c++20"
    return "c++17"


def inventory(version=VERSION, profile="cpu"):
    """Frozen Clang inventory of a release (audit/libtorch-<version>-<profile>.tsv)."""
    return ROOT / "audit" / f"libtorch-{version}-{profile}.tsv"


def removed(changes=("removed",)):
    """IDs (and qualified name, type pairs) of audit/removed-*.tsv: declarations a newer pinned
    LibTorch no longer has. Generators that still read the older audit/scope.tsv skip them.
    Typed C++ bindings also pass "changed": the old signature of a changed ID is gone as well,
    while a dispatcher binding of the same schema name keeps working."""
    import csv
    found = set()
    for path in sorted((ROOT / "audit").glob("removed-*.tsv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream, delimiter="\t"):
                if r["change"] in changes:
                    found.update({r["id"], (r["cpp"], r["type"])})
    return found


def source_url(path, version=VERSION):
    """Raw upstream file of a release, for code copied from LibTorch sources."""
    return f"https://raw.githubusercontent.com/pytorch/pytorch/v{version}/{path}"


if __name__ == "__main__":
    import sys
    print(version_of(sys.argv[1] if len(sys.argv) > 1 else None) if os.getenv("LIBTORCH") or len(sys.argv) > 1
          else VERSION)
