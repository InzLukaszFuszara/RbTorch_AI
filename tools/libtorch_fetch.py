"""Assemble a CPU LibTorch directory from the torch wheel on PyPI.

Usage: python3 -B tools/libtorch_fetch.py VERSION DEST [--python python3]
       python3 -B tools/libtorch_fetch.py VERSION --windows

--windows prints the address and SHA-256 of the Windows x64 CPU wheel from the PyPI JSON API for
tools/windows_dependencies.ps1 (the wheel holds torch/include, torch/lib with the .lib import
libraries and DLLs, and torch/share, i.e. the layout of the LibTorch archive).

download.pytorch.org is not always reachable, while the Linux wheels on PyPI carry the same headers
and libraries (C++11 ABI). The wheel's libtorch.so links the CUDA libraries, so DEST/libtorch-<V>-cpu
gets symlinks to include/, share/, libc10.so and libtorch_cpu.so, the CUDA runtime and CUPTI from
their own wheels (libtorch_cpu.so needs them even without a GPU) and an empty stub libtorch.so.
DEST/torch-<V>/torch is the unpacked wheel (LIBTORCH for the --enable-cuda and --enable-python
variants). Nothing is built or tested.

Needs pip for the given Python and a C compiler (cc). The file has no other dependencies: the installation
guide downloads it alone, without the repository.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# The aarch64 wheel also carries Arm Compute Library, NVPL and libgfortran, needed by libtorch_cpu.so.
CPU_LIBS = ("libc10.so", "libtorch_cpu.so", "libgomp.so*", "libshm.so", "libarm_compute*.so", "libnvpl_*.so*",
            "libgfortran.so*")
RUNTIME = ("cudart", "cupti")


def pip(python, *args):
    subprocess.run([python, "-m", "pip", *args], check=True)


def check_tools(python):
    """Stop before the download when pip or cc is missing."""
    missing = []
    if subprocess.run([python, "-m", "pip", "--version"], capture_output=True).returncode:
        missing.append(("pip", "python3-pip"))
    if shutil.which("cc") is None:
        missing.append(("cc (C compiler)", "build-essential"))
    if missing:
        names = ", ".join(name for name, _ in missing)
        packages = " ".join(package for _, package in missing)
        raise SystemExit(f"Missing tools for {python}: {names}\n"
                         f"On Ubuntu or Debian run: sudo apt update && sudo apt install -y {packages}")


def wheel(python, version, dest):
    found = sorted(dest.glob(f"torch-{version}-*.whl"))
    if not found:
        pip(python, "download", "--no-deps", "--only-binary=:all:", "-d", str(dest), f"torch=={version}")
        found = sorted(dest.glob(f"torch-{version}-*.whl"))
    return found[0]


def unpack(archive, target):
    if (target / "torch/include").is_dir():
        return
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if n.startswith(("torch/include/", "torch/lib/", "torch/share/"))
                 or n in ("torch/version.py",)]
        zf.extractall(target, names)


def runtime_requirements(archive):
    """CUDA runtime and CUPTI pins from the wheel metadata (cu12: nvidia-*, cu13+: cuda-toolkit extras)."""
    with zipfile.ZipFile(archive) as zf:
        meta = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
        lines = [l for l in zf.read(meta).decode().splitlines() if l.startswith("Requires-Dist:")]
    pins = []
    for line in lines:
        spec = line.split(":", 1)[1].split(";")[0].strip()
        toolkit = re.match(r"cuda-toolkit\[[^\]]*\]\s*(==\S+)", spec)
        if toolkit:
            pins.append(f"cuda-toolkit[{','.join(RUNTIME)}]{toolkit[1]}")
        elif re.match(r"nvidia-cuda-(runtime|cupti)-cu\d+", spec):
            pins.append(spec.replace(" ", ""))
    return pins


def link(source, target):
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(source)


def assemble(torch, runtime, out):
    (out / "lib").mkdir(parents=True, exist_ok=True)
    for name in ("include", "share"):
        link(torch / name, out / name)
    for pattern in CPU_LIBS:
        for lib in sorted((torch / "lib").glob(pattern)):
            link(lib, out / "lib" / lib.name)
    for lib in sorted(runtime.rglob("lib*.so.*")):
        if re.match(r"lib(cudart|cupti)\.so\.\d+$", lib.name):
            link(lib.resolve(), out / "lib" / lib.name)
    stub = out / "lib/libtorch.so"
    if stub.is_symlink() or stub.exists():
        stub.unlink()
    subprocess.run(["cc", "-shared", "-x", "c", "/dev/null", "-o", str(stub)], check=True)
    missing = subprocess.run(["ldd", str(out / "lib/libtorch_cpu.so")], capture_output=True, text=True).stdout
    missing = [l.strip() for l in missing.splitlines() if "not found" in l]
    if missing:
        raise SystemExit("Unresolved libraries: " + "; ".join(missing))


def header_version(include):
    """MAJOR.MINOR.PATCH from the headers (same files as VERSION_HEADERS in tools/libtorch.py)."""
    for header in ("torch/headeronly/version.h", "torch/csrc/api/include/torch/version.h"):
        if (include / header).is_file():
            text = (include / header).read_text(encoding="utf-8")
            parts = [re.search(rf"#define TORCH_VERSION_{p}\s+(\d+)", text) for p in ("MAJOR", "MINOR", "PATCH")]
            if all(parts):
                return ".".join(m[1] for m in parts)
    return None


def windows(version, python_tag="cp312"):
    """Address and SHA-256 of the Windows x64 wheel (PyPI JSON API)."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/torch/{version}/json") as response:
        files = json.load(response)["urls"]
    name = f"torch-{version}-{python_tag}-{python_tag}-win_amd64.whl"
    for item in files:
        if item["filename"] == name:
            return item["url"], item["digests"]["sha256"]
    raise SystemExit(f"{name} is not on PyPI")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version")
    parser.add_argument("dest", type=Path, nargs="?")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--windows", action="store_true")
    args = parser.parse_args()
    if args.windows:
        url, sha256 = windows(args.version)
        print(f"{url}\n{sha256}")
        return
    if args.dest is None:
        parser.error("DEST is required")
    check_tools(args.python)
    dest = args.dest.resolve()
    (dest / "wheels").mkdir(parents=True, exist_ok=True)
    archive = wheel(args.python, args.version, dest / "wheels")
    torch_dir = dest / f"torch-{args.version}"
    unpack(archive, torch_dir)
    runtime = dest / f"runtime-{args.version}"
    pins = runtime_requirements(archive)
    if pins and not runtime.is_dir():
        pip(args.python, "install", "--quiet", "--target", str(runtime), *pins)
    out = dest / f"libtorch-{args.version}-cpu"
    assemble(torch_dir / "torch", runtime, out)
    found = header_version(out / "include")
    if found != args.version:
        raise SystemExit(f"Wheel headers report {found}")
    print(f"LIBTORCH={out}  # full wheel: {torch_dir / 'torch'}")
    shutil.rmtree(torch_dir / "torch/__pycache__", ignore_errors=True)


if __name__ == "__main__":
    main()
