"""Check that the environment matches the one used for the analysis.

Usage:  python check_environment.py
Exits with status 1 if the Python version is not 3.11 or a package version
differs from requirements.txt. Also reports the PyTorch build.
"""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent / "requirements.txt"

mismatches = 0
python_version = platform.python_version()
print(f"Python {python_version} on {platform.system()} {platform.machine()}")
if not python_version.startswith("3.11."):
    print("  expected Python 3.11")
    mismatches += 1

print(f"\n{'package':<16}{'required':<12}{'installed':<16}")
for line in REQUIREMENTS.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, required = line.split("==")
    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = "not installed"
    status = "ok" if installed == required else "DIFFERENT"
    mismatches += status != "ok"
    print(f"{name:<16}{required:<12}{installed:<16}{status}")

try:
    import torch
    intel_build = (platform.machine() in ("x86_64", "AMD64")
                   and torch.backends.mkl.is_available())
    cpu_capability = torch.backends.cpu.get_cpu_capability()
except ImportError:
    intel_build = False
    cpu_capability = ""

print()
if intel_build:
    print("PyTorch build: x86-64 with Intel MKL, the build used for the published results.")
    if "AVX" in cpu_capability and "NO AVX" not in cpu_capability:
        print(f"CPU instructions used by PyTorch: {cpu_capability}.")
    else:
        print("PyTorch is running without AVX instructions. Under Rosetta 2, set\n"
              "ROSETTA_ADVERTISE_AVX=1 and activate the environment again (see environment.yml).")
else:
    print("PyTorch build: not the x86-64 build with Intel MKL used for the\n"
          "published analysis. See the notes at the top of environment.yml.")

if mismatches:
    print(f"\n{mismatches} difference(s) from the required versions.")
    sys.exit(1)
print("\nPython and all package versions match.")
