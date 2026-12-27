"""Build the optional native kernel with GNU g++ and libstdc++."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def gnu_command():
    """Return the compiler command, including a local SDK on macOS."""
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("Set CXX to an installed GNU g++ executable.")
    version_text = subprocess.check_output([compiler, "--version"], text=True)
    if "clang" in version_text.lower():
        raise RuntimeError("Apple/Clang g++ is not GNU g++. Set CXX explicitly.")
    if sys.platform != "darwin":
        return [compiler]
    sdk = os.environ.get("SDKROOT")
    if not sdk:
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    version = subprocess.check_output([compiler, "-dumpversion"], text=True).strip()
    machine = subprocess.check_output([compiler, "-dumpmachine"], text=True).strip()
    cxx = Path(compiler).resolve().parents[1] / "include/c++" / version.split(".")[0]
    if not cxx.is_dir():
        return [compiler, "-isysroot", sdk]
    # The fixed C headers shipped with a Homebrew bottle may be newer than
    # the available Apple SDK. Keep the selected SDK's C headers, together
    # with the compiler's own C++ standard library and built-in headers.
    internal = subprocess.check_output([compiler, "-print-file-name=include"], text=True).strip()
    includes = (cxx, cxx / machine, cxx / "backward", internal, Path(sdk) / "usr/include")
    flags = [token for include in includes for token in ("-isystem", str(include))]
    return [compiler, "-nostdinc", *flags, "-isysroot", sdk]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent / "cpp/forward_backward.cpp"
    subprocess.run([*gnu_command(), "-O3", "-shared", "-fPIC", "-std=c++17",
                    str(source), "-o", str(args.output)], check=True)


if __name__ == "__main__":
    main()
