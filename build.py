#!/usr/bin/env python3
"""Build a standalone GuitarBench executable for the current operating system."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", action="store_true", help="Keep a console window for troubleshooting")
    parser.add_argument("--onedir", action="store_true", help="Build a folder instead of one portable file")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run the unit tests before building")
    parser.add_argument("--name", default="GuitarBench", help="Executable name")
    args = parser.parse_args()

    if importlib.util.find_spec("PyInstaller") is None:
        print("PyInstaller is required. Run: python -m pip install -r requirements-dev.txt")
        return 1
    if any(importlib.util.find_spec(module) is None for module in ("numpy", "sounddevice", "PIL")):
        print("Application dependencies are missing. Run: python -m pip install -r requirements.txt")
        return 1

    if not args.skip_tests:
        print("Running tests before packaging…")
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT)
        if result.returncode:
            print("Build stopped because a test failed.")
            return result.returncode

    import PyInstaller.__main__

    command = [
        str(ROOT / "run.py"),
        "--name", args.name,
        "--clean", "--noconfirm",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build" / "pyinstaller"),
        "--specpath", str(ROOT / "build"),
        "--paths", str(ROOT),
        "--collect-submodules", "guitarbench",
        "--hidden-import", "sounddevice",
        "--add-data", f"{ROOT / 'assets'}{os.pathsep}assets",
    ]
    # sounddevice's Windows and macOS wheels keep PortAudio in this companion
    # package. Linux distributions normally provide PortAudio separately.
    if importlib.util.find_spec("_sounddevice_data") is not None:
        command.extend(("--collect-all", "_sounddevice_data"))
    command.append("--onedir" if args.onedir else "--onefile")
    if not args.console:
        command.append("--windowed")
    if os.name == "nt" and (ROOT / "assets" / "guitarbench.ico").exists():
        command.extend(("--icon", str(ROOT / "assets" / "guitarbench.ico")))
    elif sys.platform == "darwin" and (ROOT / "assets" / "guitarbench.icns").exists():
        command.extend(("--icon", str(ROOT / "assets" / "guitarbench.icns")))

    print("Building GuitarBench…")
    PyInstaller.__main__.run(command)
    suffix = ".exe" if os.name == "nt" else ""
    output = ROOT / "dist" / (args.name + suffix) if not args.onedir else ROOT / "dist" / args.name
    if output.exists():
        print(f"\nDone: {output}")
        if not args.onedir:
            print("Copy this single file to another computer running the same operating system.")
        return 0
    print("PyInstaller finished, but the expected output was not found.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
