"""Optional Xft-enabled Tk runtime for Linux builds without font anti-aliasing.

Some Conda Tk builds only expose the old X11 bitmap fonts. Loading the bundled
Tcl/Tk shared libraries before importing tkinter gives those installations the
same smooth system-font rendering already provided by Windows and macOS. If the
runtime cannot load, GuitarBench simply uses the interpreter's normal Tk.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import sys


def configure_tk_runtime() -> None:
    """Prepare smooth Tk font rendering before tkinter is first imported."""
    if not sys.platform.startswith("linux") or platform.machine().lower() not in {"x86_64", "amd64"}:
        return
    if os.environ.get("GUITARBENCH_USE_SYSTEM_TK") == "1":
        return

    bundle = getattr(sys, "_MEIPASS", None)
    base = Path(bundle) if bundle else Path(__file__).resolve().parent.parent
    runtime = base / "assets" / "tk-linux-x86_64"
    tcl_library = runtime / "lib" / "libtcl8.6.so"
    tk_library = runtime / "lib" / "libtk8.6.so"
    if not tcl_library.is_file() or not tk_library.is_file():
        return

    try:
        ctypes.CDLL(str(tcl_library), mode=ctypes.RTLD_GLOBAL)
        ctypes.CDLL(str(tk_library), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        # A minimal Linux installation may not have Xft/fontconfig. The normal
        # Tk runtime remains a safe fallback and all application features work.
        return

    os.environ["TCL_LIBRARY"] = str(runtime / "tcl8.6")
    os.environ["TK_LIBRARY"] = str(runtime / "tk8.6")
