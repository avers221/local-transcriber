#!/usr/bin/env python3
"""Print the CUDA library directories CTranslate2 loads at runtime.

CTranslate2 opens ``libcublas.so.12`` by soname and, on a CUDA install, those
libraries come from the ``nvidia-*`` pip packages rather than from the system.
The loader ignores ``LD_LIBRARY_PATH`` once Python has started, so the run and
install scripts print this file's output onto the loader path *before*
starting Python: ``LD_LIBRARY_PATH`` on Linux, ``PATH`` on Windows.

A CPU install has no ``nvidia-*`` packages, prints an empty line, and the
scripts leave the environment untouched.

Usage:  nvidia_path.py [site-packages]
The optional argument is a site-packages directory to inspect instead of the
one belonging to the running interpreter.
"""

import os
import sys
import sysconfig
from pathlib import Path


def site_packages(root=None) -> Path:
    """The site-packages directory to inspect."""
    if root is not None:
        return Path(root)
    return Path(sysconfig.get_paths()["purelib"])


def library_dirs(root=None) -> list:
    """Every ``nvidia/<package>/lib`` directory that actually exists."""
    base = site_packages(root)
    if not base.is_dir():
        return []
    return sorted(path for path in base.glob("nvidia/*/lib") if path.is_dir())


def loader_value(root=None, separator=None) -> str:
    """The directories joined for the platform's loader path, or ''."""
    sep = os.pathsep if separator is None else separator
    return sep.join(str(path) for path in library_dirs(root))


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) > 1:
        raise SystemExit("Usage: nvidia_path.py [site-packages]")
    print(loader_value(argv[0] if argv else None))


if __name__ == "__main__":
    main()
