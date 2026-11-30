"""Text files and command lines that come out the same on Windows, macOS and Linux.

Files airlab writes are read by Linux containers and by bash, so they are always UTF-8 with LF
line endings; Windows' defaults (the ANSI code page, CRLF) would break `airlab_entry.sh` and any
notebook with a non-ASCII character. Stdlib only, Python >= 3.8.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def append(path: Path, text: str) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(text)


def cmdline(argv: list[str]) -> str:
    """`argv` as one line the user's own shell accepts: cmd.exe quoting on Windows, POSIX elsewhere."""
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def cd_and(directory: Path, argv: list[str]) -> str:
    """A `cd <directory> && <command>` line for the user's shell (`cd /d` crosses drives on Windows)."""
    if os.name == "nt":
        return f"cd /d {subprocess.list2cmdline([str(directory)])} && {cmdline(argv)}"
    return f"cd {shlex.quote(str(directory))} && {cmdline(argv)}"


def tolerant_console() -> None:
    """Never fail on a character the console's code page lacks (cp437/cp1252 on Windows)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass
