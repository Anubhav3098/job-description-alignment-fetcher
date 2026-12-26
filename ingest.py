"""Job description ingestion helpers.

Supports three input modes for flexibility:
- --jd-file <path> : read JD from a text file
- --stdin          : read JD from piped stdin
- --clipboard      : read JD from macOS clipboard via `pbpaste`
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def read_jd_from_file(path: str) -> str:
    """Read a job description from a UTF-8 text file."""
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"JD file not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"JD file is empty: {p}")
    return text


def read_jd_from_stdin() -> str:
    """Read a job description from stdin (piped input)."""
    if sys.stdin.isatty():
        raise ValueError(
            "No piped stdin detected. Use --jd-file, pipe text into --stdin, or use --clipboard."
        )
    text = sys.stdin.read().strip()
    if not text:
        raise ValueError("stdin was provided but empty.")
    return text


def read_jd_from_clipboard() -> str:
    """Read a job description from the macOS clipboard using pbpaste."""
    try:
        result = subprocess.run(
            ["pbpaste"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Clipboard mode requires macOS `pbpaste`, which was not found. "
            "Use --jd-file or --stdin instead."
        ) from exc
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or "").strip() or "unknown error"
        raise RuntimeError(f"Failed to read clipboard via pbpaste: {err}") from exc

    text = (result.stdout or "").strip()
    if not text:
        raise ValueError("Clipboard is empty. Copy a JD first or use --jd-file/--stdin.")
    return text


def load_jd(args: argparse.Namespace) -> str:
    """Load JD text based on parsed CLI args."""
    selected = [bool(args.jd_file), bool(args.stdin), bool(args.clipboard)]
    if sum(selected) != 1:
        raise ValueError("Choose exactly one JD source: --jd-file, --stdin, or --clipboard.")

    if args.jd_file:
        return read_jd_from_file(args.jd_file)
    if args.stdin:
        return read_jd_from_stdin()
    return read_jd_from_clipboard()


def add_jd_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add mutually-exclusive-ish JD source args to a parser (validated in load_jd)."""
    group = parser.add_argument_group("JD input (choose exactly one)")
    group.add_argument("--jd-file", help="Path to a job description text file.")
    group.add_argument("--stdin", action="store_true", help="Read job description from stdin.")
    group.add_argument(
        "--clipboard",
        action="store_true",
        help="Read job description from macOS clipboard (pbpaste).",
    )
    return parser
