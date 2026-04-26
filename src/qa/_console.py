from __future__ import annotations

import io
import sys


def enable_utf8_stdout() -> None:
    stdout_encoding = (sys.stdout.encoding or "").lower() if hasattr(sys.stdout, "encoding") else ""
    if stdout_encoding and stdout_encoding != "utf-8" and hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    stderr_encoding = (sys.stderr.encoding or "").lower() if hasattr(sys.stderr, "encoding") else ""
    if stderr_encoding and stderr_encoding != "utf-8" and hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
