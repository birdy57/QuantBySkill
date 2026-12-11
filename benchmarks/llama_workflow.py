"""Record llama.cpp commands and read the measured quality of GGUF candidates."""

from contextlib import nullcontext
import json
import math
import re
import subprocess
import time


def run(argv, log, timeout, *, stdout=None, cwd=None):
    argv = [str(arg) for arg in argv]
    log.with_suffix(".command.json").write_text(json.dumps(argv) + "\n")
    if cwd is not None:
        log.with_suffix(".cwd.txt").write_text(str(cwd) + "\n")
    started = time.monotonic()
    with log.open("w") as stream:
        with stdout.open("w") if stdout else nullcontext(stream) as output:
            errors = stream if stdout else subprocess.STDOUT
            completed = subprocess.run(argv, stdout=output, stderr=errors, timeout=timeout, cwd=cwd)
    if completed.returncode:
        raise RuntimeError(f"exit {completed.returncode}: {log}")
    return time.monotonic() - started


def read_metrics(log):
    text = log.read_text()
    found = {}
    for key, pattern in {
        "kl": r"^Mean\s+KLD:\s+(\S+)",
        "ppl": r"^Mean PPL\(Q\)\s*:\s+(\S+)",
        "top1_percent": r"^Same top p:\s+(\S+)",
    }.items():
        match = re.search(pattern, text, re.MULTILINE)
        if not match or not math.isfinite(value := float(match[1])):
            raise ValueError(f"{log}: missing or invalid {key}")
        found[key] = value
    return found
