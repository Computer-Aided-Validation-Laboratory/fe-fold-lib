"""Bound memory for a long, resumable CGAL solve on Linux."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def resident_mib(group):
    resident_kib = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if (entry / "comm").read_text().strip() != "fe-fold-cgal":
                continue
            if os.getpgid(int(entry.name)) != group:
                continue
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    resident_kib += int(line.split()[1])
                    break
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return resident_kib / 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-mib", type=int, default=7168)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command or args.budget_mib <= 0 or not Path("/proc/self/status").is_file():
        parser.error("Supply a command, positive memory budget and a Linux /proc filesystem")
    while True:
        process = subprocess.Popen(command, start_new_session=True)
        recycle = False
        try:
            while process.poll() is None:
                time.sleep(15)
                if process.poll() is None and resident_mib(process.pid) > args.budget_mib:
                    print("Recycling solver processes after queued cases finish", flush=True)
                    process.send_signal(signal.SIGINT)
                    recycle = True
                    break
            code = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait()
            return 130
        if not recycle or code == 0:
            return code


if __name__ == "__main__":
    sys.exit(main())
