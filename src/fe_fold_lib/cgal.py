"""Persistent CGAL worker transport and exact result decoding."""

from fractions import Fraction
from math import lcm
import os
import select
import subprocess
import time

from .polynomial import equations


class CgalWorker:
    def __init__(self, executable, timeout, max_queries=2048):
        self.executable = executable
        self.timeout = timeout
        self.max_queries = max_queries
        self.queries = 0
        self.process = None
        self.buffer = bytearray()

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None
        self.queries = 0
        self.buffer.clear()

    def _line(self, deadline):
        while b"\n" not in self.buffer:
            if not select.select([self.process.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError("CGAL query timed out")
            data = os.read(self.process.stdout.fileno(), 8192)
            if not data:
                raise RuntimeError("CGAL worker terminated")
            self.buffer.extend(data)
        line, _, remaining = self.buffer.partition(b"\n")
        self.buffer = remaining
        return line.decode().split()

    def solve(self, packet):
        if self.process is not None and self.queries >= self.max_queries:
            self.close()
        if self.process is None:
            self.process = subprocess.Popen([self.executable], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.queries = 0
        self.queries += 1
        deadline = time.monotonic() + self.timeout
        try:
            self.process.stdin.write(packet)
            self.process.stdin.flush()
            status, count, kernel_ns, native_ns = self._line(deadline)
            roots = []
            for _ in range(int(count)):
                sign, *bounds = self._line(deadline)
                roots.append((int(sign), tuple(map(Fraction, bounds))))
            return status, roots, int(kernel_ns), int(native_ns)
        except (OSError, RuntimeError, ValueError) as error:
            self.close()
            return ("timeout" if isinstance(error, TimeoutError) else "error"), [], 0, 0


def packet(element, polynomials, qx, qy):
    f, g = equations(polynomials, qx, qy)
    depth = polynomials[2]
    denominator = lcm(*(coefficient.denominator for coefficient in depth))
    z = tuple(int(coefficient * denominator) for coefficient in depth)
    return (" ".join(map(str, (int(element.startswith("tri")), *f, *g, *z, denominator))) + "\n").encode()
