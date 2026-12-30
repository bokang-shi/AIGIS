"""Keep the original NumPy 1.26 partition and tie order in a small CPU helper."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import struct
import subprocess
import sys


def _read_exact(stream, count):
    result = stream.read(count)
    if result is None or len(result) != count:
        raise RuntimeError("The historical nomination helper stopped.")
    return result


class Partition:
    """Only a matrix of nomination masses and integer indices cross this pipe."""
    def __init__(self, python):
        self.python = str(Path(python).resolve(strict=True))

    def __enter__(self):
        self.process = subprocess.Popen(
            [self.python, "-I", "-B", str(Path(__file__).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def __call__(self, mass):
        import numpy as np
        packet = BytesIO()
        np.save(packet, mass, allow_pickle=False)
        size = packet.tell()
        if not 0 < size < 64 << 20 or mass.ndim != 2 or mass.shape[1] < 15:
            raise ValueError("Unexpected historical nomination input.")
        self.process.stdin.write(struct.pack("<I", size))
        self.process.stdin.write(packet.getbuffer())
        self.process.stdin.flush()
        result = _read_exact(self.process.stdout, len(mass) * 14 * 4)
        return np.frombuffer(result, "<i4").reshape(len(mass), 14).copy()


def _run():
    import numpy as np
    if np.__version__ != "1.26.4" or not sys.flags.isolated:
        raise RuntimeError("Use the isolated NumPy 1.26.4 interpreter for historical nominations.")
    while header := sys.stdin.buffer.read(4):
        size, = struct.unpack("<I", header)
        if not 0 < size < 64 << 20:
            raise ValueError("Invalid nomination payload.")
        mass = np.load(BytesIO(_read_exact(sys.stdin.buffer, size)), allow_pickle=False)
        # Keep the signed phase15.witness.features.top14 arithmetic, including
        # argpartition at 14 and the stable order inside the retained group.
        top = np.argpartition(-mass, 14, axis=1)[:, :14]
        order = np.argsort(-np.take_along_axis(mass, top, axis=1), axis=1, kind="stable")
        values = np.take_along_axis(top, order, axis=1).astype("<i4")
        sys.stdout.buffer.write(values.tobytes())
        sys.stdout.buffer.flush()
        del values, mass, order, top


if __name__ == "__main__":
    _run()
