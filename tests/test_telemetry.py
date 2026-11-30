"""Telemetry helpers: protobuf decoding of the OSV metadata and the COLMAP-telemetry alignment."""
import struct

import numpy as np

from drone360 import telemetry as T


def varint(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def test_varint():
    for n in (0, 1, 127, 128, 300, 2 ** 35 + 7):
        assert T._varint(varint(n), 0) == (n, len(varint(n)))


def test_walk_nested_message():
    inner = varint((1 << 3) | 0) + varint(42) + varint((2 << 3) | 5) + struct.pack("<f", 1.5)
    msg = varint((3 << 3) | 2) + varint(len(inner)) + inner + varint((4 << 3) | 1) + struct.pack("<d", -2.25)
    out = []
    assert T._walk(msg, 0, "", out)
    assert out == [(".3.1", 42), (".3.2", 1.5), (".4", -2.25)]


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    B = 7.27 * (R @ A.T).T + np.array([1.0, -2.0, 3.0])
    s, R2, t, res = T._umeyama(A, B)
    assert abs(s - 7.27) < 1e-9 and np.allclose(R2, R) and np.allclose(t, [1, -2, 3]) and res.max() < 1e-9
