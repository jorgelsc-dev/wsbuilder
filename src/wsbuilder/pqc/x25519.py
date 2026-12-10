"""X25519 Diffie-Hellman (RFC 7748) in pure Python.

The classical half of the hybrid key exchanges: pairing it with ML-KEM means
a break of either algorithm alone does not reveal the shared secret.
"""

import os

_P = 2**255 - 19
_A24 = 121665
_BASE = (9).to_bytes(32, "little")

KEY_SIZE = 32


def _clamp(scalar):
    k = bytearray(scalar)
    k[0] &= 248
    k[31] &= 127
    k[31] |= 64
    return int.from_bytes(k, "little")


def x25519(scalar, u_bytes):
    """The X25519 function: scalar multiplication on the Montgomery curve."""
    scalar = bytes(scalar)
    u_bytes = bytes(u_bytes)
    if len(scalar) != 32 or len(u_bytes) != 32:
        raise ValueError("X25519 scalars and points are 32 bytes")
    k = _clamp(scalar)
    x1 = int.from_bytes(u_bytes, "little") & ((1 << 255) - 1)
    x2, z2, x3, z3 = 1, 0, x1, 1
    swap = 0
    for t in range(254, -1, -1):
        bit = (k >> t) & 1
        swap ^= bit
        if swap:
            x2, x3 = x3, x2
            z2, z3 = z3, z2
        swap = bit
        a = (x2 + z2) % _P
        aa = a * a % _P
        b = (x2 - z2) % _P
        bb = b * b % _P
        e = (aa - bb) % _P
        c = (x3 + z3) % _P
        d = (x3 - z3) % _P
        da = d * a % _P
        cb = c * b % _P
        x3 = (da + cb) ** 2 % _P
        z3 = x1 * (da - cb) ** 2 % _P
        x2 = aa * bb % _P
        z2 = e * (aa + _A24 * e) % _P
    if swap:
        x2, x3 = x3, x2
        z2, z3 = z3, z2
    return (x2 * pow(z2, _P - 2, _P) % _P).to_bytes(32, "little")


def generate_keypair(private=None):
    """Return ``(public_key, private_key)``, 32 bytes each."""
    private = os.urandom(32) if private is None else bytes(private)
    return x25519(private, _BASE), private


def public_key(private):
    return x25519(private, _BASE)


def exchange(private, peer_public):
    """The shared secret; refuses the all-zero result of a low-order point."""
    shared = x25519(private, peer_public)
    if shared == bytes(32):
        raise ValueError("X25519 produced the all-zero secret (low-order peer point)")
    return shared


__all__ = ["KEY_SIZE", "exchange", "generate_keypair", "public_key", "x25519"]
