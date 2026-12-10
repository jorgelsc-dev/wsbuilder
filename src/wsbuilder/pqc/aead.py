"""ChaCha20-Poly1305 (RFC 8439) and HKDF (RFC 5869) in pure Python.

The symmetric layer behind :mod:`wsbuilder.pqc.hybrid`. A 256-bit key keeps
its strength against Grover's algorithm (an effective 128 bits), so the
symmetric part needs no change for the post-quantum era: only how the key is
agreed does.

Throughput is that of Python (a few megabytes per second), which suits
tokens, messages, credentials and configuration secrets; bulk transport goes
through TLS/QUIC instead.
"""

import hashlib
import hmac
import struct

KEY_SIZE = 32
NONCE_SIZE = 12
TAG_SIZE = 16

_MASK = 0xFFFFFFFF
_CONSTANTS = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def _quarter(state, a, b, c, d):
    sa, sb, sc, sd = state[a], state[b], state[c], state[d]
    sa = (sa + sb) & _MASK
    sd ^= sa
    sd = ((sd << 16) | (sd >> 16)) & _MASK
    sc = (sc + sd) & _MASK
    sb ^= sc
    sb = ((sb << 12) | (sb >> 20)) & _MASK
    sa = (sa + sb) & _MASK
    sd ^= sa
    sd = ((sd << 8) | (sd >> 24)) & _MASK
    sc = (sc + sd) & _MASK
    sb ^= sc
    sb = ((sb << 7) | (sb >> 25)) & _MASK
    state[a], state[b], state[c], state[d] = sa, sb, sc, sd


def _block(key_words, counter, nonce_words):
    initial = list(_CONSTANTS) + list(key_words) + [counter & _MASK] + list(nonce_words)
    state = list(initial)
    for _ in range(10):
        _quarter(state, 0, 4, 8, 12)
        _quarter(state, 1, 5, 9, 13)
        _quarter(state, 2, 6, 10, 14)
        _quarter(state, 3, 7, 11, 15)
        _quarter(state, 0, 5, 10, 15)
        _quarter(state, 1, 6, 11, 12)
        _quarter(state, 2, 7, 8, 13)
        _quarter(state, 3, 4, 9, 14)
    return struct.pack("<16I", *((s + i) & _MASK for s, i in zip(state, initial)))


def chacha20(key, nonce, data, counter=0):
    """XOR ``data`` with the ChaCha20 key stream (encrypts and decrypts)."""
    key, nonce = bytes(key), bytes(nonce)
    if len(key) != KEY_SIZE or len(nonce) != NONCE_SIZE:
        raise ValueError("ChaCha20 takes a 32-byte key and a 12-byte nonce")
    key_words = struct.unpack("<8I", key)
    nonce_words = struct.unpack("<3I", nonce)
    data = bytes(data)
    blocks = (len(data) + 63) // 64
    if counter + blocks > 1 << 32:
        raise ValueError("ChaCha20 message too long for one nonce")
    stream = b"".join(_block(key_words, counter + i, nonce_words) for i in range(blocks))
    length = len(data)
    if not length:
        return b""
    out = int.from_bytes(data, "little") ^ int.from_bytes(stream[:length], "little")
    return out.to_bytes(length, "little")


def poly1305(key, message):
    """The Poly1305 one-time authenticator."""
    key = bytes(key)
    r = int.from_bytes(key[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:32], "little")
    p = (1 << 130) - 5
    acc = 0
    message = bytes(message)
    for offset in range(0, len(message), 16):
        chunk = message[offset : offset + 16] + b"\x01"
        acc = (acc + int.from_bytes(chunk, "little")) * r % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _pad16(data):
    return bytes(-len(data) % 16)


def _mac_data(aad, ciphertext):
    return (
        aad + _pad16(aad) + ciphertext + _pad16(ciphertext)
        + struct.pack("<QQ", len(aad), len(ciphertext))
    )


def seal(key, nonce, plaintext, aad=b""):
    """ChaCha20-Poly1305 encryption: ciphertext followed by the 16-byte tag."""
    aad = bytes(aad or b"")
    otk = chacha20(key, nonce, bytes(32), counter=0)
    ciphertext = chacha20(key, nonce, plaintext, counter=1)
    return ciphertext + poly1305(otk, _mac_data(aad, ciphertext))


def open_(key, nonce, sealed, aad=b""):
    """Decrypt and authenticate; raises ValueError when anything was altered."""
    sealed = bytes(sealed)
    aad = bytes(aad or b"")
    if len(sealed) < TAG_SIZE:
        raise ValueError("ciphertext shorter than its tag")
    ciphertext, tag = sealed[:-TAG_SIZE], sealed[-TAG_SIZE:]
    otk = chacha20(key, nonce, bytes(32), counter=0)
    if not hmac.compare_digest(poly1305(otk, _mac_data(aad, ciphertext)), tag):
        raise ValueError("authentication failed: wrong key or tampered data")
    return chacha20(key, nonce, ciphertext, counter=1)


def hkdf_extract(salt, ikm, hash_name="sha256"):
    size = hashlib.new(hash_name).digest_size
    return hmac.new(bytes(salt) or bytes(size), bytes(ikm), hash_name).digest()


def hkdf_expand(prk, info, length, hash_name="sha256"):
    size = hashlib.new(hash_name).digest_size
    if length > 255 * size:
        raise ValueError("HKDF output too long")
    out = b""
    block = b""
    counter = 1
    while len(out) < length:
        block = hmac.new(prk, block + bytes(info) + bytes([counter]), hash_name).digest()
        out += block
        counter += 1
    return out[:length]


def hkdf(ikm, *, salt=b"", info=b"", length=32, hash_name="sha256"):
    return hkdf_expand(hkdf_extract(salt, ikm, hash_name), info, length, hash_name)


__all__ = [
    "KEY_SIZE",
    "NONCE_SIZE",
    "TAG_SIZE",
    "chacha20",
    "hkdf",
    "hkdf_expand",
    "hkdf_extract",
    "open_",
    "poly1305",
    "seal",
]
