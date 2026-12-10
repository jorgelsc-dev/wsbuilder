"""Hybrid post-quantum encryption for applications: ML-KEM + X25519.

Use it to encrypt something for whoever holds a private key -- a secret in
a configuration file, a message for another service, a field stored in the
database -- in a way that stays confidential even if the ciphertext is kept
until a quantum computer exists::

    from wsbuilder import pqc

    private = pqc.generate_kem_key()            # X25519 + ML-KEM-768
    public = private.public_key()
    blob = pqc.seal(public, b"secret", aad=b"user:42")
    assert pqc.open_sealed(private, blob, aad=b"user:42") == b"secret"

The shared secret combines both algorithms, so an attacker needs to break
ML-KEM *and* X25519. It is derived with SHA3-256 over both secrets plus the
X25519 ciphertext and public key (the construction of the X-Wing KEM), then
HKDF-SHA256 expands it into a ChaCha20-Poly1305 key and nonce. Every
:func:`seal` draws a fresh encapsulation, so nonces never repeat.

Wire format of a sealed message::

    b"WSPE" | version (1) | algorithm id (1) | KEM ciphertext | AEAD output
"""

import hashlib

from . import aead
from . import x25519 as _x25519
from .keys import (
    _HYBRID,
    _KEMS,
    ALG_HYBRID_X25519_MLKEM768,
    PrivateKey,
    PublicKey,
    load_private_key,
    load_public_key,
)

SEALED_MAGIC = b"WSPE"
SEALED_VERSION = 1
#: Domain separation label of the combiner.
_LABEL = b"wsbuilder-pqc-hybrid-kem-v1"


def _combine(algorithm, mlkem_secret, x_secret, x_ciphertext, x_public):
    material = _LABEL + bytes([algorithm]) + mlkem_secret
    if x_secret is not None:
        material += x_secret + x_ciphertext + x_public
    return hashlib.sha3_256(material).digest()


def encapsulation_size(algorithm):
    kem = _KEMS[algorithm]
    return kem.ciphertext_size + (32 if algorithm in _HYBRID else 0)


def encapsulate(public_key):
    """Return ``(shared_secret, encapsulation)`` for a KEM public key."""
    public_key = load_public_key(public_key)
    if not public_key.is_kem:
        raise TypeError(f"{public_key.algorithm_name} is not a KEM key")
    kem = _KEMS[public_key.algorithm]
    mlkem_public, x_public = public_key.kem_parts()
    mlkem_secret, mlkem_ciphertext = kem.encapsulate(mlkem_public)
    x_secret = x_ciphertext = None
    if x_public is not None:
        x_ciphertext, ephemeral = _x25519.generate_keypair()
        x_secret = _x25519.exchange(ephemeral, x_public)
    shared = _combine(public_key.algorithm, mlkem_secret, x_secret, x_ciphertext, x_public)
    return shared, mlkem_ciphertext + (x_ciphertext or b"")


def decapsulate(private_key, encapsulation):
    """Recover the shared secret :func:`encapsulate` produced."""
    private_key = load_private_key(private_key)
    if not private_key.is_kem:
        raise TypeError(f"{private_key.algorithm_name} is not a KEM key")
    algorithm = private_key.algorithm
    encapsulation = bytes(encapsulation)
    if len(encapsulation) != encapsulation_size(algorithm):
        raise ValueError("encapsulation has the wrong length for this key")
    kem = _KEMS[algorithm]
    dk, x_private, x_public = private_key.kem_private_parts()
    mlkem_ciphertext = encapsulation[: kem.ciphertext_size]
    mlkem_secret = kem.decapsulate(dk, mlkem_ciphertext)
    x_secret = x_ciphertext = None
    if x_private is not None:
        x_ciphertext = encapsulation[kem.ciphertext_size :]
        x_secret = _x25519.exchange(x_private, x_ciphertext)
    return _combine(algorithm, mlkem_secret, x_secret, x_ciphertext, x_public)


def _keys_for(shared, header):
    material = aead.hkdf(shared, info=b"wsbuilder-pqc-seal-v1" + header, length=44)
    return material[:32], material[32:]


def seal(public_key, plaintext, aad=b""):
    """Encrypt ``plaintext`` so only the holder of the private key can read it.

    ``aad`` is authenticated but not encrypted: bind the ciphertext to its
    context (a user id, a record key) so it cannot be moved elsewhere.
    """
    public_key = load_public_key(public_key)
    if isinstance(plaintext, str):
        plaintext = plaintext.encode("utf-8")
    shared, encapsulation = encapsulate(public_key)
    header = SEALED_MAGIC + bytes([SEALED_VERSION, public_key.algorithm]) + encapsulation
    key, nonce = _keys_for(shared, header)
    return header + aead.seal(key, nonce, plaintext, header + bytes(aad or b""))


def open_sealed(private_key, sealed, aad=b""):
    """Decrypt what :func:`seal` produced; ValueError when it was altered."""
    private_key = load_private_key(private_key)
    sealed = bytes(sealed)
    if len(sealed) < 6 or not sealed.startswith(SEALED_MAGIC):
        raise ValueError("not a wsbuilder sealed message")
    if sealed[4] != SEALED_VERSION:
        raise ValueError(f"unsupported sealed message version {sealed[4]}")
    algorithm = sealed[5]
    if algorithm != private_key.algorithm:
        raise ValueError("the message was sealed for a different kind of key")
    end = 6 + encapsulation_size(algorithm)
    if len(sealed) < end + aead.TAG_SIZE:
        raise ValueError("sealed message is truncated")
    header = sealed[:end]
    shared = decapsulate(private_key, sealed[6:end])
    key, nonce = _keys_for(shared, header)
    return aead.open_(key, nonce, sealed[end:], header + bytes(aad or b""))


def generate_kem_key(algorithm="X25519-ML-KEM-768"):
    """A new private key for :func:`seal` / :func:`open_sealed`.

    ``algorithm`` is ``"X25519-ML-KEM-768"`` (default, hybrid),
    ``"X25519-ML-KEM-1024"``, ``"ML-KEM-768"`` or ``"ML-KEM-1024"``.
    """
    key = PrivateKey.generate(algorithm)
    if not key.is_kem:
        raise ValueError(f"{algorithm} is not a KEM algorithm")
    return key


__all__ = [
    "ALG_HYBRID_X25519_MLKEM768",
    "PrivateKey",
    "PublicKey",
    "decapsulate",
    "encapsulate",
    "generate_kem_key",
    "open_sealed",
    "seal",
]
