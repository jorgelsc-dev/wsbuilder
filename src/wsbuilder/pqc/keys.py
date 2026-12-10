"""Key objects and their text form for wsbuilder's post-quantum primitives.

Every key is stored as a small, self-describing byte string::

    b"WSPQ" | version (1) | kind (1) | algorithm id (1) | key material

and as text, for environment variables and configuration files, in a
PEM-like armor::

    -----BEGIN WSBUILDER PQ PRIVATE KEY-----
    ...base64...
    -----END WSBUILDER PQ PRIVATE KEY-----

Private keys hold only the seed (32 or 64 bytes) and are expanded on load,
which keeps secrets short and makes a stored key independent of encoding
details of the expanded form.
"""

import base64
import binascii

from . import mldsa, mlkem
from . import x25519 as _x25519

MAGIC = b"WSPQ"
VERSION = 1

KIND_PUBLIC = 1
KIND_PRIVATE = 2

#: Algorithm ids used inside the key encoding.
ALG_HYBRID_X25519_MLKEM768 = 1
ALG_HYBRID_X25519_MLKEM1024 = 2
ALG_MLKEM768 = 3
ALG_MLKEM1024 = 4
ALG_MLDSA44 = 16
ALG_MLDSA65 = 17
ALG_MLDSA87 = 18

KEM_ALGORITHMS = {
    "X25519-ML-KEM-768": ALG_HYBRID_X25519_MLKEM768,
    "X25519-ML-KEM-1024": ALG_HYBRID_X25519_MLKEM1024,
    "ML-KEM-768": ALG_MLKEM768,
    "ML-KEM-1024": ALG_MLKEM1024,
}
SIGNATURE_ALGORITHMS = {
    "ML-DSA-44": ALG_MLDSA44,
    "ML-DSA-65": ALG_MLDSA65,
    "ML-DSA-87": ALG_MLDSA87,
}
_NAMES = {value: name for name, value in {**KEM_ALGORITHMS, **SIGNATURE_ALGORITHMS}.items()}

_KEMS = {
    ALG_HYBRID_X25519_MLKEM768: mlkem.ML_KEM_768,
    ALG_HYBRID_X25519_MLKEM1024: mlkem.ML_KEM_1024,
    ALG_MLKEM768: mlkem.ML_KEM_768,
    ALG_MLKEM1024: mlkem.ML_KEM_1024,
}
_HYBRID = frozenset({ALG_HYBRID_X25519_MLKEM768, ALG_HYBRID_X25519_MLKEM1024})
_SIGNERS = {
    ALG_MLDSA44: mldsa.ML_DSA_44,
    ALG_MLDSA65: mldsa.ML_DSA_65,
    ALG_MLDSA87: mldsa.ML_DSA_87,
}

_ARMOR = {
    KIND_PUBLIC: "WSBUILDER PQ PUBLIC KEY",
    KIND_PRIVATE: "WSBUILDER PQ PRIVATE KEY",
}


def algorithm_id(name):
    key = str(name).upper().replace("_", "-")
    for table in (KEM_ALGORITHMS, SIGNATURE_ALGORITHMS):
        if key in table:
            return table[key]
    raise ValueError(f"unknown post-quantum algorithm: {name!r}")


def _armor(kind, data):
    label = _ARMOR[kind]
    body = base64.b64encode(data).decode("ascii")
    lines = [body[i : i + 64] for i in range(0, len(body), 64)]
    return f"-----BEGIN {label}-----\n" + "\n".join(lines) + f"\n-----END {label}-----\n"


def _dearmor(text):
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("ascii", "strict")
    text = str(text).strip()
    if text.startswith("-----BEGIN "):
        lines = [line.strip() for line in text.splitlines()]
        lines = [line for line in lines if line and not line.startswith("-----")]
        text = "".join(lines)
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("not a wsbuilder post-quantum key") from None


class _Key:
    kind = None

    def __init__(self, algorithm, material):
        self.algorithm = int(algorithm)
        if self.algorithm not in _NAMES:
            raise ValueError(f"unknown post-quantum algorithm id {self.algorithm}")
        self.material = bytes(material)

    @property
    def algorithm_name(self):
        return _NAMES[self.algorithm]

    @property
    def is_kem(self):
        return self.algorithm in _KEMS

    @property
    def is_signature(self):
        return self.algorithm in _SIGNERS

    def to_bytes(self):
        return MAGIC + bytes([VERSION, self.kind, self.algorithm]) + self.material

    def to_text(self):
        return _armor(self.kind, self.to_bytes())

    def __eq__(self, other):
        return type(self) is type(other) and self.to_bytes() == other.to_bytes()

    def __hash__(self):
        return hash(self.to_bytes())


class PublicKey(_Key):
    """A KEM encapsulation key or a signature verification key."""

    kind = KIND_PUBLIC

    def __repr__(self):
        return f"<PublicKey {self.algorithm_name} {self.fingerprint()[:16]}>"

    def fingerprint(self):
        """SHA3-256 of the encoded key, hex: stable identifier for logs and pinning."""
        import hashlib

        return hashlib.sha3_256(self.to_bytes()).hexdigest()

    # -- parts ---------------------------------------------------------

    def kem_parts(self):
        """``(mlkem_public, x25519_public_or_None)``."""
        kem = _KEMS[self.algorithm]
        mlkem_public = self.material[: kem.public_key_size]
        x_public = self.material[kem.public_key_size :] if self.algorithm in _HYBRID else None
        return mlkem_public, x_public

    def verify(self, message, signature, context=b""):
        """True when ``signature`` is valid (signature keys only)."""
        if not self.is_signature:
            raise TypeError(f"{self.algorithm_name} keys do not verify signatures")
        return _SIGNERS[self.algorithm].verify(self.material, message, signature, context)


class PrivateKey(_Key):
    """A seed from which the whole key pair is rebuilt."""

    kind = KIND_PRIVATE

    def __init__(self, algorithm, material):
        super().__init__(algorithm, material)
        self._cache = None

    def __repr__(self):
        return f"<PrivateKey {self.algorithm_name}>"

    @classmethod
    def generate(cls, algorithm="X25519-ML-KEM-768"):
        import os

        alg = algorithm_id(algorithm)
        if alg in _SIGNERS:
            return cls(alg, os.urandom(32))
        size = 64 + (32 if alg in _HYBRID else 0)
        return cls(alg, os.urandom(size))

    def _expanded(self):
        if self._cache is None:
            if self.is_signature:
                pk, sk = _SIGNERS[self.algorithm].keygen(self.material)
                self._cache = (pk, sk, None, None)
            else:
                kem = _KEMS[self.algorithm]
                ek, dk = kem.keygen(self.material[:64])
                x_private = self.material[64:96] if self.algorithm in _HYBRID else None
                x_public = _x25519.public_key(x_private) if x_private else None
                self._cache = (ek, dk, x_public, x_private)
        return self._cache

    def public_key(self):
        ek, _dk, x_public, _x_private = self._expanded()
        return PublicKey(self.algorithm, ek + (x_public or b""))

    def kem_private_parts(self):
        """``(mlkem_decapsulation_key, x25519_private_or_None, x25519_public_or_None)``."""
        if not self.is_kem:
            raise TypeError(f"{self.algorithm_name} is not a KEM key")
        _ek, dk, x_public, x_private = self._expanded()
        return dk, x_private, x_public

    def sign(self, message, context=b"", *, deterministic=False):
        if not self.is_signature:
            raise TypeError(f"{self.algorithm_name} keys do not sign")
        _pk, sk, _x, _y = self._expanded()
        return _SIGNERS[self.algorithm].sign(sk, message, context, deterministic=deterministic)


def load_key(data):
    """Load a public or private key from bytes, base64 or armored text."""
    if isinstance(data, _Key):
        return data
    raw = bytes(data) if isinstance(data, (bytes, bytearray, memoryview)) else None
    if raw is None or not raw.startswith(MAGIC):
        raw = _dearmor(data)
    if len(raw) < 7 or not raw.startswith(MAGIC):
        raise ValueError("not a wsbuilder post-quantum key")
    version, kind, alg = raw[4], raw[5], raw[6]
    if version != VERSION:
        raise ValueError(f"unsupported key version {version}")
    material = raw[7:]
    if kind == KIND_PUBLIC:
        key = PublicKey(alg, material)
        expected = _expected_public_size(alg)
    elif kind == KIND_PRIVATE:
        key = PrivateKey(alg, material)
        expected = 32 if alg in _SIGNERS else 64 + (32 if alg in _HYBRID else 0)
    else:
        raise ValueError("unknown key kind")
    if len(material) != expected:
        raise ValueError(f"{key.algorithm_name} key has the wrong length")
    return key


def _expected_public_size(alg):
    if alg in _SIGNERS:
        return _SIGNERS[alg].public_key_size
    return _KEMS[alg].public_key_size + (32 if alg in _HYBRID else 0)


def load_public_key(data):
    key = load_key(data)
    if isinstance(key, PrivateKey):
        return key.public_key()
    return key


def load_private_key(data):
    key = load_key(data)
    if not isinstance(key, PrivateKey):
        raise ValueError("expected a private key, got a public key")
    return key


__all__ = [
    "KEM_ALGORITHMS",
    "SIGNATURE_ALGORITHMS",
    "PrivateKey",
    "PublicKey",
    "load_key",
    "load_private_key",
    "load_public_key",
]
