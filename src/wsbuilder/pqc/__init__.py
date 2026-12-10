"""Post-quantum cryptography for wsbuilder, implemented in-house.

Everything here is wsbuilder's own pure Python code on top of the standard
library (``hashlib`` for SHA-3/SHAKE, ``hmac``, ``os``); there is no
third-party dependency.

Primitives (NIST standards):

* :mod:`~wsbuilder.pqc.mlkem` -- ML-KEM-512/768/1024 (FIPS 203)
* :mod:`~wsbuilder.pqc.mldsa` -- ML-DSA-44/65/87 (FIPS 204)
* :mod:`~wsbuilder.pqc.x25519` -- X25519 (RFC 7748), the classical half of
  the hybrids
* :mod:`~wsbuilder.pqc.aead` -- ChaCha20-Poly1305 (RFC 8439) and HKDF

Application helpers:

* :func:`seal` / :func:`open_sealed` -- hybrid X25519 + ML-KEM encryption
* :func:`generate_signing_key`, :meth:`PrivateKey.sign`,
  :meth:`PublicKey.verify` -- ML-DSA signatures
* :class:`TokenAuthority` -- ML-DSA signed bearer tokens, with a decorator
  to protect routes (``app.enable_pq_tokens()``)

Transport: wsbuilder's HTTP/3 and RPC negotiate the hybrid
``X25519MLKEM768`` TLS group by default (see :mod:`wsbuilder.quic.tls`), and
:func:`status` reports what the TCP TLS stack (OpenSSL) offers.
"""

from . import aead, mldsa, mlkem, x25519
from .hybrid import decapsulate, encapsulate, generate_kem_key, open_sealed, seal
from .keys import (
    KEM_ALGORITHMS,
    SIGNATURE_ALGORITHMS,
    PrivateKey,
    PublicKey,
    load_key,
    load_private_key,
    load_public_key,
)
from .tokens import TokenAuthority, TokenError, install_pq_tokens, sign_token, verify_token


def generate_signing_key(algorithm="ML-DSA-65"):
    """A new ML-DSA private key (``"ML-DSA-44"``, ``"ML-DSA-65"``, ``"ML-DSA-87"``)."""
    key = PrivateKey.generate(algorithm)
    if not key.is_signature:
        raise ValueError(f"{algorithm} is not a signature algorithm")
    return key


def sign(private_key, message, context=b""):
    """ML-DSA signature of ``message`` (bytes or str)."""
    if isinstance(message, str):
        message = message.encode("utf-8")
    return load_private_key(private_key).sign(message, context)


def verify(public_key, message, signature, context=b""):
    """True when ``signature`` is a valid ML-DSA signature of ``message``."""
    if isinstance(message, str):
        message = message.encode("utf-8")
    return load_public_key(public_key).verify(message, signature, context)


def status():
    """What post-quantum protection this installation provides, per layer."""
    from .tls_status import tcp_tls_status

    report = {
        "implementation": "wsbuilder (pure Python, standard library only)",
        "kem": sorted(mlkem.PARAMETER_SETS),
        "signatures": sorted(mldsa.PARAMETER_SETS),
        "application": ["seal/open_sealed (X25519 + ML-KEM)", "ML-DSA signatures",
                        "ML-DSA tokens", "ML-DSA X.509 certificates"],
        "tcp_tls": tcp_tls_status(),
    }
    try:
        from ..quic import tls as quic_tls
    except ImportError:
        report["http3_quic"] = {"available": False,
                                "advice": "HTTP/3 needs the tls extra: pip install wsbuilder[tls]"}
        return report
    report["http3_quic"] = {
        "available": True,
        "groups": [quic_tls.group_name(group) for group in quic_tls.DEFAULT_GROUPS],
        "default_policy": quic_tls.DEFAULT_KEY_EXCHANGE,
        "signature_schemes": [
            f"0x{scheme:04x}" for scheme in quic_tls.VERIFIABLE_SIGNATURE_SCHEMES
        ],
    }
    return report


__all__ = [
    "KEM_ALGORITHMS",
    "SIGNATURE_ALGORITHMS",
    "PrivateKey",
    "PublicKey",
    "TokenAuthority",
    "TokenError",
    "aead",
    "decapsulate",
    "encapsulate",
    "generate_kem_key",
    "generate_signing_key",
    "install_pq_tokens",
    "load_key",
    "load_private_key",
    "load_public_key",
    "mldsa",
    "mlkem",
    "open_sealed",
    "seal",
    "sign",
    "sign_token",
    "status",
    "verify",
    "verify_token",
    "x25519",
]
