"""Post-quantum key exchange on TCP TLS (HTTP/1.1, HTTP/2, RPC over http1).

TCP TLS goes through CPython's ``ssl`` and so through the OpenSSL it was
built against. OpenSSL 3.5 and later offer the hybrid ``X25519MLKEM768``
group first by default, so the post-quantum protection there depends on the
OpenSSL in use, not on wsbuilder code. This module reports it and hardens a
context:

* ``"hybrid"`` (default): TLS 1.3 is preferred; the hybrid group is used
  whenever both ends support it.
* ``"pq"``: TLS 1.3 only, and where Python lets us choose groups
  (``SSLContext.set_groups``), only groups containing ML-KEM. On older
  Pythons the restriction cannot be applied and :func:`harden_ssl_context`
  raises unless OpenSSL already defaults to the hybrid group.
* ``"classical"``: leave the context alone.
"""

import ssl

KEY_EXCHANGE_HYBRID = "hybrid"
KEY_EXCHANGE_PQ = "pq"
KEY_EXCHANGE_CLASSICAL = "classical"
POLICIES = (KEY_EXCHANGE_HYBRID, KEY_EXCHANGE_PQ, KEY_EXCHANGE_CLASSICAL)

#: OpenSSL group names, best first.
PQ_GROUPS = ("X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024")
CLASSICAL_GROUPS = ("X25519", "secp256r1", "secp384r1")


def openssl_offers_hybrid_by_default():
    """OpenSSL 3.5+ puts X25519MLKEM768 first in its default groups."""
    return tuple(ssl.OPENSSL_VERSION_INFO[:2]) >= (3, 5)


def can_select_groups():
    return hasattr(ssl.SSLContext, "set_groups")


def tcp_tls_status():
    hybrid = openssl_offers_hybrid_by_default()
    status = {
        "openssl": ssl.OPENSSL_VERSION,
        "hybrid_by_default": hybrid,
        "can_select_groups": can_select_groups(),
        "tls13": bool(getattr(ssl, "HAS_TLSv1_3", False)),
    }
    if not hybrid:
        status["advice"] = (
            "This Python uses OpenSSL older than 3.5, so TCP TLS negotiates classical key "
            "exchange only. Use a Python built against OpenSSL 3.5+ or serve over HTTP/3, "
            "whose post-quantum key exchange is wsbuilder's own."
        )
    return status


def normalize_policy(policy):
    value = str(policy or KEY_EXCHANGE_HYBRID).lower()
    aliases = {"pq-only": KEY_EXCHANGE_PQ, "pq_only": KEY_EXCHANGE_PQ, "required": KEY_EXCHANGE_PQ,
               "default": KEY_EXCHANGE_HYBRID}
    value = aliases.get(value, value)
    if value not in POLICIES:
        raise ValueError(f"key_exchange must be one of {POLICIES}, got {policy!r}")
    return value


def harden_ssl_context(context, key_exchange=KEY_EXCHANGE_HYBRID):
    """Apply a post-quantum key exchange policy to an ``SSLContext``."""
    policy = normalize_policy(key_exchange)
    if policy == KEY_EXCHANGE_CLASSICAL:
        return context
    if policy == KEY_EXCHANGE_PQ:
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        if can_select_groups():
            context.set_groups(":".join(PQ_GROUPS))
        elif not openssl_offers_hybrid_by_default():
            raise RuntimeError(
                "key_exchange='pq' needs OpenSSL 3.5+ (this Python has "
                f"{ssl.OPENSSL_VERSION}); serve over HTTP/3 instead"
            )
        return context
    if can_select_groups():
        context.set_groups(":".join(PQ_GROUPS + CLASSICAL_GROUPS))
    return context


__all__ = [
    "CLASSICAL_GROUPS",
    "KEY_EXCHANGE_CLASSICAL",
    "KEY_EXCHANGE_HYBRID",
    "KEY_EXCHANGE_PQ",
    "PQ_GROUPS",
    "harden_ssl_context",
    "normalize_policy",
    "openssl_offers_hybrid_by_default",
    "tcp_tls_status",
]
