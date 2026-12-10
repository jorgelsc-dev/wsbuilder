"""Post-quantum signed tokens (ML-DSA) for authenticating API calls.

A token works like a signed JWT, but its signature is ML-DSA, so it cannot
be forged by someone with a quantum computer::

    from wsbuilder import App, Response, pqc

    app = App()
    tokens = app.enable_pq_tokens(issuer="auth.internal")

    @app.api("/login", methods=("POST",))
    def login(request):
        return Response.json({"token": tokens.issue({"sub": "ada"}, ttl=3600)})

    @app.api("/me")
    @tokens.protect()
    def me(request):
        return Response.json(request.token_claims)

Format: ``wspq1.<base64url claims JSON>.<base64url signature>``. The
signature covers ``wspq1.<claims>`` under the ML-DSA context string
``wsbuilder-token-v1``, so a signature made for anything else never
verifies as a token. Standard claims ``exp``, ``nbf``, ``iat``, ``iss``,
``aud`` and ``kid`` are checked when present.

The verifying side only needs the public key: services that accept tokens
never hold anything that could mint them.
"""

import base64
import functools
import json
import time

from .keys import PrivateKey, load_private_key, load_public_key

PREFIX = "wspq1"
CONTEXT = b"wsbuilder-token-v1"
DEFAULT_LEEWAY = 30


class TokenError(ValueError):
    """A token that is malformed, forged, expired or not meant for us."""


def _b64e(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64d(text):
    text = str(text)
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (ValueError, TypeError):
        raise TokenError("token is not valid base64url") from None


def sign_token(private_key, claims, *, ttl=None, issuer=None, audience=None, now=None):
    """Return a signed token string carrying ``claims`` (a JSON object)."""
    private_key = load_private_key(private_key)
    if not private_key.is_signature:
        raise TypeError("tokens are signed with an ML-DSA key")
    body = dict(claims or {})
    moment = int(time.time() if now is None else now)
    body.setdefault("iat", moment)
    if ttl is not None:
        body["exp"] = moment + int(ttl)
    if issuer is not None:
        body.setdefault("iss", issuer)
    if audience is not None:
        body.setdefault("aud", audience)
    body.setdefault("kid", private_key.public_key().fingerprint()[:16])
    payload = _b64e(json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signed = f"{PREFIX}.{payload}".encode("ascii")
    return f"{PREFIX}.{payload}.{_b64e(private_key.sign(signed, CONTEXT))}"


def verify_token(public_keys, token, *, issuer=None, audience=None, leeway=DEFAULT_LEEWAY,
                 now=None):
    """Check ``token`` and return its claims; raise TokenError otherwise.

    ``public_keys`` is one key or several (key rotation): a token verifies
    when any of them accepts it, preferring the one its ``kid`` names.
    """
    if isinstance(public_keys, (list, tuple, set, frozenset)):
        keys = [load_public_key(key) for key in public_keys]
    else:
        keys = [load_public_key(public_keys)]
    if isinstance(token, bytes):
        token = token.decode("ascii", "replace")
    parts = str(token or "").strip().split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        raise TokenError("not a wsbuilder post-quantum token")
    signed = f"{parts[0]}.{parts[1]}".encode("ascii", "replace")
    signature = _b64d(parts[2])
    try:
        claims = json.loads(_b64d(parts[1]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise TokenError("token claims are not JSON") from None
    if not isinstance(claims, dict):
        raise TokenError("token claims must be a JSON object")
    kid = claims.get("kid")
    keys.sort(key=lambda key: 0 if kid and key.fingerprint().startswith(str(kid)) else 1)
    if not any(key.is_signature and key.verify(signed, signature, CONTEXT) for key in keys):
        raise TokenError("token signature does not verify")
    moment = time.time() if now is None else float(now)
    if "exp" in claims and moment > float(claims["exp"]) + leeway:
        raise TokenError("token has expired")
    if "nbf" in claims and moment + leeway < float(claims["nbf"]):
        raise TokenError("token is not valid yet")
    if issuer is not None and claims.get("iss") != issuer:
        raise TokenError("token issuer does not match")
    if audience is not None:
        aud = claims.get("aud")
        accepted = aud if isinstance(aud, list) else [aud]
        if audience not in accepted:
            raise TokenError("token audience does not match")
    return claims


class TokenAuthority:
    """Issues and checks tokens for an application.

    Pass ``private_key`` to issue tokens; a service that only verifies
    passes ``public_keys`` instead. Keys may be key objects, bytes or the
    armored text :meth:`PrivateKey.to_text` produces (for example read from
    an environment variable).
    """

    def __init__(self, private_key=None, *, public_keys=None, algorithm="ML-DSA-65",
                 issuer=None, audience=None, default_ttl=3600, leeway=DEFAULT_LEEWAY):
        if private_key is None and not public_keys:
            private_key = PrivateKey.generate(algorithm)
        self.private_key = load_private_key(private_key) if private_key is not None else None
        keys = [load_public_key(key) for key in (public_keys or ())]
        if self.private_key is not None:
            own = self.private_key.public_key()
            if own not in keys:
                keys.insert(0, own)
        self.public_keys = keys
        self.issuer = issuer
        self.audience = audience
        self.default_ttl = default_ttl
        self.leeway = leeway

    @property
    def public_key(self):
        return self.public_keys[0]

    def issue(self, claims=None, *, ttl=None, audience=None):
        if self.private_key is None:
            raise TokenError("this authority only verifies tokens (no private key)")
        return sign_token(
            self.private_key,
            claims,
            ttl=self.default_ttl if ttl is None else ttl,
            issuer=self.issuer,
            audience=audience if audience is not None else self.audience,
        )

    def verify(self, token, *, audience=None):
        return verify_token(
            self.public_keys,
            token,
            issuer=self.issuer,
            audience=audience if audience is not None else self.audience,
            leeway=self.leeway,
        )

    def token_from_request(self, request):
        from ..headers import get_header

        value = str(get_header(getattr(request, "headers", {}), "Authorization", "") or "")
        scheme, _, credential = value.partition(" ")
        if scheme.lower() == "bearer" and credential.strip():
            return credential.strip()
        return None

    def authenticate(self, request):
        """Claims of the request's bearer token, or raise TokenError."""
        token = self.token_from_request(request)
        if token is None:
            raise TokenError("missing bearer token")
        claims = self.verify(token)
        request.token_claims = claims
        return claims

    def protect(self, *, require=None):
        """Decorator: answer 401 unless the request carries a valid token.

        ``require`` is an optional ``callable(claims) -> bool`` for extra
        checks (roles, scopes); a False answer gives 403.
        """

        def decorator(handler):
            @functools.wraps(handler)
            def wrapper(request, *args, **kwargs):
                from ..http import Response

                try:
                    claims = self.authenticate(request)
                except TokenError as exc:
                    return Response.json(
                        {"error": "unauthorized", "detail": str(exc)},
                        status=401,
                        headers={"WWW-Authenticate": 'Bearer realm="wsbuilder", alg="ML-DSA"'},
                    )
                if require is not None and not require(claims):
                    return Response.json({"error": "forbidden"}, status=403)
                return handler(request, *args, **kwargs)

            return wrapper

        return decorator

    def describe(self):
        return {
            "algorithm": self.public_key.algorithm_name,
            "issuer": self.issuer,
            "audience": self.audience,
            "can_issue": self.private_key is not None,
            "keys": [key.fingerprint()[:16] for key in self.public_keys],
        }


def install_pq_tokens(app, authority=None, attr_name="pq_tokens", **options):
    """Attach a :class:`TokenAuthority` to ``app`` as ``app.pq_tokens``."""
    authority = authority or TokenAuthority(**options)
    setattr(app, attr_name, authority)
    return authority


__all__ = [
    "TokenAuthority",
    "TokenError",
    "install_pq_tokens",
    "sign_token",
    "verify_token",
]
