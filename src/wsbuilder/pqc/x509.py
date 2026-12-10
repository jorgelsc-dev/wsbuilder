"""ML-DSA certificates (X.509 v3) and their verification, in-house.

Lets a deployment run a fully post-quantum PKI: a certificate authority with
an ML-DSA key issues ML-DSA certificates to services, and HTTP/3, RPC and
mutual TLS authenticate peers with them. DER encoding, parsing and chain
validation are wsbuilder's own code; signatures use
:mod:`wsbuilder.pqc.mldsa`.

Encodings follow the IETF profile for ML-DSA in X.509 (algorithm identifiers
``id-ml-dsa-44/65/87`` with absent parameters, the raw public key in the
``subjectPublicKeyInfo`` BIT STRING, private keys as PKCS#8 holding the
32-byte seed), so the files are readable by other tools that support ML-DSA
(OpenSSL 3.5+ among them).

::

    from wsbuilder.pqc.x509 import PQCertificateAuthority

    ca = PQCertificateAuthority.generate("Internal PQ CA")
    server = ca.issue_server("users.internal", dns_names=["users.internal"])
    client = ca.issue_client("billing")
    # server.certificate_pem / server.private_key_pem / ca.certificate_pem

Validation is deliberately narrow: the chain must lead to one of the given
roots through CA certificates, each signature must verify with ML-DSA, every
certificate must be within its validity period, and the leaf must name the
server (subjectAltName) and allow the purpose (extendedKeyUsage).
"""

import base64
import datetime
import hashlib
import ipaddress
import os

from . import mldsa
from .keys import (
    ALG_MLDSA44,
    ALG_MLDSA65,
    ALG_MLDSA87,
    PrivateKey,
    PublicKey,
    algorithm_id,
)

# -- object identifiers -------------------------------------------------------

OID_MLDSA44 = "2.16.840.1.101.3.4.3.17"
OID_MLDSA65 = "2.16.840.1.101.3.4.3.18"
OID_MLDSA87 = "2.16.840.1.101.3.4.3.19"
MLDSA_OIDS = {OID_MLDSA44: ALG_MLDSA44, OID_MLDSA65: ALG_MLDSA65, OID_MLDSA87: ALG_MLDSA87}
_OID_FOR_ALG = {value: key for key, value in MLDSA_OIDS.items()}
_SCHEMES = {ALG_MLDSA44: mldsa.ML_DSA_44, ALG_MLDSA65: mldsa.ML_DSA_65, ALG_MLDSA87: mldsa.ML_DSA_87}

OID_COMMON_NAME = "2.5.4.3"
OID_ORGANIZATION = "2.5.4.10"
OID_SUBJECT_KEY_ID = "2.5.29.14"
OID_KEY_USAGE = "2.5.29.15"
OID_SUBJECT_ALT_NAME = "2.5.29.17"
OID_BASIC_CONSTRAINTS = "2.5.29.19"
OID_AUTHORITY_KEY_ID = "2.5.29.35"
OID_EXT_KEY_USAGE = "2.5.29.37"
OID_SERVER_AUTH = "1.3.6.1.5.5.7.3.1"
OID_CLIENT_AUTH = "1.3.6.1.5.5.7.3.2"

PURPOSE_SERVER = "server"
PURPOSE_CLIENT = "client"
_PURPOSE_OIDS = {PURPOSE_SERVER: OID_SERVER_AUTH, PURPOSE_CLIENT: OID_CLIENT_AUTH}

# Key usage bits (RFC 5280 4.2.1.3).
KU_DIGITAL_SIGNATURE = 0
KU_KEY_CERT_SIGN = 5
KU_CRL_SIGN = 6

MAX_CHAIN_DEPTH = 8


class CertificateError(ValueError):
    """A certificate that cannot be parsed or does not validate."""


# -- DER ---------------------------------------------------------------------


def _length(n):
    if n < 0x80:
        return bytes([n])
    body = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(body)]) + body


def _tlv(tag, content):
    content = bytes(content)
    return bytes([tag]) + _length(len(content)) + content


def _seq(*items):
    return _tlv(0x30, b"".join(items))


def _set(*items):
    return _tlv(0x31, b"".join(items))


def _int(value):
    value = int(value)
    size = max(1, (value.bit_length() + 8) // 8)
    return _tlv(0x02, value.to_bytes(size, "big", signed=True))


def _oid(dotted):
    parts = [int(p) for p in dotted.split(".")]
    body = bytearray([40 * parts[0] + parts[1]])
    for part in parts[2:]:
        chunk = [part & 0x7F]
        part >>= 7
        while part:
            chunk.append(0x80 | (part & 0x7F))
            part >>= 7
        body.extend(reversed(chunk))
    return _tlv(0x06, body)


def _bitstring(data, unused=0):
    return _tlv(0x03, bytes([unused]) + bytes(data))


def _octets(data):
    return _tlv(0x04, data)


def _utf8(text):
    return _tlv(0x0C, str(text).encode("utf-8"))


def _bool(value):
    return _tlv(0x01, b"\xff" if value else b"\x00")


def _explicit(number, content):
    return _tlv(0xA0 | number, content)


def _time(moment):
    moment = moment.astimezone(datetime.UTC)
    if 1950 <= moment.year < 2050:
        return _tlv(0x17, moment.strftime("%y%m%d%H%M%SZ").encode("ascii"))
    return _tlv(0x18, moment.strftime("%Y%m%d%H%M%SZ").encode("ascii"))


def _read(data, offset=0):
    """One TLV: ``(tag, content, end_offset)``."""
    if offset + 2 > len(data):
        raise CertificateError("truncated DER")
    tag = data[offset]
    first = data[offset + 1]
    offset += 2
    if first < 0x80:
        length = first
    else:
        count = first & 0x7F
        if count == 0 or count > 4 or offset + count > len(data):
            raise CertificateError("unsupported DER length")
        length = int.from_bytes(data[offset : offset + count], "big")
        offset += count
    end = offset + length
    if end > len(data):
        raise CertificateError("DER value runs past its container")
    return tag, data[offset:end], end


def _children(content):
    items = []
    offset = 0
    while offset < len(content):
        tag, value, end = _read(content, offset)
        items.append((tag, value, content[offset:end]))
        offset = end
    return items


def _decode_oid(content):
    if not content:
        raise CertificateError("empty OID")
    parts = [content[0] // 40, content[0] % 40]
    value = 0
    for byte in content[1:]:
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            parts.append(value)
            value = 0
    return ".".join(str(p) for p in parts)


def _decode_time(tag, content):
    text = content.decode("ascii")
    if tag == 0x17:
        moment = datetime.datetime.strptime(text, "%y%m%d%H%M%SZ")
    elif tag == 0x18:
        moment = datetime.datetime.strptime(text, "%Y%m%d%H%M%SZ")
    else:
        raise CertificateError("bad time encoding")
    return moment.replace(tzinfo=datetime.UTC)


# -- PEM ---------------------------------------------------------------------


def pem_encode(label, der):
    body = base64.b64encode(bytes(der)).decode("ascii")
    lines = "\n".join(body[i : i + 64] for i in range(0, len(body), 64))
    return f"-----BEGIN {label}-----\n{lines}\n-----END {label}-----\n".encode("ascii")


def pem_blocks(data, label=None):
    """Every ``(label, der)`` block in a PEM bundle, optionally of one label."""
    if isinstance(data, str):
        data = data.encode("ascii")
    data = bytes(data or b"")
    blocks = []
    offset = 0
    while True:
        start = data.find(b"-----BEGIN ", offset)
        if start < 0:
            break
        label_end = data.find(b"-----", start + 11)
        if label_end < 0:
            break
        found = data[start + 11 : label_end].decode("ascii")
        footer = f"-----END {found}-----".encode("ascii")
        end = data.find(footer, label_end)
        if end < 0:
            break
        body = b"".join(data[label_end + 5 : end].split())
        offset = end + len(footer)
        if label is not None and found != label:
            continue
        try:
            blocks.append((found, base64.b64decode(body, validate=True)))
        except ValueError:
            raise CertificateError("PEM block is not valid base64") from None
    return blocks


def certificates_from_pem(data):
    """DER of every certificate in a PEM bundle."""
    return [der for _label, der in pem_blocks(data, "CERTIFICATE")]


# -- names -------------------------------------------------------------------


def _name(common_name=None, organization=None):
    rdns = []
    if organization:
        rdns.append(_set(_seq(_oid(OID_ORGANIZATION), _utf8(organization))))
    if common_name:
        rdns.append(_set(_seq(_oid(OID_COMMON_NAME), _utf8(common_name))))
    return _seq(*rdns)


def _parse_name(content):
    attributes = []
    for _tag, rdn, _raw in _children(content):
        for _t, pair, _r in _children(rdn):
            items = _children(pair)
            if len(items) != 2 or items[0][0] != 0x06:
                raise CertificateError("bad name attribute")
            value = items[1][1].decode("utf-8", "replace")
            attributes.append((_decode_oid(items[0][1]), value))
    return attributes


def _rfc4514(attributes):
    labels = {OID_COMMON_NAME: "CN", OID_ORGANIZATION: "O"}
    return ",".join(f"{labels.get(oid, oid)}={value}" for oid, value in reversed(attributes))


# -- private keys (PKCS#8) ---------------------------------------------------


def private_key_to_pkcs8(private_key):
    """PKCS#8 DER of an ML-DSA key, in the seed form."""
    if not private_key.is_signature:
        raise TypeError("only ML-DSA keys go in certificates")
    inner = _tlv(0x80, private_key.material)  # seed [0] IMPLICIT OCTET STRING
    return _seq(_int(0), _seq(_oid(_OID_FOR_ALG[private_key.algorithm])), _octets(inner))


def private_key_to_pem(private_key):
    return pem_encode("PRIVATE KEY", private_key_to_pkcs8(private_key))


def private_key_from_pkcs8(der):
    """Load an ML-DSA PKCS#8 key (seed or seed+expanded form)."""
    tag, content, _end = _read(bytes(der))
    if tag != 0x30:
        raise CertificateError("PKCS#8 is a SEQUENCE")
    items = _children(content)
    if len(items) < 3 or items[1][0] != 0x30:
        raise CertificateError("not a PKCS#8 private key")
    alg_items = _children(items[1][1])
    oid = _decode_oid(alg_items[0][1]) if alg_items and alg_items[0][0] == 0x06 else None
    if oid not in MLDSA_OIDS:
        raise CertificateError("not an ML-DSA private key")
    algorithm = MLDSA_OIDS[oid]
    if items[2][0] != 0x04:
        raise CertificateError("PKCS#8 privateKey must be an OCTET STRING")
    choice_tag, choice, _ = _read(items[2][1])
    if choice_tag == 0x80:
        seed = choice
    elif choice_tag == 0x30:  # both: SEQUENCE { seed OCTET STRING, expandedKey OCTET STRING }
        both = _children(choice)
        seed = both[0][1]
    else:
        raise CertificateError("only seed-form ML-DSA private keys are supported")
    if len(seed) != 32:
        raise CertificateError("an ML-DSA seed is 32 bytes")
    return PrivateKey(algorithm, seed)


def load_private_key_pem(data):
    """The ML-DSA private key in a PEM ``PRIVATE KEY`` block, or None."""
    for _label, der in pem_blocks(data, "PRIVATE KEY"):
        try:
            return private_key_from_pkcs8(der)
        except CertificateError:
            return None
    return None


# -- certificates ------------------------------------------------------------


def _spki(public_key):
    return _seq(_seq(_oid(_OID_FOR_ALG[public_key.algorithm])), _bitstring(public_key.material))


def _key_id(public_key):
    return hashlib.sha256(public_key.material).digest()[:20]


def _extension(oid, value, critical=False):
    parts = [_oid(oid)]
    if critical:
        parts.append(_bool(True))
    parts.append(_octets(value))
    return _seq(*parts)


def _key_usage(bits):
    value = 0
    for bit in bits:
        value |= 0x80 >> bit if bit < 8 else 0
    highest = max(bits)
    return _bitstring(bytes([value]), unused=7 - highest)


def _san(dns_names=(), ip_addresses=(), uris=()):
    names = [_tlv(0x82, str(name).encode("idna")) for name in dns_names]
    names += [_tlv(0x87, ipaddress.ip_address(str(ip)).packed) for ip in ip_addresses]
    names += [_tlv(0x86, str(uri).encode("ascii")) for uri in uris]
    return _seq(*names)


def build_certificate(*, subject_key, issuer_key, subject_name, issuer_name, serial=None,
                      not_before=None, not_after=None, is_ca=False, path_length=None,
                      dns_names=(), ip_addresses=(), uris=(), purposes=(),
                      issuer_public_key=None):
    """DER of a certificate for ``subject_key`` (public) signed by ``issuer_key``."""
    if not issuer_key.is_signature:
        raise TypeError("the issuer key must be an ML-DSA key")
    issuer_public_key = issuer_public_key or issuer_key.public_key()
    now = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    not_before = not_before or now - datetime.timedelta(minutes=5)
    not_after = not_after or now + datetime.timedelta(days=90)
    serial = serial if serial is not None else int.from_bytes(os.urandom(16), "big") >> 1
    signature_alg = _seq(_oid(_OID_FOR_ALG[issuer_key.algorithm]))
    extensions = []
    if is_ca:
        constraint = _bool(True) + (_int(path_length) if path_length is not None else b"")
        extensions.append(_extension(OID_BASIC_CONSTRAINTS, _seq(constraint), critical=True))
        extensions.append(_extension(
            OID_KEY_USAGE, _key_usage((KU_DIGITAL_SIGNATURE, KU_KEY_CERT_SIGN, KU_CRL_SIGN)), True))
    else:
        extensions.append(_extension(OID_BASIC_CONSTRAINTS, _seq(), critical=True))
        extensions.append(_extension(OID_KEY_USAGE, _key_usage((KU_DIGITAL_SIGNATURE,)), True))
    if purposes:
        extensions.append(_extension(
            OID_EXT_KEY_USAGE, _seq(*(_oid(_PURPOSE_OIDS[p]) for p in purposes))))
    if dns_names or ip_addresses or uris:
        extensions.append(_extension(OID_SUBJECT_ALT_NAME, _san(dns_names, ip_addresses, uris)))
    extensions.append(_extension(OID_SUBJECT_KEY_ID, _octets(_key_id(subject_key))))
    extensions.append(_extension(
        OID_AUTHORITY_KEY_ID, _seq(_tlv(0x80, _key_id(issuer_public_key)))))
    tbs = _seq(
        _explicit(0, _int(2)),
        _int(serial),
        signature_alg,
        issuer_name,
        _seq(_time(not_before), _time(not_after)),
        subject_name,
        _spki(subject_key),
        _explicit(3, _seq(*extensions)),
    )
    signature = issuer_key.sign(tbs)
    return _seq(tbs, signature_alg, _bitstring(signature))


class PQCertificate:
    """A parsed ML-DSA certificate."""

    def __init__(self, der):
        self.der = bytes(der)
        tag, content, end = _read(self.der)
        if tag != 0x30 or end != len(self.der):
            raise CertificateError("a certificate is one DER SEQUENCE")
        parts = _children(content)
        if len(parts) != 3:
            raise CertificateError("a certificate has three parts")
        self.tbs = parts[0][2]
        sig_alg = _children(parts[1][1])
        self.signature_oid = _decode_oid(sig_alg[0][1])
        if parts[2][0] != 0x03 or not parts[2][1] or parts[2][1][0] != 0:
            raise CertificateError("bad signature BIT STRING")
        self.signature = parts[2][1][1:]
        fields = _children(parts[0][1])
        index = 0
        self.version = 1
        if fields[0][0] == 0xA0:
            self.version = int.from_bytes(_read(fields[0][1])[1], "big") + 1
            index = 1
        self.serial_number = int.from_bytes(fields[index][1], "big", signed=True)
        inner_alg = _decode_oid(_children(fields[index + 1][1])[0][1])
        if inner_alg != self.signature_oid:
            raise CertificateError("the two signature algorithms disagree")
        self.issuer_der = fields[index + 2][2]
        self.issuer_attributes = _parse_name(fields[index + 2][1])
        validity = _children(fields[index + 3][1])
        self.not_before = _decode_time(validity[0][0], validity[0][1])
        self.not_after = _decode_time(validity[1][0], validity[1][1])
        self.subject_der = fields[index + 4][2]
        self.subject_attributes = _parse_name(fields[index + 4][1])
        spki = _children(fields[index + 5][1])
        key_oid = _decode_oid(_children(spki[0][1])[0][1])
        if key_oid not in MLDSA_OIDS:
            raise CertificateError("not an ML-DSA certificate")
        if spki[1][0] != 0x03 or spki[1][1][:1] != b"\x00":
            raise CertificateError("bad subjectPublicKey")
        self._public_key = PublicKey(MLDSA_OIDS[key_oid], spki[1][1][1:])
        expected = _SCHEMES[self._public_key.algorithm].public_key_size
        if len(self._public_key.material) != expected:
            raise CertificateError("ML-DSA public key has the wrong length")
        self.is_ca = False
        self.path_length = None
        self.key_usage = None
        self.extended_key_usage = None
        self.dns_names, self.ip_addresses, self.uris = [], [], []
        self.subject_key_id = None
        self.authority_key_id = None
        self.unknown_critical = []
        for tag, value, _raw in fields[index + 6 :]:
            if tag == 0xA3:
                self._parse_extensions(_read(value)[1])

    def _parse_extensions(self, content):
        for _tag, ext, _raw in _children(content):
            items = _children(ext)
            oid = _decode_oid(items[0][1])
            critical = len(items) == 3 and items[1][1] == b"\xff"
            value = items[-1][1]
            if oid == OID_BASIC_CONSTRAINTS:
                inner = _children(_read(value)[1])
                if inner and inner[0][0] == 0x01:
                    self.is_ca = inner[0][1] == b"\xff"
                    if len(inner) > 1 and inner[1][0] == 0x02:
                        self.path_length = int.from_bytes(inner[1][1], "big")
            elif oid == OID_KEY_USAGE:
                _t, bits, _e = _read(value)
                raw = int.from_bytes(bits[1:], "big") if len(bits) > 1 else 0
                width = 8 * (len(bits) - 1)
                self.key_usage = {i for i in range(width) if raw >> (width - 1 - i) & 1}
            elif oid == OID_EXT_KEY_USAGE:
                self.extended_key_usage = [_decode_oid(v) for _t, v, _r in _children(_read(value)[1])]
            elif oid == OID_SUBJECT_ALT_NAME:
                for tag, name, _r in _children(_read(value)[1]):
                    if tag == 0x82:
                        self.dns_names.append(name.decode("ascii").lower())
                    elif tag == 0x87:
                        self.ip_addresses.append(str(ipaddress.ip_address(name)))
                    elif tag == 0x86:
                        self.uris.append(name.decode("ascii"))
            elif oid == OID_SUBJECT_KEY_ID:
                self.subject_key_id = _read(value)[1]
            elif oid == OID_AUTHORITY_KEY_ID:
                for tag, item, _r in _children(_read(value)[1]):
                    if tag == 0x80:
                        self.authority_key_id = item
            elif critical:
                self.unknown_critical.append(oid)

    # -- cryptography-like accessors ------------------------------------

    def public_key(self):
        return self._public_key

    @property
    def algorithm_name(self):
        return self._public_key.algorithm_name

    @property
    def common_name(self):
        names = [v for oid, v in self.subject_attributes if oid == OID_COMMON_NAME]
        return names[0] if names else None

    @property
    def subject(self):
        return _rfc4514(self.subject_attributes)

    @property
    def issuer(self):
        return _rfc4514(self.issuer_attributes)

    def fingerprint_sha256(self):
        return hashlib.sha256(self.der).hexdigest()

    def to_pem(self):
        return pem_encode("CERTIFICATE", self.der)

    def verify_signed_by(self, issuer_public_key):
        if self.signature_oid not in MLDSA_OIDS:
            return False
        if MLDSA_OIDS[self.signature_oid] != issuer_public_key.algorithm:
            return False
        return issuer_public_key.verify(self.tbs, self.signature)

    def describe(self):
        return {
            "subject": self.subject,
            "issuer": self.issuer,
            "common_name": self.common_name,
            "dns_names": list(self.dns_names),
            "ip_addresses": list(self.ip_addresses),
            "uris": list(self.uris),
            "serial_number": self.serial_number,
            "not_valid_after": self.not_after.isoformat(),
            "fingerprint_sha256": self.fingerprint_sha256(),
            "public_key_algorithm": self.algorithm_name,
        }

    def __eq__(self, other):
        return isinstance(other, PQCertificate) and other.der == self.der

    def __hash__(self):
        return hash(self.der)

    def __repr__(self):
        return f"<PQCertificate {self.subject} {self.algorithm_name}>"


def is_mldsa_certificate(der):
    """True when ``der`` parses as a certificate with an ML-DSA public key."""
    try:
        PQCertificate(der)
    except (CertificateError, IndexError, ValueError, UnicodeDecodeError):
        return False
    return True


def parse_certificate(der):
    try:
        return PQCertificate(der)
    except (IndexError, UnicodeDecodeError) as exc:
        raise CertificateError(f"malformed certificate: {exc}") from None


def _matches_dns(pattern, name):
    pattern, name = pattern.lower().rstrip("."), name.lower().rstrip(".")
    if pattern == name:
        return True
    if pattern.startswith("*.") and "." in name:
        return name.split(".", 1)[1] == pattern[2:] and not name.startswith(".")
    return False


class PQTrustStore:
    """The ML-DSA roots peer chains must lead to."""

    def __init__(self, roots_der):
        self.roots = [parse_certificate(der) for der in roots_der]
        if not self.roots:
            raise ValueError("a trust store needs at least one CA certificate")

    @classmethod
    def from_pem(cls, pem):
        return cls(certificates_from_pem(pem))

    def verify(self, chain_der, *, purpose=PURPOSE_SERVER, server_name=None, now=None):
        """Validate ``chain_der`` (leaf first); return the leaf PQCertificate."""
        if not chain_der:
            raise CertificateError("the peer sent no certificate")
        moment = now or datetime.datetime.now(datetime.UTC)
        chain = [parse_certificate(der) for der in chain_der]
        leaf = chain[0]
        self._check_leaf(leaf, purpose, server_name, moment)
        current = leaf
        intermediates = chain[1:]
        for depth in range(MAX_CHAIN_DEPTH):
            for root in self.roots:
                if root.subject_der == current.issuer_der and current.verify_signed_by(root.public_key()):
                    self._check_issuer(root, depth, moment)
                    return leaf
            parent = next(
                (c for c in intermediates
                 if c.subject_der == current.issuer_der and current.verify_signed_by(c.public_key())),
                None,
            )
            if parent is None:
                raise CertificateError("certificate does not chain to a trusted ML-DSA root")
            self._check_issuer(parent, depth, moment)
            intermediates = [c for c in intermediates if c is not parent]
            current = parent
        raise CertificateError("certificate chain is too long")

    @staticmethod
    def _check_validity(cert, moment):
        if moment < cert.not_before or moment > cert.not_after:
            raise CertificateError(f"certificate {cert.subject} is outside its validity period")
        if cert.unknown_critical:
            raise CertificateError(f"unsupported critical extension {cert.unknown_critical[0]}")

    def _check_issuer(self, cert, depth, moment):
        self._check_validity(cert, moment)
        if not cert.is_ca:
            raise CertificateError(f"{cert.subject} is not a certificate authority")
        if cert.key_usage is not None and KU_KEY_CERT_SIGN not in cert.key_usage:
            raise CertificateError(f"{cert.subject} may not sign certificates")
        if cert.path_length is not None and depth > cert.path_length:
            raise CertificateError(f"{cert.subject} path length exceeded")

    def _check_leaf(self, leaf, purpose, server_name, moment):
        self._check_validity(leaf, moment)
        if leaf.key_usage is not None and KU_DIGITAL_SIGNATURE not in leaf.key_usage:
            raise CertificateError("leaf certificate may not sign handshakes")
        wanted = _PURPOSE_OIDS.get(purpose)
        if leaf.extended_key_usage is not None and wanted not in leaf.extended_key_usage:
            raise CertificateError(f"certificate is not valid for {purpose} authentication")
        if server_name is not None:
            try:
                address = str(ipaddress.ip_address(server_name))
            except ValueError:
                address = None
            if address is not None:
                ok = address in leaf.ip_addresses
            else:
                ok = any(_matches_dns(pattern, str(server_name)) for pattern in leaf.dns_names)
            if not ok:
                raise CertificateError(f"certificate does not name {server_name}")


class PQTLSMaterial:
    """A certificate, its chain and its private key, ready for HTTP/3 and RPC.

    Exposes the attributes wsbuilder's servers and clients read from TLS
    material (``certificate_pem``, ``chain_pem``, ``private_key_pem``,
    ``key_password``) plus, for servers doing mutual TLS, ``client_ca_pem``
    and ``require_client_cert``.
    """

    def __init__(self, certificate_pem, private_key_pem, chain_pem=b"", *, client_ca_pem=None,
                 require_client_cert=False):
        self.certificate_pem = bytes(certificate_pem)
        self.private_key_pem = bytes(private_key_pem)
        self.chain_pem = bytes(chain_pem or b"")
        self.key_password = None
        self.client_ca_pem = client_ca_pem
        self.require_client_cert = bool(require_client_cert)
        self.certificate = parse_certificate(certificates_from_pem(self.certificate_pem)[0])
        self.private_key = load_private_key_pem(self.private_key_pem)
        if self.private_key is None:
            raise CertificateError("private_key_pem holds no ML-DSA private key")
        if self.private_key.public_key() != self.certificate.public_key():
            raise CertificateError("the private key does not match the certificate")

    def chain_der(self):
        return [self.certificate.der] + certificates_from_pem(self.chain_pem)

    def with_client_auth(self, client_ca_pem, require=True):
        """A copy that asks clients for certificates from ``client_ca_pem``."""
        return PQTLSMaterial(self.certificate_pem, self.private_key_pem, self.chain_pem,
                             client_ca_pem=client_ca_pem, require_client_cert=require)

    def current(self):
        return self

    def ssl_context(self, *, alpn_protocols=None, key_exchange="hybrid"):
        """A TCP server ``SSLContext`` (HTTP/1.1, HTTP/2) using this ML-DSA identity.

        Needs OpenSSL 3.5 or later, the first release that signs TLS
        handshakes with ML-DSA. The context is TLS 1.3 only and is cached, so
        ``app.run(host, port, ssl_context=material)`` builds it once.
        """
        import shutil
        import ssl
        import tempfile

        from .tls_status import harden_ssl_context, openssl_offers_hybrid_by_default

        cached = getattr(self, "_ssl_context", None)
        if cached is not None:
            return cached
        if not openssl_offers_hybrid_by_default():
            raise RuntimeError(
                f"ML-DSA certificates over TCP TLS need OpenSSL 3.5+, this Python has "
                f"{ssl.OPENSSL_VERSION}; serve them over HTTP/3 (wsbuilder's own TLS) instead"
            )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        directory = tempfile.mkdtemp(prefix="wsbuilder-pq-")
        try:
            paths = self.write(directory)
            context.load_cert_chain(paths["crt"], paths["key"])
            if self.client_ca_pem:
                ca_path = os.path.join(directory, "client-ca.pem")
                with open(ca_path, "wb") as stream:
                    stream.write(bytes(self.client_ca_pem))
                context.load_verify_locations(cafile=ca_path)
                context.verify_mode = (
                    ssl.CERT_REQUIRED if self.require_client_cert else ssl.CERT_OPTIONAL
                )
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        if alpn_protocols:
            context.set_alpn_protocols(list(alpn_protocols))
        harden_ssl_context(context, key_exchange)
        self._ssl_context = context
        return context

    def write(self, directory, name="server"):
        """Write ``name.crt``, ``name.key`` (mode 0600) and the chain to ``directory``."""
        os.makedirs(directory, exist_ok=True)
        paths = {}
        for suffix, data, mode in (("crt", self.certificate_pem + self.chain_pem, 0o644),
                                   ("key", self.private_key_pem, 0o600)):
            path = os.path.join(directory, f"{name}.{suffix}")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            paths[suffix] = path
        return paths


class PQCertificateAuthority:
    """An ML-DSA certificate authority for a post-quantum internal PKI."""

    def __init__(self, private_key, certificate_der):
        self.private_key = private_key
        self.certificate = parse_certificate(certificate_der)
        if private_key.public_key() != self.certificate.public_key():
            raise CertificateError("the CA key does not match its certificate")

    @classmethod
    def generate(cls, common_name="wsbuilder PQ CA", *, algorithm="ML-DSA-65", valid_days=3650,
                 organization=None, path_length=0):
        key = PrivateKey.generate(algorithm)
        if algorithm_id(algorithm) not in _SCHEMES:
            raise ValueError("a PQ certificate authority uses an ML-DSA algorithm")
        name = _name(common_name, organization)
        now = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
        der = build_certificate(
            subject_key=key.public_key(), issuer_key=key, subject_name=name, issuer_name=name,
            not_before=now - datetime.timedelta(minutes=5),
            not_after=now + datetime.timedelta(days=valid_days),
            is_ca=True, path_length=path_length,
        )
        return cls(key, der)

    @classmethod
    def from_pem(cls, certificate_pem, private_key_pem):
        key = load_private_key_pem(private_key_pem)
        if key is None:
            raise CertificateError("private_key_pem holds no ML-DSA private key")
        return cls(key, certificates_from_pem(certificate_pem)[0])

    @property
    def certificate_pem(self):
        return self.certificate.to_pem()

    @property
    def certificate_der(self):
        return self.certificate.der

    def private_key_pem(self):
        return private_key_to_pem(self.private_key)

    def trust_store(self):
        return PQTrustStore([self.certificate.der])

    def _issue(self, common_name, purposes, *, dns_names=(), ip_addresses=(), uris=(),
               valid_days=90, algorithm=None):
        key = PrivateKey.generate(algorithm or self.private_key.algorithm_name)
        now = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
        der = build_certificate(
            subject_key=key.public_key(),
            issuer_key=self.private_key,
            issuer_public_key=self.certificate.public_key(),
            subject_name=_name(common_name),
            issuer_name=self.certificate.subject_der,
            not_before=now - datetime.timedelta(minutes=5),
            not_after=now + datetime.timedelta(days=valid_days),
            dns_names=dns_names,
            ip_addresses=ip_addresses,
            uris=uris,
            purposes=purposes,
        )
        return PQTLSMaterial(pem_encode("CERTIFICATE", der), private_key_to_pem(key))

    def issue_server(self, common_name, *, dns_names=None, ip_addresses=("127.0.0.1",), **options):
        """Material for a server; ``dns_names`` defaults to ``[common_name]``."""
        names = list(dns_names) if dns_names is not None else [common_name]
        return self._issue(common_name, (PURPOSE_SERVER,), dns_names=names,
                           ip_addresses=ip_addresses or (), **options)

    def issue_client(self, common_name, *, uris=(), **options):
        """Material for a client certificate (mutual TLS)."""
        return self._issue(common_name, (PURPOSE_CLIENT,), uris=uris, **options)


__all__ = [
    "CertificateError",
    "PQCertificate",
    "PQCertificateAuthority",
    "PQTLSMaterial",
    "PQTrustStore",
    "build_certificate",
    "certificates_from_pem",
    "is_mldsa_certificate",
    "load_private_key_pem",
    "parse_certificate",
    "pem_blocks",
    "pem_encode",
    "private_key_from_pkcs8",
    "private_key_to_pem",
    "private_key_to_pkcs8",
]
