"""ML-KEM (FIPS 203), the module-lattice key encapsulation mechanism.

Written in pure Python on top of the standard library (``hashlib`` provides
SHA3-256, SHA3-512, SHAKE128 and SHAKE256), so wsbuilder can negotiate keys
that resist a quantum computer without a third-party dependency.

A KEM is used like a one-shot key exchange: the receiver publishes an
encapsulation key, the sender runs :meth:`MLKEM.encapsulate` on it and gets a
32-byte shared secret plus a ciphertext, and the receiver recovers the same
secret from the ciphertext with :meth:`MLKEM.decapsulate`. Decapsulation is
implicitly rejecting: a tampered ciphertext yields an unrelated pseudorandom
secret instead of an error, so it leaks nothing about the private key.

Three parameter sets, all from the standard:

==============  ==========  ===========  ==========  ==================
name            NIST level  public key   ciphertext  private key
==============  ==========  ===========  ==========  ==================
ML-KEM-512      1           800 bytes    768 bytes   1632 bytes
ML-KEM-768      3           1184 bytes   1088 bytes  2400 bytes
ML-KEM-1024     5           1568 bytes   1568 bytes  3168 bytes
==============  ==========  ===========  ==========  ==================

Private keys are the expanded ``dk`` of FIPS 203. :meth:`MLKEM.keygen` also
accepts the 64-byte seed ``d || z``, which is the compact form other
implementations store and is enough to rebuild the whole key pair.

The arithmetic is not constant time: Python integers do not allow it. The
comparison that decides implicit rejection is done with
``hmac.compare_digest``. Use these primitives where an attacker cannot time
individual decapsulations on a shared machine, which is the normal situation
for a network service.
"""

import hashlib
import hmac
import os

Q = 3329
N = 256
#: 128^-1 mod q, applied at the end of the inverse NTT.
_INV_128 = 3303


def _bitrev7(value):
    return int(f"{value:07b}"[::-1], 2)


#: zeta^BitRev7(i) for the NTT (zeta = 17, a primitive 256th root of unity).
_ZETAS = [pow(17, _bitrev7(i), Q) for i in range(128)]
#: zeta^(2*BitRev7(i)+1) for the base case multiplication.
_GAMMAS = [pow(17, 2 * _bitrev7(i) + 1, Q) for i in range(128)]


def _ntt(poly):
    f = list(poly)
    k = 1
    length = 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = _ZETAS[k]
            k += 1
            for j in range(start, start + length):
                t = zeta * f[j + length] % Q
                f[j + length] = (f[j] - t) % Q
                f[j] = (f[j] + t) % Q
        length >>= 1
    return f


def _intt(poly):
    f = list(poly)
    k = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = _ZETAS[k]
            k -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = zeta * (f[j + length] - t) % Q
        length <<= 1
    return [x * _INV_128 % Q for x in f]


def _multiply_ntt(f, g):
    h = [0] * N
    for i in range(128):
        a0, a1 = f[2 * i], f[2 * i + 1]
        b0, b1 = g[2 * i], g[2 * i + 1]
        h[2 * i] = (a0 * b0 + a1 * b1 * _GAMMAS[i]) % Q
        h[2 * i + 1] = (a0 * b1 + a1 * b0) % Q
    return h


def _add(f, g):
    return [(a + b) % Q for a, b in zip(f, g)]


def _sub(f, g):
    return [(a - b) % Q for a, b in zip(f, g)]


def _byte_encode(poly, d):
    """ByteEncode_d: 256 integers of d bits each, little-endian bit order."""
    acc = 0
    for index, value in enumerate(poly):
        acc |= (value & ((1 << d) - 1)) << (index * d)
    return acc.to_bytes(32 * d, "little")


def _byte_decode(data, d):
    acc = int.from_bytes(data, "little")
    mask = (1 << d) - 1
    values = [(acc >> (index * d)) & mask for index in range(N)]
    if d == 12:
        values = [value % Q for value in values]
    return values


def _compress(poly, d):
    mask = (1 << d) - 1
    return [(((x << d) + Q // 2) // Q) & mask for x in poly]


def _decompress(poly, d):
    half = 1 << (d - 1)
    return [(y * Q + half) >> d for y in poly]


def _sample_ntt(seed):
    """Algorithm 7: rejection-sample a polynomial in the NTT domain."""
    length = 840
    while True:
        stream = hashlib.shake_128(seed).digest(length)
        coefficients = []
        for offset in range(0, length - 2, 3):
            c0, c1, c2 = stream[offset], stream[offset + 1], stream[offset + 2]
            d1 = c0 + 256 * (c1 & 0x0F)
            d2 = (c1 >> 4) + 16 * c2
            if d1 < Q:
                coefficients.append(d1)
                if len(coefficients) == N:
                    return coefficients
            if d2 < Q:
                coefficients.append(d2)
                if len(coefficients) == N:
                    return coefficients
        length += 504


def _sample_cbd(data, eta):
    """Algorithm 8: centered binomial distribution from 64*eta bytes."""
    bits = int.from_bytes(data, "little")
    out = []
    for i in range(N):
        base = 2 * i * eta
        x = bin((bits >> base) & ((1 << eta) - 1)).count("1")
        y = bin((bits >> (base + eta)) & ((1 << eta) - 1)).count("1")
        out.append((x - y) % Q)
    return out


def _prf(eta, seed, nonce):
    return hashlib.shake_256(seed + bytes([nonce])).digest(64 * eta)


def _G(data):
    digest = hashlib.sha3_512(data).digest()
    return digest[:32], digest[32:]


def _H(data):
    return hashlib.sha3_256(data).digest()


def _J(data):
    return hashlib.shake_256(data).digest(32)


class MLKEM:
    """One ML-KEM parameter set. Use the module level instances."""

    def __init__(self, name, k, eta1, eta2, du, dv):
        self.name = name
        self.k = k
        self.eta1 = eta1
        self.eta2 = eta2
        self.du = du
        self.dv = dv
        self.public_key_size = 384 * k + 32
        self.private_key_size = 768 * k + 96
        self.ciphertext_size = 32 * (du * k + dv)
        self.shared_secret_size = 32
        self.seed_size = 64

    def __repr__(self):
        return f"<MLKEM {self.name}>"

    # -- K-PKE ------------------------------------------------------------

    def _matrix(self, rho):
        k = self.k
        return [[_sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]

    def _pke_keygen(self, d):
        k = self.k
        rho, sigma = _G(d + bytes([k]))
        matrix = self._matrix(rho)
        nonce = 0
        s = []
        for _ in range(k):
            s.append(_ntt(_sample_cbd(_prf(self.eta1, sigma, nonce), self.eta1)))
            nonce += 1
        e = []
        for _ in range(k):
            e.append(_ntt(_sample_cbd(_prf(self.eta1, sigma, nonce), self.eta1)))
            nonce += 1
        t = []
        for i in range(k):
            acc = e[i]
            for j in range(k):
                acc = _add(acc, _multiply_ntt(matrix[i][j], s[j]))
            t.append(acc)
        ek = b"".join(_byte_encode(poly, 12) for poly in t) + rho
        dk = b"".join(_byte_encode(poly, 12) for poly in s)
        return ek, dk

    def _pke_encrypt(self, ek, message, randomness):
        k = self.k
        t = [_byte_decode(ek[384 * i : 384 * (i + 1)], 12) for i in range(k)]
        rho = ek[384 * k :]
        matrix = self._matrix(rho)
        nonce = 0
        y = []
        for _ in range(k):
            y.append(_ntt(_sample_cbd(_prf(self.eta1, randomness, nonce), self.eta1)))
            nonce += 1
        e1 = []
        for _ in range(k):
            e1.append(_sample_cbd(_prf(self.eta2, randomness, nonce), self.eta2))
            nonce += 1
        e2 = _sample_cbd(_prf(self.eta2, randomness, nonce), self.eta2)
        u = []
        for i in range(k):
            acc = [0] * N
            for j in range(k):
                acc = _add(acc, _multiply_ntt(matrix[j][i], y[j]))
            u.append(_add(_intt(acc), e1[i]))
        acc = [0] * N
        for j in range(k):
            acc = _add(acc, _multiply_ntt(t[j], y[j]))
        mu = _decompress(_byte_decode(message, 1), 1)
        v = _add(_add(_intt(acc), e2), mu)
        c1 = b"".join(_byte_encode(_compress(poly, self.du), self.du) for poly in u)
        c2 = _byte_encode(_compress(v, self.dv), self.dv)
        return c1 + c2

    def _pke_decrypt(self, dk, ciphertext):
        k, du, dv = self.k, self.du, self.dv
        step = 32 * du
        u = [
            _ntt(_decompress(_byte_decode(ciphertext[step * i : step * (i + 1)], du), du))
            for i in range(k)
        ]
        v = _decompress(_byte_decode(ciphertext[step * k :], dv), dv)
        s = [_byte_decode(dk[384 * i : 384 * (i + 1)], 12) for i in range(k)]
        acc = [0] * N
        for i in range(k):
            acc = _add(acc, _multiply_ntt(s[i], u[i]))
        w = _sub(v, _intt(acc))
        return _byte_encode(_compress(w, 1), 1)

    # -- ML-KEM -----------------------------------------------------------

    def keygen(self, seed=None):
        """Return ``(encapsulation_key, decapsulation_key)`` as bytes.

        ``seed`` is the optional 64-byte ``d || z`` of FIPS 203; without it
        fresh randomness from ``os.urandom`` is used.
        """
        if seed is None:
            seed = os.urandom(64)
        seed = bytes(seed)
        if len(seed) != 64:
            raise ValueError("an ML-KEM seed is 64 bytes (d || z)")
        d, z = seed[:32], seed[32:]
        ek, dk_pke = self._pke_keygen(d)
        dk = dk_pke + ek + _H(ek) + z
        return ek, dk

    def check_public_key(self, ek):
        """Raise ValueError unless ``ek`` passes the FIPS 203 input checks."""
        ek = bytes(ek)
        if len(ek) != self.public_key_size:
            raise ValueError(f"{self.name} public keys are {self.public_key_size} bytes")
        for i in range(self.k):
            chunk = ek[384 * i : 384 * (i + 1)]
            if _byte_encode(_byte_decode(chunk, 12), 12) != chunk:
                raise ValueError(f"{self.name} public key is not reduced modulo q")
        return ek

    def check_private_key(self, dk):
        dk = bytes(dk)
        if len(dk) != self.private_key_size:
            raise ValueError(f"{self.name} private keys are {self.private_key_size} bytes")
        k = self.k
        ek = dk[384 * k : 768 * k + 32]
        if not hmac.compare_digest(_H(ek), dk[768 * k + 32 : 768 * k + 64]):
            raise ValueError(f"{self.name} private key fails its hash check")
        return dk

    def public_key_from_private(self, dk):
        """The encapsulation key embedded in an expanded private key."""
        dk = self.check_private_key(dk)
        return dk[384 * self.k : 768 * self.k + 32]

    def encapsulate(self, ek, message=None):
        """Return ``(shared_secret, ciphertext)`` for the public key ``ek``.

        ``message`` (32 bytes) exists for known-answer tests only; leave it
        out so fresh randomness is drawn.
        """
        ek = self.check_public_key(ek)
        if message is None:
            message = os.urandom(32)
        message = bytes(message)
        if len(message) != 32:
            raise ValueError("the ML-KEM message is 32 bytes")
        shared, randomness = _G(message + _H(ek))
        return shared, self._pke_encrypt(ek, message, randomness)

    def decapsulate(self, dk, ciphertext):
        """Recover the shared secret; a forged ciphertext gives a random one."""
        dk = self.check_private_key(dk)
        ciphertext = bytes(ciphertext)
        if len(ciphertext) != self.ciphertext_size:
            raise ValueError(f"{self.name} ciphertexts are {self.ciphertext_size} bytes")
        k = self.k
        dk_pke = dk[: 384 * k]
        ek = dk[384 * k : 768 * k + 32]
        h = dk[768 * k + 32 : 768 * k + 64]
        z = dk[768 * k + 64 :]
        message = self._pke_decrypt(dk_pke, ciphertext)
        shared, randomness = _G(message + h)
        rejected = _J(z + ciphertext)
        again = self._pke_encrypt(ek, message, randomness)
        if hmac.compare_digest(again, ciphertext):
            return shared
        return rejected


ML_KEM_512 = MLKEM("ML-KEM-512", k=2, eta1=3, eta2=2, du=10, dv=4)
ML_KEM_768 = MLKEM("ML-KEM-768", k=3, eta1=2, eta2=2, du=10, dv=4)
ML_KEM_1024 = MLKEM("ML-KEM-1024", k=4, eta1=2, eta2=2, du=11, dv=5)

PARAMETER_SETS = {kem.name: kem for kem in (ML_KEM_512, ML_KEM_768, ML_KEM_1024)}


def get(name):
    """Look a parameter set up by name: ``"ML-KEM-768"``, ``"mlkem768"``..."""
    key = str(name).upper().replace("_", "-")
    if not key.startswith("ML-KEM-"):
        key = "ML-KEM-" + key.replace("MLKEM", "").strip("-")
    try:
        return PARAMETER_SETS[key]
    except KeyError:
        raise ValueError(f"unknown ML-KEM parameter set: {name!r}") from None


__all__ = ["ML_KEM_512", "ML_KEM_768", "ML_KEM_1024", "MLKEM", "PARAMETER_SETS", "get"]
