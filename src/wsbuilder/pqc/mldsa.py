"""ML-DSA (FIPS 204), the module-lattice digital signature algorithm.

Pure Python on top of ``hashlib`` (SHAKE128 and SHAKE256), so wsbuilder can
sign and verify with a post-quantum scheme without third-party code.

==============  ==========  ===========  ===========  ==========
name            NIST level  public key   private key  signature
==============  ==========  ===========  ===========  ==========
ML-DSA-44       2           1312 bytes   2560 bytes   2420 bytes
ML-DSA-65       3           1952 bytes   4032 bytes   3309 bytes
ML-DSA-87       5           2592 bytes   4896 bytes   4627 bytes
==============  ==========  ===========  ===========  ==========

Signatures are the "pure" ML-DSA of the standard, with the optional context
string (at most 255 bytes) that binds a signature to one use. Signing is
hedged by default: fresh randomness is mixed in, which protects against
fault attacks; ``deterministic=True`` gives the deterministic variant.

Private keys are the encoded ``sk`` of FIPS 204. :meth:`MLDSA.keygen` also
takes the 32-byte seed ``xi``, which other implementations store as the
compact private key.

As with every Python implementation, the arithmetic is not constant time.
"""

import hashlib
import hmac
import os

Q = 8380417
N = 256
D = 13
#: 256^-1 mod q, applied at the end of the inverse NTT.
_INV_256 = 8347681


def _bitrev8(value):
    return int(f"{value:08b}"[::-1], 2)


_ZETAS = [pow(1753, _bitrev8(i), Q) for i in range(256)]


def _ntt(poly):
    w = list(poly)
    m = 0
    length = 128
    while length >= 1:
        for start in range(0, N, 2 * length):
            m += 1
            zeta = _ZETAS[m]
            for j in range(start, start + length):
                t = zeta * w[j + length] % Q
                w[j + length] = (w[j] - t) % Q
                w[j] = (w[j] + t) % Q
        length >>= 1
    return w


def _intt(poly):
    w = list(poly)
    m = 256
    length = 1
    while length < N:
        for start in range(0, N, 2 * length):
            m -= 1
            zeta = Q - _ZETAS[m]
            for j in range(start, start + length):
                t = w[j]
                w[j] = (t + w[j + length]) % Q
                w[j + length] = zeta * (t - w[j + length]) % Q
        length <<= 1
    return [x * _INV_256 % Q for x in w]


def _pointwise(f, g):
    return [a * b % Q for a, b in zip(f, g)]


def _add(f, g):
    return [(a + b) % Q for a, b in zip(f, g)]


def _sub(f, g):
    return [(a - b) % Q for a, b in zip(f, g)]


def _centered(value, modulus):
    """r mod± m: the representative in (-m/2, m/2]."""
    r = value % modulus
    if r > modulus >> 1:
        r -= modulus
    return r


def _inf_norm(polys):
    worst = 0
    for poly in polys:
        for x in poly:
            x %= Q
            v = Q - x if x > (Q >> 1) else x
            if v > worst:
                worst = v
    return worst


def _shake256(data, length):
    return hashlib.shake_256(data).digest(length)


def _bitlen(value):
    return int(value).bit_length()


def _simple_bit_pack(poly, bound):
    bits = _bitlen(bound)
    acc = 0
    for index, value in enumerate(poly):
        acc |= value << (index * bits)
    return acc.to_bytes(32 * bits, "little")


def _simple_bit_unpack(data, bound):
    bits = _bitlen(bound)
    acc = int.from_bytes(data, "little")
    mask = (1 << bits) - 1
    return [(acc >> (index * bits)) & mask for index in range(N)]


def _bit_pack(poly, a, b):
    """Coefficients in [-a, b], stored as ``b - w`` in bitlen(a + b) bits."""
    bits = _bitlen(a + b)
    acc = 0
    for index, value in enumerate(poly):
        acc |= (b - _centered(value, Q)) << (index * bits)
    return acc.to_bytes(32 * bits, "little")


def _bit_unpack(data, a, b):
    bits = _bitlen(a + b)
    acc = int.from_bytes(data, "little")
    mask = (1 << bits) - 1
    return [(b - ((acc >> (index * bits)) & mask)) % Q for index in range(N)]


class MLDSA:
    """One ML-DSA parameter set. Use the module level instances."""

    def __init__(self, name, *, tau, lam, gamma1, gamma2, k, l, eta, omega):  # noqa: E741 (FIPS 204 names)
        self.name = name
        self.tau = tau
        self.lam = lam
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.k = k
        self.l = l
        self.eta = eta
        self.beta = tau * eta
        self.omega = omega
        self.c_tilde_size = lam // 4
        self._eta_bits = _bitlen(2 * eta)
        self._z_bits = 1 + _bitlen(gamma1 - 1)
        self._w1_bound = (Q - 1) // (2 * gamma2) - 1
        self.public_key_size = 32 + 320 * k
        self.private_key_size = 128 + 32 * ((k + l) * self._eta_bits) + 416 * k
        self.signature_size = self.c_tilde_size + l * 32 * self._z_bits + omega + k
        self.seed_size = 32

    def __repr__(self):
        return f"<MLDSA {self.name}>"

    # -- sampling ---------------------------------------------------------

    def _rej_ntt_poly(self, seed):
        length = 894
        while True:
            stream = hashlib.shake_128(seed).digest(length)
            out = []
            for offset in range(0, length - 2, 3):
                value = stream[offset] | (stream[offset + 1] << 8) | ((stream[offset + 2] & 0x7F) << 16)
                if value < Q:
                    out.append(value)
                    if len(out) == N:
                        return out
            length += 504

    def _rej_bounded_poly(self, seed):
        eta = self.eta
        length = 272
        while True:
            stream = _shake256(seed, length)
            out = []
            for byte in stream:
                for half in (byte & 0x0F, byte >> 4):
                    if eta == 2:
                        if half < 15:
                            out.append((2 - half % 5) % Q)
                    elif half < 9:
                        out.append((4 - half) % Q)
                    if len(out) == N:
                        return out
            length += 136

    def _expand_a(self, rho):
        return [
            [self._rej_ntt_poly(rho + bytes([s, r])) for s in range(self.l)]
            for r in range(self.k)
        ]

    def _expand_s(self, rho_prime):
        s1 = [self._rej_bounded_poly(rho_prime + r.to_bytes(2, "little")) for r in range(self.l)]
        s2 = [
            self._rej_bounded_poly(rho_prime + (r + self.l).to_bytes(2, "little"))
            for r in range(self.k)
        ]
        return s1, s2

    def _expand_mask(self, rho, kappa):
        bits = self._z_bits
        out = []
        for r in range(self.l):
            data = _shake256(rho + (kappa + r).to_bytes(2, "little"), 32 * bits)
            out.append(_bit_unpack(data, self.gamma1 - 1, self.gamma1))
        return out

    def _sample_in_ball(self, seed):
        tau = self.tau
        length = 8 + 272
        while True:
            stream = _shake256(seed, length)
            signs = int.from_bytes(stream[:8], "little")
            c = [0] * N
            position = 8
            ok = True
            for i in range(N - tau, N):
                while True:
                    if position >= length:
                        ok = False
                        break
                    j = stream[position]
                    position += 1
                    if j <= i:
                        break
                if not ok:
                    break
                c[i] = c[j]
                c[j] = Q - 1 if (signs >> (i + tau - N)) & 1 else 1
            if ok:
                return c
            length += 136

    # -- rounding ---------------------------------------------------------

    def _power2round(self, value):
        r = value % Q
        r0 = _centered(r, 1 << D)
        return (r - r0) >> D, r0

    def _decompose(self, value):
        r = value % Q
        r0 = _centered(r, 2 * self.gamma2)
        if r - r0 == Q - 1:
            return 0, r0 - 1
        return (r - r0) // (2 * self.gamma2), r0

    def _high_bits(self, value):
        return self._decompose(value)[0]

    def _low_bits(self, value):
        return self._decompose(value)[1]

    def _use_hint(self, hint, value):
        m = (Q - 1) // (2 * self.gamma2)
        r1, r0 = self._decompose(value)
        if hint:
            return (r1 + 1) % m if r0 > 0 else (r1 - 1) % m
        return r1

    # -- encodings --------------------------------------------------------

    def _pk_encode(self, rho, t1):
        return rho + b"".join(_simple_bit_pack(poly, (1 << (_bitlen(Q - 1) - D)) - 1) for poly in t1)

    def _pk_decode(self, pk):
        pk = bytes(pk)
        if len(pk) != self.public_key_size:
            raise ValueError(f"{self.name} public keys are {self.public_key_size} bytes")
        rho = pk[:32]
        bound = (1 << (_bitlen(Q - 1) - D)) - 1
        t1 = [_simple_bit_unpack(pk[32 + 320 * i : 32 + 320 * (i + 1)], bound) for i in range(self.k)]
        return rho, t1

    def _sk_encode(self, rho, key, tr, s1, s2, t0):
        eta = self.eta
        half = 1 << (D - 1)
        return (
            rho + key + tr
            + b"".join(_bit_pack(poly, eta, eta) for poly in s1)
            + b"".join(_bit_pack(poly, eta, eta) for poly in s2)
            + b"".join(_bit_pack(poly, half - 1, half) for poly in t0)
        )

    def _sk_decode(self, sk):
        sk = bytes(sk)
        if len(sk) != self.private_key_size:
            raise ValueError(f"{self.name} private keys are {self.private_key_size} bytes")
        rho, key, tr = sk[:32], sk[32:64], sk[64:128]
        offset = 128
        step = 32 * self._eta_bits
        s1, s2 = [], []
        for _ in range(self.l):
            s1.append(_bit_unpack(sk[offset : offset + step], self.eta, self.eta))
            offset += step
        for _ in range(self.k):
            s2.append(_bit_unpack(sk[offset : offset + step], self.eta, self.eta))
            offset += step
        half = 1 << (D - 1)
        t0 = []
        for _ in range(self.k):
            t0.append(_bit_unpack(sk[offset : offset + 416], half - 1, half))
            offset += 416
        return rho, key, tr, s1, s2, t0

    def _w1_encode(self, w1):
        return b"".join(_simple_bit_pack(poly, self._w1_bound) for poly in w1)

    def _hint_pack(self, hints):
        out = bytearray(self.omega + self.k)
        index = 0
        for i, poly in enumerate(hints):
            for j, bit in enumerate(poly):
                if bit:
                    out[index] = j
                    index += 1
            out[self.omega + i] = index
        return bytes(out)

    def _hint_unpack(self, data):
        omega = self.omega
        hints = [[0] * N for _ in range(self.k)]
        index = 0
        for i in range(self.k):
            end = data[omega + i]
            if end < index or end > omega:
                return None
            first = index
            while index < end:
                if index > first and data[index - 1] >= data[index]:
                    return None
                hints[i][data[index]] = 1
                index += 1
        if any(data[i] for i in range(index, omega)):
            return None
        return hints

    def _sig_encode(self, c_tilde, z, hints):
        g = self.gamma1
        return c_tilde + b"".join(_bit_pack(poly, g - 1, g) for poly in z) + self._hint_pack(hints)

    def _sig_decode(self, sig):
        size = self.c_tilde_size
        c_tilde = sig[:size]
        step = 32 * self._z_bits
        z = []
        offset = size
        for _ in range(self.l):
            z.append(_bit_unpack(sig[offset : offset + step], self.gamma1 - 1, self.gamma1))
            offset += step
        hints = self._hint_unpack(sig[offset:])
        return c_tilde, z, hints

    # -- algorithms -------------------------------------------------------

    def keygen(self, seed=None):
        """Return ``(public_key, private_key)`` as bytes.

        ``seed`` is the optional 32-byte ``xi`` of FIPS 204.
        """
        if seed is None:
            seed = os.urandom(32)
        seed = bytes(seed)
        if len(seed) != 32:
            raise ValueError("an ML-DSA seed is 32 bytes")
        expanded = _shake256(seed + bytes([self.k, self.l]), 128)
        rho, rho_prime, key = expanded[:32], expanded[32:96], expanded[96:]
        matrix = self._expand_a(rho)
        s1, s2 = self._expand_s(rho_prime)
        s1_hat = [_ntt(poly) for poly in s1]
        t1, t0 = [], []
        for i in range(self.k):
            acc = [0] * N
            for j in range(self.l):
                acc = _add(acc, _pointwise(matrix[i][j], s1_hat[j]))
            t = _add(_intt(acc), s2[i])
            high, low = zip(*(self._power2round(x) for x in t))
            t1.append(list(high))
            t0.append([x % Q for x in low])
        pk = self._pk_encode(rho, t1)
        tr = _shake256(pk, 64)
        sk = self._sk_encode(rho, key, tr, s1, s2, t0)
        return pk, sk

    def public_key_from_private(self, sk):
        """Rebuild the public key from an encoded private key."""
        rho, _key, tr, s1, s2, _t0 = self._sk_decode(sk)
        matrix = self._expand_a(rho)
        s1_hat = [_ntt(poly) for poly in s1]
        t1 = []
        for i in range(self.k):
            acc = [0] * N
            for j in range(self.l):
                acc = _add(acc, _pointwise(matrix[i][j], s1_hat[j]))
            t = _add(_intt(acc), s2[i])
            t1.append([self._power2round(x)[0] for x in t])
        pk = self._pk_encode(rho, t1)
        if not hmac.compare_digest(_shake256(pk, 64), tr):
            raise ValueError(f"{self.name} private key is inconsistent")
        return pk

    @staticmethod
    def _formatted(message, context):
        context = bytes(context or b"")
        if len(context) > 255:
            raise ValueError("an ML-DSA context string is at most 255 bytes")
        return bytes([0, len(context)]) + context + bytes(message)

    def sign(self, sk, message, context=b"", *, deterministic=False):
        """Sign ``message``; ``context`` binds the signature to one use."""
        rnd = bytes(32) if deterministic else os.urandom(32)
        return self._sign_internal(sk, self._formatted(message, context), rnd)

    def verify(self, pk, message, signature, context=b""):
        """True when ``signature`` is valid for ``message`` under ``pk``."""
        try:
            formatted = self._formatted(message, context)
        except ValueError:
            return False
        return self._verify_internal(pk, formatted, signature)

    def _sign_internal(self, sk, message, rnd):
        rho, key, tr, s1, s2, t0 = self._sk_decode(sk)
        k, ell = self.k, self.l
        s1_hat = [_ntt(poly) for poly in s1]
        s2_hat = [_ntt(poly) for poly in s2]
        t0_hat = [_ntt(poly) for poly in t0]
        matrix = self._expand_a(rho)
        mu = _shake256(tr + message, 64)
        rho_pp = _shake256(key + rnd + mu, 64)
        kappa = 0
        gamma1, gamma2, beta = self.gamma1, self.gamma2, self.beta
        while True:
            y = self._expand_mask(rho_pp, kappa)
            kappa += ell
            y_hat = [_ntt(poly) for poly in y]
            w = []
            for i in range(k):
                acc = [0] * N
                for j in range(ell):
                    acc = _add(acc, _pointwise(matrix[i][j], y_hat[j]))
                w.append(_intt(acc))
            w1 = [[self._high_bits(x) for x in poly] for poly in w]
            c_tilde = _shake256(mu + self._w1_encode(w1), self.c_tilde_size)
            c_hat = _ntt(self._sample_in_ball(c_tilde))
            z = [_add(y[j], _intt(_pointwise(c_hat, s1_hat[j]))) for j in range(ell)]
            if _inf_norm(z) >= gamma1 - beta:
                continue
            cs2 = [_intt(_pointwise(c_hat, s2_hat[i])) for i in range(k)]
            r = [_sub(w[i], cs2[i]) for i in range(k)]
            low = [[self._low_bits(x) for x in poly] for poly in r]
            if max(abs(x) for poly in low for x in poly) >= gamma2 - beta:
                continue
            ct0 = [_intt(_pointwise(c_hat, t0_hat[i])) for i in range(k)]
            if _inf_norm(ct0) >= gamma2:
                continue
            hints = []
            count = 0
            for i in range(k):
                row = []
                for j in range(N):
                    base = (r[i][j] + ct0[i][j]) % Q
                    # MakeHint(-ct0, w - cs2 + ct0): does adding -ct0 move the high bits?
                    bit = 1 if self._high_bits(base) != self._high_bits(r[i][j]) else 0
                    row.append(bit)
                    count += bit
                hints.append(row)
            if count > self.omega:
                continue
            return self._sig_encode(c_tilde, z, hints)

    def _verify_internal(self, pk, message, signature):
        signature = bytes(signature)
        if len(signature) != self.signature_size:
            return False
        try:
            rho, t1 = self._pk_decode(pk)
        except ValueError:
            return False
        c_tilde, z, hints = self._sig_decode(signature)
        if hints is None:
            return False
        if _inf_norm(z) >= self.gamma1 - self.beta:
            return False
        matrix = self._expand_a(rho)
        tr = _shake256(bytes(pk), 64)
        mu = _shake256(tr + message, 64)
        c_hat = _ntt(self._sample_in_ball(c_tilde))
        z_hat = [_ntt(poly) for poly in z]
        w1 = []
        for i in range(self.k):
            acc = [0] * N
            for j in range(self.l):
                acc = _add(acc, _pointwise(matrix[i][j], z_hat[j]))
            t1_hat = _ntt([(x << D) % Q for x in t1[i]])
            approx = _intt(_sub(acc, _pointwise(c_hat, t1_hat)))
            w1.append([self._use_hint(h, x) for h, x in zip(hints[i], approx)])
        expected = _shake256(mu + self._w1_encode(w1), self.c_tilde_size)
        return hmac.compare_digest(expected, c_tilde)


ML_DSA_44 = MLDSA("ML-DSA-44", tau=39, lam=128, gamma1=1 << 17, gamma2=(Q - 1) // 88,
                  k=4, l=4, eta=2, omega=80)
ML_DSA_65 = MLDSA("ML-DSA-65", tau=49, lam=192, gamma1=1 << 19, gamma2=(Q - 1) // 32,
                  k=6, l=5, eta=4, omega=55)
ML_DSA_87 = MLDSA("ML-DSA-87", tau=60, lam=256, gamma1=1 << 19, gamma2=(Q - 1) // 32,
                  k=8, l=7, eta=2, omega=75)

PARAMETER_SETS = {scheme.name: scheme for scheme in (ML_DSA_44, ML_DSA_65, ML_DSA_87)}


def get(name):
    """Look a parameter set up by name: ``"ML-DSA-65"``, ``"mldsa65"``..."""
    key = str(name).upper().replace("_", "-")
    if not key.startswith("ML-DSA-"):
        key = "ML-DSA-" + key.replace("MLDSA", "").strip("-")
    try:
        return PARAMETER_SETS[key]
    except KeyError:
        raise ValueError(f"unknown ML-DSA parameter set: {name!r}") from None


__all__ = ["ML_DSA_44", "ML_DSA_65", "ML_DSA_87", "MLDSA", "PARAMETER_SETS", "get"]
