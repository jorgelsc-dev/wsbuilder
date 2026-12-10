"""wsbuilder's own post-quantum cryptography: primitives, keys, sealing, tokens, X.509."""

import datetime
import hashlib
import importlib.util
import unittest

from wsbuilder import pqc
from wsbuilder.pqc import aead, mldsa, mlkem, x25519
from wsbuilder.pqc.tokens import TokenAuthority, TokenError, sign_token, verify_token


def _reference(module):
    """``cryptography``'s ML-KEM / ML-DSA, used only to cross-check ours."""
    if importlib.util.find_spec("cryptography") is None:
        return None
    try:
        return importlib.import_module(f"cryptography.hazmat.primitives.asymmetric.{module}")
    except ImportError:
        return None


REF_MLKEM = _reference("mlkem")
REF_MLDSA = _reference("mldsa")


def _sha(data):
    return hashlib.sha256(data).hexdigest()[:32]


class TestMLKEM(unittest.TestCase):
    # SHA-256 prefixes of (ek, dk, ct, shared secret) for seed bytes(range(64))
    # and message bytes(range(100, 132)). ML-KEM-768/1024 were checked against
    # an independent implementation when recorded.
    KNOWN = {
        "ML-KEM-512": ("3ae268dccc5456ac0d0f9b39257dc48f", "17fb29b8c4baf74fb81eea15ffd583b3",
                       "9596d0c11b16c7cf90bb1efd90595bdc", "3a607cff6eafff95c45dcfb474aba907"),
        "ML-KEM-768": ("0b7934c83125c788995e2ba6bd761e33", "dac268bde6a8dd238e9887117d6b664e",
                       "57fe559432dbb3c5547c73f155820622", "c5a74110c158acbaf9c01deb86fa6cc1"),
        "ML-KEM-1024": ("c7b8fa0aa471d5ae18922d6ccad5b31e", "3a2a676c5a242ee683cb6097c8f3e64f",
                        "1fe22ad629280fa1dc35fb4e640ab7ce", "f64fab54e0b56ccc058bf30d5d5d9dc2"),
    }

    def test_known_answers(self):
        for name, (ek_hash, dk_hash, ct_hash, secret) in self.KNOWN.items():
            with self.subTest(name):
                kem = mlkem.get(name)
                ek, dk = kem.keygen(bytes(range(64)))
                shared, ciphertext = kem.encapsulate(ek, bytes(range(100, 132)))
                self.assertEqual(_sha(ek), ek_hash)
                self.assertEqual(_sha(dk), dk_hash)
                self.assertEqual(_sha(ciphertext), ct_hash)
                self.assertEqual(shared.hex()[:32], secret)
                self.assertEqual(kem.decapsulate(dk, ciphertext), shared)

    def test_sizes_and_round_trip(self):
        for kem in (mlkem.ML_KEM_512, mlkem.ML_KEM_768, mlkem.ML_KEM_1024):
            with self.subTest(kem.name):
                ek, dk = kem.keygen()
                self.assertEqual(len(ek), kem.public_key_size)
                self.assertEqual(len(dk), kem.private_key_size)
                shared, ciphertext = kem.encapsulate(ek)
                self.assertEqual(len(ciphertext), kem.ciphertext_size)
                self.assertEqual(len(shared), 32)
                self.assertEqual(kem.decapsulate(dk, ciphertext), shared)
                self.assertEqual(kem.public_key_from_private(dk), ek)

    def test_a_tampered_ciphertext_gives_an_unrelated_secret(self):
        kem = mlkem.ML_KEM_768
        ek, dk = kem.keygen()
        shared, ciphertext = kem.encapsulate(ek)
        forged = bytearray(ciphertext)
        forged[10] ^= 1
        other = kem.decapsulate(dk, bytes(forged))
        self.assertNotEqual(other, shared)
        self.assertEqual(other, kem.decapsulate(dk, bytes(forged)))  # deterministic

    def test_input_checks(self):
        kem = mlkem.ML_KEM_768
        ek, dk = kem.keygen()
        with self.assertRaises(ValueError):
            kem.encapsulate(ek[:-1])
        unreduced = b"\xff\xff\xff" + ek[3:]  # 0xfff >= q is not a valid coefficient
        with self.assertRaises(ValueError):
            kem.encapsulate(unreduced)
        with self.assertRaises(ValueError):
            kem.decapsulate(dk, b"\x00" * 10)
        broken = bytearray(dk)
        broken[kem.private_key_size - 40] ^= 1  # inside H(ek)
        with self.assertRaises(ValueError):
            kem.decapsulate(bytes(broken), kem.encapsulate(ek)[1])
        with self.assertRaises(ValueError):
            kem.keygen(b"short")

    def test_names(self):
        self.assertIs(mlkem.get("mlkem768"), mlkem.ML_KEM_768)
        self.assertIs(mlkem.get("ML_KEM_1024"), mlkem.ML_KEM_1024)
        with self.assertRaises(ValueError):
            mlkem.get("ML-KEM-999")

    @unittest.skipIf(REF_MLKEM is None, "no reference ML-KEM available")
    def test_interoperates_with_an_independent_implementation(self):
        import os

        pairs = ((mlkem.ML_KEM_768, REF_MLKEM.MLKEM768PrivateKey),
                 (mlkem.ML_KEM_1024, REF_MLKEM.MLKEM1024PrivateKey))
        for kem, reference in pairs:
            with self.subTest(kem.name):
                seed = os.urandom(64)
                ek, dk = kem.keygen(seed)
                theirs = reference.from_seed_bytes(seed)
                self.assertEqual(theirs.public_key().public_bytes_raw(), ek)
                shared, ciphertext = kem.encapsulate(ek)
                self.assertEqual(theirs.decapsulate(ciphertext), shared)
                a, b = theirs.public_key().encapsulate()
                their_secret, their_ct = (a, b) if len(a) == 32 else (b, a)
                self.assertEqual(kem.decapsulate(dk, their_ct), their_secret)
                forged = bytes([their_ct[0] ^ 1]) + their_ct[1:]
                self.assertEqual(kem.decapsulate(dk, forged), theirs.decapsulate(forged))


class TestMLDSA(unittest.TestCase):
    # SHA-256 prefixes of (pk, sk, deterministic signature of b"wsbuilder")
    # for seed bytes(range(32)); public keys and signatures were checked
    # against an independent implementation when recorded.
    KNOWN = {
        "ML-DSA-44": ("9f107644c1084526af3bc8098680b054", "04bf6b9f579166a627961dfc5c3bf971",
                      "3d3b5cf96a299dc4bb5c8ca3f38d157a"),
        "ML-DSA-65": ("d666806e11cee19a7c989f7445f90dd4", "9f1e24f47795fe50040384e3d6183988",
                      "be597776a0b147471b3dcbccf6ce4214"),
        "ML-DSA-87": ("91dc389cfaa01470b7f66eee45a4ae90", "764d3e223ed90c07bc91a0ab6ecd170e",
                      "d0229823eddf638ec8caf92a1e8f39c4"),
    }

    def test_known_answers(self):
        for name, (pk_hash, sk_hash, sig_hash) in self.KNOWN.items():
            with self.subTest(name):
                scheme = mldsa.get(name)
                pk, sk = scheme.keygen(bytes(range(32)))
                self.assertEqual(_sha(pk), pk_hash)
                self.assertEqual(_sha(sk), sk_hash)
                signature = scheme.sign(sk, b"wsbuilder", deterministic=True)
                self.assertEqual(_sha(signature), sig_hash)
                self.assertTrue(scheme.verify(pk, b"wsbuilder", signature))

    def test_sign_and_verify(self):
        for scheme in (mldsa.ML_DSA_44, mldsa.ML_DSA_65, mldsa.ML_DSA_87):
            with self.subTest(scheme.name):
                pk, sk = scheme.keygen()
                self.assertEqual((len(pk), len(sk)), (scheme.public_key_size, scheme.private_key_size))
                signature = scheme.sign(sk, b"message", b"ctx")
                self.assertEqual(len(signature), scheme.signature_size)
                self.assertTrue(scheme.verify(pk, b"message", signature, b"ctx"))
                self.assertFalse(scheme.verify(pk, b"messagE", signature, b"ctx"))
                self.assertFalse(scheme.verify(pk, b"message", signature, b"other"))
                self.assertFalse(scheme.verify(pk, b"message", signature[:-1], b"ctx"))
                tampered = bytearray(signature)
                tampered[5] ^= 0x10
                self.assertFalse(scheme.verify(pk, b"message", bytes(tampered), b"ctx"))
                other_pk, _ = scheme.keygen()
                self.assertFalse(scheme.verify(other_pk, b"message", signature, b"ctx"))
                self.assertEqual(scheme.public_key_from_private(sk), pk)

    def test_many_signatures_verify(self):
        # Exercises the rejection loop and hint encoding on many inputs.
        pk, sk = mldsa.ML_DSA_44.keygen(bytes(32))
        for index in range(25):
            message = index.to_bytes(4, "big")
            self.assertTrue(mldsa.ML_DSA_44.verify(pk, message, mldsa.ML_DSA_44.sign(sk, message)))

    def test_hedged_and_deterministic(self):
        pk, sk = mldsa.ML_DSA_44.keygen()
        self.assertEqual(
            mldsa.ML_DSA_44.sign(sk, b"m", deterministic=True),
            mldsa.ML_DSA_44.sign(sk, b"m", deterministic=True),
        )
        self.assertNotEqual(mldsa.ML_DSA_44.sign(sk, b"m"), mldsa.ML_DSA_44.sign(sk, b"m"))

    def test_context_is_limited(self):
        _pk, sk = mldsa.ML_DSA_44.keygen()
        with self.assertRaises(ValueError):
            mldsa.ML_DSA_44.sign(sk, b"m", b"x" * 256)

    @unittest.skipIf(REF_MLDSA is None, "no reference ML-DSA available")
    def test_interoperates_with_an_independent_implementation(self):
        import os

        pairs = ((mldsa.ML_DSA_44, REF_MLDSA.MLDSA44PrivateKey),
                 (mldsa.ML_DSA_65, REF_MLDSA.MLDSA65PrivateKey),
                 (mldsa.ML_DSA_87, REF_MLDSA.MLDSA87PrivateKey))
        for scheme, reference in pairs:
            with self.subTest(scheme.name):
                seed = os.urandom(32)
                pk, sk = scheme.keygen(seed)
                theirs = reference.from_seed_bytes(seed)
                self.assertEqual(theirs.public_key().public_bytes_raw(), pk)
                theirs.public_key().verify(scheme.sign(sk, b"hola", b"ctx"), b"hola", b"ctx")
                self.assertTrue(scheme.verify(pk, b"hola", theirs.sign(b"hola", b"ctx"), b"ctx"))


class TestClassicalAndSymmetric(unittest.TestCase):
    def test_x25519_rfc7748_vectors(self):
        scalar = bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
        point = bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
        self.assertEqual(
            x25519.x25519(scalar, point).hex(),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552",
        )
        alice = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
        bob = bytes.fromhex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
        self.assertEqual(
            x25519.public_key(alice).hex(),
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a",
        )
        shared = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        self.assertEqual(x25519.exchange(alice, x25519.public_key(bob)).hex(), shared)
        self.assertEqual(x25519.exchange(bob, x25519.public_key(alice)).hex(), shared)

    def test_x25519_refuses_low_order_points(self):
        with self.assertRaises(ValueError):
            x25519.exchange(bytes(range(32)), bytes(32))

    def test_chacha20_poly1305_rfc8439(self):
        key = bytes(range(0x80, 0xA0))
        nonce = bytes.fromhex("070000004041424344454647")
        aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
        plaintext = (
            b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip "
            b"for the future, sunscreen would be it."
        )
        sealed = aead.seal(key, nonce, plaintext, aad)
        self.assertEqual(sealed[-16:].hex(), "1ae10b594f09e26a7e902ecbd0600691")
        self.assertTrue(sealed.hex().startswith("d31a8d34648e60db7b86afbc53ef7ec2"))
        self.assertEqual(aead.open_(key, nonce, sealed, aad), plaintext)
        with self.assertRaises(ValueError):
            aead.open_(key, nonce, sealed, b"other aad")

    def test_poly1305_rfc8439(self):
        key = bytes.fromhex("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b")
        tag = aead.poly1305(key, b"Cryptographic Forum Research Group")
        self.assertEqual(tag.hex(), "a8061dc1305136c6c22b8baf0c0127a9")

    def test_hkdf_rfc5869(self):
        okm = aead.hkdf(
            b"\x0b" * 22,
            salt=bytes(range(13)),
            info=bytes(range(0xF0, 0xFA)),
            length=42,
        )
        self.assertEqual(
            okm.hex(),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
            "34007208d5b887185865",
        )


class TestKeysAndSealing(unittest.TestCase):
    def test_seal_and_open_for_every_kem(self):
        for algorithm in pqc.KEM_ALGORITHMS:
            with self.subTest(algorithm):
                private = pqc.generate_kem_key(algorithm)
                blob = pqc.seal(private.public_key(), b"secret", aad=b"user:1")
                self.assertEqual(pqc.open_sealed(private, blob, aad=b"user:1"), b"secret")

    def test_sealed_messages_are_bound_and_authenticated(self):
        private = pqc.generate_kem_key()
        blob = pqc.seal(private.public_key(), "texto", aad=b"a")
        with self.assertRaises(ValueError):
            pqc.open_sealed(private, blob, aad=b"b")
        tampered = bytearray(blob)
        tampered[-1] ^= 1
        with self.assertRaises(ValueError):
            pqc.open_sealed(private, bytes(tampered), aad=b"a")
        with self.assertRaises(ValueError):
            pqc.open_sealed(pqc.generate_kem_key(), blob, aad=b"a")
        with self.assertRaises(ValueError):
            pqc.open_sealed(pqc.generate_kem_key("ML-KEM-768"), blob, aad=b"a")
        self.assertNotEqual(pqc.seal(private.public_key(), b"x"), pqc.seal(private.public_key(), b"x"))

    def test_encapsulation_round_trip(self):
        private = pqc.generate_kem_key("X25519-ML-KEM-1024")
        shared, encapsulation = pqc.encapsulate(private.public_key())
        self.assertEqual(pqc.decapsulate(private, encapsulation), shared)

    def test_text_armor_round_trip(self):
        private = pqc.generate_kem_key()
        text = private.to_text()
        self.assertIn("BEGIN WSBUILDER PQ PRIVATE KEY", text)
        loaded = pqc.load_private_key(text)
        self.assertEqual(loaded, private)
        public_text = private.public_key().to_text()
        self.assertEqual(pqc.load_public_key(public_text), private.public_key())
        self.assertEqual(pqc.load_public_key(text), private.public_key())
        with self.assertRaises(ValueError):
            pqc.load_private_key(public_text)
        with self.assertRaises(ValueError):
            pqc.load_key("not a key")

    def test_signatures(self):
        key = pqc.generate_signing_key("ML-DSA-44")
        signature = pqc.sign(key, "documento", b"ctx")
        self.assertTrue(pqc.verify(key.public_key(), "documento", signature, b"ctx"))
        self.assertFalse(pqc.verify(key.public_key(), "documentO", signature, b"ctx"))
        with self.assertRaises(TypeError):
            pqc.generate_kem_key().sign(b"x")
        with self.assertRaises(ValueError):
            pqc.generate_signing_key("X25519-ML-KEM-768")

    def test_status_reports_every_layer(self):
        report = pqc.status()
        self.assertIn("ML-KEM-768", report["kem"])
        self.assertIn("ML-DSA-65", report["signatures"])
        self.assertIn("tcp_tls", report)
        self.assertIn("http3_quic", report)


class _Request:
    def __init__(self, token=None):
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}


class TestTokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = pqc.generate_signing_key("ML-DSA-44")

    def test_issue_and_verify(self):
        token = sign_token(self.key, {"sub": "ada"}, ttl=60, issuer="auth", audience="api")
        claims = verify_token(self.key.public_key(), token, issuer="auth", audience="api")
        self.assertEqual(claims["sub"], "ada")
        self.assertTrue(token.startswith("wspq1."))

    def test_rejections(self):
        token = sign_token(self.key, {"sub": "ada"}, ttl=60, issuer="auth", now=1000)
        public = self.key.public_key()
        with self.assertRaises(TokenError):
            verify_token(public, token, now=2000)  # expired
        with self.assertRaises(TokenError):
            verify_token(public, token, issuer="other", now=1000)
        with self.assertRaises(TokenError):
            verify_token(public, token, audience="api", now=1000)
        head, claims, signature = token.split(".")
        forged_claims = claims[:-2] + ("AA" if claims[-2:] != "AA" else "BB")
        with self.assertRaises(TokenError):
            verify_token(public, f"{head}.{forged_claims}.{signature}", now=1000)
        with self.assertRaises(TokenError):
            verify_token(pqc.generate_signing_key("ML-DSA-44").public_key(), token, now=1000)
        with self.assertRaises(TokenError):
            verify_token(public, "garbage", now=1000)

    def test_key_rotation(self):
        new = pqc.generate_signing_key("ML-DSA-44")
        token = sign_token(self.key, {"sub": "x"})
        claims = verify_token([new.public_key(), self.key.public_key()], token)
        self.assertEqual(claims["sub"], "x")

    def test_authority_protects_handlers(self):
        authority = TokenAuthority(self.key.to_text(), issuer="svc", default_ttl=60)
        verifier = TokenAuthority(public_keys=[self.key.public_key().to_text()], issuer="svc")

        @verifier.protect(require=lambda claims: claims.get("role") == "admin")
        def handler(request):
            return "ok:" + request.token_claims["sub"]

        self.assertEqual(handler(_Request()).status, 401)
        self.assertEqual(handler(_Request("wspq1.bad.token")).status, 401)
        self.assertEqual(handler(_Request(authority.issue({"sub": "u", "role": "user"}))).status, 403)
        self.assertEqual(handler(_Request(authority.issue({"sub": "a", "role": "admin"}))), "ok:a")
        with self.assertRaises(TokenError):
            verifier.issue({"sub": "x"})
        self.assertFalse(verifier.describe()["can_issue"])

    def test_app_integration(self):
        from wsbuilder import App

        app = App()
        self.addCleanup(app.close)
        tokens = app.enable_pq_tokens(self.key, issuer="app")
        self.assertIs(app.pq_tokens, tokens)
        self.assertEqual(tokens.verify(tokens.issue({"sub": "z"}))["iss"], "app")


class TestCertificates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wsbuilder.pqc.x509 import PQCertificateAuthority

        cls.ca = PQCertificateAuthority.generate("Test PQ CA", algorithm="ML-DSA-44")
        cls.server = cls.ca.issue_server("svc.internal", dns_names=["svc.internal", "*.svc.internal"])
        cls.client = cls.ca.issue_client("billing", uris=["spiffe://internal/billing"])

    def test_chains_verify(self):
        store = self.ca.trust_store()
        leaf = store.verify(self.server.chain_der(), server_name="svc.internal")
        self.assertEqual(leaf.common_name, "svc.internal")
        self.assertEqual(store.verify(self.server.chain_der(), server_name="a.svc.internal"), leaf)
        self.assertEqual(store.verify(self.server.chain_der(), server_name="127.0.0.1"), leaf)
        client = store.verify(self.client.chain_der(), purpose="client")
        self.assertEqual(client.uris, ["spiffe://internal/billing"])
        self.assertEqual(client.describe()["public_key_algorithm"], "ML-DSA-44")

    def test_chains_are_rejected(self):
        from wsbuilder.pqc.x509 import CertificateError, PQCertificateAuthority

        store = self.ca.trust_store()
        cases = {
            "wrong name": lambda: store.verify(self.server.chain_der(), server_name="evil.com"),
            "nested wildcard": lambda: store.verify(self.server.chain_der(), server_name="a.b.svc.internal"),
            "wrong purpose": lambda: store.verify(self.client.chain_der(), server_name="billing"),
            "server as client": lambda: store.verify(self.server.chain_der(), purpose="client"),
            "untrusted": lambda: PQCertificateAuthority.generate("Other", algorithm="ML-DSA-44")
            .trust_store().verify(self.server.chain_der(), server_name="svc.internal"),
            "expired": lambda: store.verify(
                self.server.chain_der(), server_name="svc.internal",
                now=datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=400)),
            "empty": lambda: store.verify([], server_name="svc.internal"),
        }
        for name, attempt in cases.items():
            with self.subTest(name), self.assertRaises(CertificateError):
                attempt()

    def test_a_leaf_cannot_act_as_an_intermediate(self):
        from wsbuilder.pqc import x509 as px

        leaf_key = self.server.private_key
        victim_key = pqc.generate_signing_key("ML-DSA-44")
        der = px.build_certificate(
            subject_key=victim_key.public_key(), issuer_key=leaf_key,
            subject_name=px._name("victim"), issuer_name=self.server.certificate.subject_der,
            purposes=("server",), dns_names=["victim"],
        )
        with self.assertRaises(px.CertificateError):
            self.ca.trust_store().verify([der, self.server.certificate.der], server_name="victim")

    def test_pem_round_trips(self):
        from wsbuilder.pqc.x509 import PQCertificateAuthority, PQTLSMaterial

        again = PQCertificateAuthority.from_pem(self.ca.certificate_pem, self.ca.private_key_pem())
        self.assertEqual(again.certificate.der, self.ca.certificate.der)
        material = PQTLSMaterial(self.server.certificate_pem, self.server.private_key_pem)
        self.assertEqual(material.private_key, self.server.private_key)
        with self.assertRaises(ValueError):
            PQTLSMaterial(self.server.certificate_pem, self.client.private_key_pem)

    @unittest.skipIf(REF_MLDSA is None, "no reference ML-DSA available")
    def test_other_tools_read_our_files(self):
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization

        certificate = x509.load_pem_x509_certificate(self.server.certificate_pem)
        certificate.verify_directly_issued_by(x509.load_pem_x509_certificate(self.ca.certificate_pem))
        key = serialization.load_pem_private_key(self.server.private_key_pem, None)
        self.assertEqual(key.public_key().public_bytes_raw(), self.server.certificate.public_key().material)


class TestTcpTlsPolicy(unittest.TestCase):
    def test_policies(self):
        import ssl

        from wsbuilder.pqc.tls_status import harden_ssl_context, normalize_policy

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        from wsbuilder.pqc import tls_status

        if tls_status.openssl_offers_hybrid_by_default() or tls_status.can_select_groups():
            harden_ssl_context(context, "pq")
            self.assertEqual(context.minimum_version, ssl.TLSVersion.TLSv1_3)
        self.assertEqual(normalize_policy("required"), "pq")
        with self.assertRaises(ValueError):
            normalize_policy("quantum-ish")


if __name__ == "__main__":
    unittest.main()
