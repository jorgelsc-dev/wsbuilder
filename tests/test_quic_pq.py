"""Post-quantum TLS in wsbuilder's QUIC stack: ML-KEM groups, ML-DSA certificates."""

import json
import threading
import unittest

from cryptography.hazmat.primitives import serialization

from wsbuilder import (
    App,
    CertificateAuthority,
    CertificateManager,
    Http3Client,
    Response,
    RpcClient,
)
from wsbuilder.http3_server import Http3Server, certificate_chain_der
from wsbuilder.pqc.x509 import PQCertificateAuthority
from wsbuilder.quic.client import QuicClientConnection
from wsbuilder.quic.connection import QuicConnection
from wsbuilder.quic.packet import MIN_INITIAL_DATAGRAM
from wsbuilder.quic.tls import (
    ALERT_ILLEGAL_PARAMETER,
    GROUP_MLKEM768,
    GROUP_MLKEM1024,
    GROUP_SECP256R1MLKEM768,
    GROUP_SECP384R1MLKEM1024,
    GROUP_X25519,
    GROUP_X25519MLKEM768,
    PQ_GROUPS,
    TLS_AES_256_GCM_SHA384,
    TLS_CHACHA20_POLY1305_SHA256,
    CertificateTrust,
    ClientHandshake,
    TLSError,
    client_key_share,
    client_shared_secret,
    parse_client_hello,
    resolve_groups,
    server_key_share,
)


def _pump(client, server, first, rounds=30):
    to_server = list(first)
    for count in range(rounds):
        to_client = []
        for datagram in to_server:
            to_client.extend(server.receive_datagram(datagram))
        to_server = []
        for datagram in to_client:
            to_server.extend(client.receive_datagram(datagram))
        if not to_server and not to_client:
            return count
    return rounds


class TestKeyShares(unittest.TestCase):
    def test_every_group_agrees_on_a_secret(self):
        sizes = {GROUP_X25519MLKEM768: 64, GROUP_SECP256R1MLKEM768: 64,
                 GROUP_SECP384R1MLKEM1024: 80, GROUP_MLKEM768: 32, GROUP_MLKEM1024: 32}
        for group in PQ_GROUPS:
            with self.subTest(hex(group)):
                state, share = client_key_share(group)
                answer, server_secret = server_key_share(group, share)
                self.assertEqual(client_shared_secret(group, state, answer), server_secret)
                self.assertEqual(len(server_secret), sizes[group])

    def test_x25519mlkem768_wire_layout(self):
        # ML-KEM first, then X25519 (draft-ietf-tls-ecdhe-mlkem).
        state, share = client_key_share(GROUP_X25519MLKEM768)
        self.assertEqual(len(share), 1184 + 32)
        answer, _secret = server_key_share(GROUP_X25519MLKEM768, share)
        self.assertEqual(len(answer), 1088 + 32)

    def test_malformed_shares_are_illegal_parameters(self):
        _state, share = client_key_share(GROUP_X25519MLKEM768)
        for bad in (share[:-1], share + b"\x00", b"\xff" * len(share)):
            with self.subTest(len(bad)), self.assertRaises(TLSError) as caught:
                server_key_share(GROUP_X25519MLKEM768, bad)
            self.assertEqual(caught.exception.alert, ALERT_ILLEGAL_PARAMETER)

    def test_policies(self):
        self.assertEqual(resolve_groups("hybrid")[0], GROUP_X25519MLKEM768)
        self.assertTrue(all(group in PQ_GROUPS for group in resolve_groups("pq")))
        self.assertNotIn(GROUP_X25519MLKEM768, resolve_groups("classical"))
        self.assertEqual(resolve_groups([GROUP_MLKEM1024]), (GROUP_MLKEM1024,))
        with self.assertRaises(ValueError):
            resolve_groups("maybe")
        with self.assertRaises(ValueError):
            resolve_groups([0x9999])


class TestHandshakes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ca = CertificateAuthority.create("PQ handshake CA")
        material = CertificateManager(ca=ca, common_name="localhost", dns_names=["localhost"]).current()
        cls.chain = certificate_chain_der(material)
        cls.key = serialization.load_pem_private_key(material.private_key_pem, password=None)
        cls.trust = CertificateTrust.from_pem(ca.certificate_pem)
        cls.pq_ca = PQCertificateAuthority.generate("PQ CA", algorithm="ML-DSA-44")
        cls.pq_server = cls.pq_ca.issue_server("localhost")
        cls.pq_client = cls.pq_ca.issue_client("svc-a")
        cls.pq_trust = CertificateTrust.from_pem(cls.pq_ca.certificate_pem)

    def _handshake(self, server_options=None, client_options=None, *, chain=None, key=None,
                   trust=None):
        server = QuicConnection(chain or self.chain, key or self.key, **(server_options or {}))
        client = QuicClientConnection("localhost", trust or self.trust, **(client_options or {}))
        first = client.start()
        _pump(client, server, first)
        return client, server, first

    def test_the_default_is_hybrid_post_quantum(self):
        client, server, first = self._handshake()
        self.assertTrue(client.handshake_complete and server.handshake_complete)
        self.assertEqual(server.key_exchange_group, GROUP_X25519MLKEM768)
        self.assertTrue(client.post_quantum and server.post_quantum)
        self.assertEqual(server.describe()["key_exchange"], "X25519MLKEM768")
        # The ClientHello no longer fits one datagram; every Initial datagram
        # still meets the minimum size and stays within a safe MTU.
        self.assertGreaterEqual(len(first), 2)
        for datagram in first:
            self.assertGreaterEqual(len(datagram), MIN_INITIAL_DATAGRAM)
            self.assertLessEqual(len(datagram), 1350)

    def test_the_client_hello_offers_pq_and_classical_shares(self):
        message = ClientHandshake("localhost", self.trust).client_hello()
        hello = parse_client_hello(message[4:])
        self.assertEqual([group for group, _share in hello.key_shares], [GROUP_X25519MLKEM768, GROUP_X25519])
        pq_only = parse_client_hello(ClientHandshake("localhost", self.trust, key_exchange="pq").client_hello()[4:])
        self.assertEqual([group for group, _share in pq_only.key_shares], [GROUP_X25519MLKEM768])

    def test_classical_peers_still_connect_under_hybrid(self):
        for server_kx, client_kx in (("hybrid", "classical"), ("classical", "hybrid")):
            with self.subTest(server=server_kx, client=client_kx):
                client, server, _ = self._handshake({"key_exchange": server_kx}, {"key_exchange": client_kx})
                self.assertTrue(client.handshake_complete)
                self.assertEqual(server.key_exchange_group, GROUP_X25519)
                self.assertFalse(server.post_quantum)

    def test_pq_policy_refuses_classical_clients_with_an_alert(self):
        client, server, _ = self._handshake({"key_exchange": "pq"}, {"key_exchange": "classical"})
        self.assertFalse(client.handshake_complete)
        self.assertTrue(server.closed)
        self.assertIn("post-quantum key exchange is required", client.error)

    def test_explicit_groups(self):
        for group in (GROUP_MLKEM1024, GROUP_SECP256R1MLKEM768, GROUP_SECP384R1MLKEM1024):
            with self.subTest(hex(group)):
                client, server, _ = self._handshake({"key_exchange": [group]}, {"key_exchange": [group]})
                self.assertTrue(client.handshake_complete)
                self.assertEqual(server.key_exchange_group, group)

    def test_cipher_suite_choice_reaches_packet_protection(self):
        for suite in (TLS_AES_256_GCM_SHA384, TLS_CHACHA20_POLY1305_SHA256):
            with self.subTest(hex(suite)):
                client, server, _ = self._handshake({"cipher_suites": [suite]})
                self.assertTrue(client.handshake_complete)
                self.assertEqual(client._tls.cipher_suite, suite)
                stream = client.open_bidi_stream()
                received = []
                server.on_stream_data = lambda conn, sid, data, fin: received.append(data)
                client.queue_stream_data(stream, b"ping", fin=True)
                for datagram in client.drain_outbound():
                    server.receive_datagram(datagram)
                self.assertEqual(b"".join(received), b"ping")

    def test_ml_dsa_certificates_and_mutual_tls(self):
        server = QuicConnection(
            self.pq_server.chain_der(), self.pq_server.private_key,
            client_trust=self.pq_trust, require_client_certificate=True, key_exchange="pq",
        )
        client = QuicClientConnection(
            "localhost", self.pq_trust,
            certificate_chain_der=self.pq_client.chain_der(), private_key=self.pq_client.private_key,
            key_exchange="pq",
        )
        _pump(client, server, client.start())
        self.assertTrue(client.handshake_complete and server.handshake_complete, client.error)
        self.assertEqual(client.peer_certificate.algorithm_name, "ML-DSA-44")
        self.assertEqual(server.peer_certificate.common_name, "svc-a")
        self.assertTrue(server.post_quantum)

    def test_ml_dsa_certificates_need_a_pq_root(self):
        client, _server, _ = self._handshake(
            chain=self.pq_server.chain_der(), key=self.pq_server.private_key, trust=self.trust
        )
        self.assertFalse(client.handshake_complete)
        self.assertIn("ML-DSA", client.error)
        other = CertificateTrust.from_pem(PQCertificateAuthority.generate("X", algorithm="ML-DSA-44").certificate_pem)
        client, _server, _ = self._handshake(
            chain=self.pq_server.chain_der(), key=self.pq_server.private_key, trust=other
        )
        self.assertFalse(client.handshake_complete)

    def test_a_large_pq_flight_respects_the_amplification_limit(self):
        ca = PQCertificateAuthority.generate("Big CA", algorithm="ML-DSA-87")
        material = ca.issue_server("localhost")
        server = QuicConnection(material.chain_der(), material.private_key)
        client = QuicClientConnection("localhost", CertificateTrust.from_pem(ca.certificate_pem))
        received = sent = 0
        to_server = client.start()
        for _ in range(30):
            to_client = []
            for datagram in to_server:
                received += len(datagram)
                replies = server.receive_datagram(datagram)
                if not server.handshake_complete:
                    sent += sum(len(r) for r in replies)
                    self.assertLessEqual(sent, 3 * received)
                to_client.extend(replies)
            to_server = []
            for datagram in to_client:
                to_server.extend(client.receive_datagram(datagram))
            if not to_server and not to_client:
                break
        self.assertTrue(client.handshake_complete, client.error)
        self.assertTrue(server.handshake_complete)


class TestOverUdp(unittest.TestCase):
    def setUp(self):
        self.ca = PQCertificateAuthority.generate("UDP PQ CA", algorithm="ML-DSA-44")
        self.client_material = self.ca.issue_client("billing")
        self.app = App()
        self.addCleanup(self.app.close)
        self.app.enable_pq_tls(ca=self.ca, algorithm="ML-DSA-44",
                               client_ca_pem=self.ca.certificate_pem, require_client_cert=True)
        self.tokens = self.app.enable_pq_tokens(algorithm="ML-DSA-44", issuer="udp")

        @self.app.api("/me")
        @self.tokens.protect()
        def me(request):
            return Response.json({"sub": request.token_claims["sub"], "tls": request.tls})

        @self.app.rpc("/sum")
        def total(request, payload):
            return {"sum": sum(payload), "pq": request.tls["post_quantum"]}

        self.server = Http3Server("127.0.0.1", 0, self.app, self.app.tls, key_exchange="pq",
                                  require_address_validation=True)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.assertTrue(self.server.wait_until_serving(5))
        self.addCleanup(self.server.stop)
        self.port = self.server.server_address[1]

    def test_an_app_serves_post_quantum_http3(self):
        client = Http3Client("127.0.0.1", self.port, server_name="localhost", trust=self.ca,
                             client_material=self.client_material, key_exchange="pq", timeout=10)
        self.addCleanup(client.close)
        self.assertEqual(client.request("GET", "/me").status, 401)
        token = self.tokens.issue({"sub": "ada"})
        response = client.request("GET", "/me", headers={"authorization": f"Bearer {token}"})
        body = json.loads(response.body)
        self.assertEqual(body["sub"], "ada")
        self.assertEqual(body["tls"]["key_exchange"], "X25519MLKEM768")
        self.assertTrue(body["tls"]["post_quantum"])
        self.assertEqual(body["tls"]["peer_cert"]["common_name"], "billing")
        self.assertTrue(client.post_quantum)
        self.assertEqual(self.server.retries_sent, 1)

    def test_rpc_over_post_quantum_http3(self):
        with RpcClient(f"https://127.0.0.1:{self.port}", trust=self.ca, server_name="localhost",
                       client_material=self.client_material, key_exchange="pq", timeout=10) as rpc:
            self.assertEqual(rpc.call("/sum", [1, 2, 3]), {"sum": 6, "pq": True})


if __name__ == "__main__":
    unittest.main()


def _openssl_35():
    import ssl

    return tuple(ssl.OPENSSL_VERSION_INFO[:2]) >= (3, 5)


@unittest.skipUnless(_openssl_35(), "needs Python built against OpenSSL 3.5+")
class TestOpenSSLInterop(unittest.TestCase):
    """wsbuilder's TLS client against an independent TLS stack (OpenSSL over TCP).

    The QUIC handshake messages are the TLS 1.3 ones, so a TCP TLS server can
    check the wire format of X25519MLKEM768 and of ML-DSA CertificateVerify:
    our client derives the hybrid secret, decrypts OpenSSL's flight and
    verifies its ML-DSA certificate, signature and Finished.
    """

    def test_hybrid_key_exchange_and_ml_dsa_against_openssl(self):
        import socket
        import ssl

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

        from wsbuilder.quic import tls as qtls
        from wsbuilder.quic.crypto import hkdf_expand_label

        ca = PQCertificateAuthority.generate("Interop CA", algorithm="ML-DSA-44")
        context = ca.issue_server("localhost").ssl_context()
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        def serve():
            conn, _ = listener.accept()
            try:
                context.wrap_socket(conn, server_side=True).close()
            except (OSError, ssl.SSLError):
                conn.close()

        threading.Thread(target=serve, daemon=True).start()

        class TcpClientHandshake(qtls.ClientHandshake):
            def _read_encrypted_extensions(self, body):
                try:
                    super()._read_encrypted_extensions(body)
                except TLSError as exc:  # TCP TLS carries no QUIC transport parameters
                    if "transport parameters" not in str(exc):
                        raise

        handshake = TcpClientHandshake("localhost", CertificateTrust.from_pem(ca.certificate_pem),
                                       alpn_protocols=())
        hello = handshake.client_hello()
        sock = socket.create_connection(listener.getsockname(), timeout=10)
        self.addCleanup(sock.close)
        sock.sendall(b"\x16\x03\x01" + len(hello).to_bytes(2, "big") + hello)
        pending = bytearray()

        def record():
            while len(pending) < 5 or len(pending) < 5 + int.from_bytes(pending[3:5], "big"):
                chunk = sock.recv(65536)
                self.assertTrue(chunk, "OpenSSL closed the connection")
                pending.extend(chunk)
            size = 5 + int.from_bytes(pending[3:5], "big")
            data = bytes(pending[:size])
            del pending[:size]
            return data

        _client_secret, server_secret = handshake.handle_server_hello(record()[5:])
        self.assertEqual(handshake.group, GROUP_X25519MLKEM768)
        aead_name = qtls.CIPHER_SUITE_PARAMETERS[handshake.cipher_suite][0]
        algorithm = qtls.hash_for(handshake.cipher_suite)
        size = 16 if aead_name == "aes-128-gcm" else 32
        key = hkdf_expand_label(server_secret, "key", b"", size, algorithm)
        iv = hkdf_expand_label(server_secret, "iv", b"", 12, algorithm)
        aead = ChaCha20Poly1305(key) if aead_name.startswith("chacha") else AESGCM(key)
        flight, sequence, result = b"", 0, None
        while result is None:
            data = record()
            if data[0] == 0x14:  # middlebox-compatibility ChangeCipherSpec
                continue
            nonce = bytes(a ^ b for a, b in zip(iv, sequence.to_bytes(12, "big")))
            sequence += 1
            flight += aead.decrypt(nonce, data[5:], data[:5]).rstrip(b"\x00")[:-1]
            result = handshake.handle_server_flight(flight)
        self.assertEqual(handshake.peer_certificate.algorithm_name, "ML-DSA-44")

    def test_an_app_serves_ml_dsa_over_tcp_tls(self):
        from wsbuilder import HTTPServer

        ca = PQCertificateAuthority.generate("TCP PQ CA", algorithm="ML-DSA-44")
        client_material = ca.issue_client("billing")
        app = App()
        self.addCleanup(app.close)
        app.enable_pq_tls(ca=ca, algorithm="ML-DSA-44", client_ca_pem=ca.certificate_pem,
                          require_client_cert=True)

        @app.rpc("/sum")
        def total(request, payload):
            return {"sum": sum(payload), "version": request.tls["version"],
                    "client": bool(request.tls["peer_cert"])}

        server = HTTPServer("127.0.0.1", 0, app, ssl_context=app.tls)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.assertTrue(server.wait_until_serving(5))
        self.addCleanup(server.stop)
        port = server.server_address[1]
        with RpcClient(f"https://127.0.0.1:{port}", transport="http1", trust=ca,
                       client_material=client_material, server_name="localhost",
                       key_exchange="pq", timeout=10) as rpc:
            self.assertEqual(rpc.call("/sum", [4, 5]), {"sum": 9, "version": "TLSv1.3", "client": True})
