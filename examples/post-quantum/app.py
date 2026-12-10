"""A post-quantum service with wsbuilder: run it, then call it with client.py.

* HTTP/3 with the hybrid X25519MLKEM768 key exchange, required (``"pq"``)
* an ML-DSA certificate for the server and mutual TLS for clients
* ML-DSA signed bearer tokens on the API
* application data sealed with X25519 + ML-KEM-768

Everything post-quantum is wsbuilder's own code (``wsbuilder.pqc``). The
first run writes ``pki/`` (the CA, the server and a client identity) and
reuses it afterwards.
"""

import os
import pathlib

from wsbuilder import App, Response, pqc
from wsbuilder.http3_server import Http3Server
from wsbuilder.pqc.x509 import PQCertificateAuthority

HERE = pathlib.Path(__file__).resolve().parent
PKI = HERE / "pki"


def load_or_create_ca():
    cert, key = PKI / "ca.crt", PKI / "ca.key"
    if cert.exists() and key.exists():
        return PQCertificateAuthority.from_pem(cert.read_bytes(), key.read_bytes())
    PKI.mkdir(exist_ok=True)
    ca = PQCertificateAuthority.generate("wsbuilder example PQ CA")
    cert.write_bytes(ca.certificate_pem)
    fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(ca.private_key_pem())
    ca.issue_client("example-client").write(PKI, "client")
    return ca


ca = load_or_create_ca()
app = App()
app.enable_pq_tls(ca=ca, common_name="localhost", client_ca_pem=ca.certificate_pem,
                  require_client_cert=True)
tokens = app.enable_pq_tokens(os.environ.get("EXAMPLE_TOKEN_KEY"), issuer="example")
vault_key = pqc.generate_kem_key()
vault = {}


@app.api("/login", methods=("POST",))
def login(request):
    peer = (request.tls.get("peer_cert") or {}).get("common_name", "anonymous")
    return Response.json({"token": tokens.issue({"sub": peer}, ttl=600)})


@app.api("/secret", methods=("POST",))
@tokens.protect()
def store_secret(request):
    owner = request.token_claims["sub"]
    vault[owner] = pqc.seal(vault_key.public_key(), request.body, aad=owner.encode())
    return Response.json({"stored": len(vault[owner]), "key_exchange": request.tls["key_exchange"]})


@app.api("/secret")
@tokens.protect()
def read_secret(request):
    owner = request.token_claims["sub"]
    if owner not in vault:
        return Response.json({"error": "nothing stored"}, status=404)
    plain = pqc.open_sealed(vault_key, vault[owner], aad=owner.encode())
    return Response.json({"secret": plain.decode("utf-8"), "post_quantum": request.tls["post_quantum"]})


if __name__ == "__main__":
    server = Http3Server("127.0.0.1", 8443, app, app.tls, key_exchange="pq")
    print("post-quantum HTTP/3 on udp://127.0.0.1:8443 (run client.py)")
    server.serve_forever()
