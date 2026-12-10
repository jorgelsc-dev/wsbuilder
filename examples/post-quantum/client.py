"""Call app.py over post-quantum HTTP/3 with the client identity it created."""

import json
import pathlib

from wsbuilder import Http3Client
from wsbuilder.pqc.x509 import PQTLSMaterial

PKI = pathlib.Path(__file__).resolve().parent / "pki"
identity = PQTLSMaterial((PKI / "client.crt").read_bytes(), (PKI / "client.key").read_bytes())

with Http3Client("127.0.0.1", 8443, server_name="localhost", ca_pem=(PKI / "ca.crt").read_bytes(),
                 client_material=identity, key_exchange="pq") as client:
    token = json.loads(client.request("POST", "/login").body)["token"]
    auth = {"authorization": f"Bearer {token}"}
    print(json.loads(client.request("POST", "/secret", headers=auth, body=b"hola cuantico").body))
    print(json.loads(client.request("GET", "/secret", headers=auth).body))
    print("post-quantum connection:", client.post_quantum)
