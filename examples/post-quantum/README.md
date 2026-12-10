# Servicio postcuantico

Ejemplo de [criptografia postcuantica](https://wsbuilder.jorgelsc.dev/post-quantum/)
con wsbuilder:

- HTTP/3 que exige X25519MLKEM768 (`key_exchange="pq"`).
- Certificados ML-DSA para el servidor y mTLS para el cliente.
- Tokens bearer firmados con ML-DSA.
- Datos guardados con `pqc.seal()` (X25519 + ML-KEM-768).

```bash
python -m pip install "wsbuilder[tls]"
python app.py          # en una terminal
python client.py       # en otra
```

La primera ejecucion crea `pki/` con la CA, el certificado del servidor y una
identidad de cliente. No la publiques: contiene claves privadas.
