# Criptografia postcuantica

`wsbuilder.pqc` protege las aplicaciones frente a un ordenador cuantico. Todo
esta escrito en wsbuilder, en Python puro sobre la biblioteca estandar
(`hashlib` aporta SHA-3 y SHAKE): no hay dependencias nuevas.

Un ordenador cuantico suficientemente grande romperia RSA, ECDSA, Ed25519,
X25519 y ECDH. El riesgo existe ya hoy: alguien puede grabar el trafico cifrado
ahora y descifrarlo cuando tenga ese ordenador ("harvest now, decrypt later").
Por eso lo primero que protege wsbuilder es el **acuerdo de claves**, y lo hace
por defecto.

## Que se usa y donde

| Capa | Algoritmo | Por defecto |
|---|---|---|
| HTTP/3, RPC por HTTP/3, WebSocket por HTTP/3 | X25519MLKEM768 (hibrido) | Si |
| TLS sobre TCP (HTTP/1.1, HTTP/2, RPC `http1`) | X25519MLKEM768 a traves de OpenSSL 3.5+ | Si, si OpenSSL es 3.5+ |
| Certificados y mTLS | ML-DSA-44/65/87 | Opcional (`app.enable_pq_tls()`) |
| Cifrado de datos en la aplicacion | X25519 + ML-KEM-768 + ChaCha20-Poly1305 | `pqc.seal()` |
| Firmas y tokens de autenticacion | ML-DSA | `pqc.sign()`, `app.enable_pq_tokens()` |

Las primitivas son los estandares del NIST:

- **ML-KEM** (FIPS 203): encapsulacion de claves, niveles 512, 768 y 1024.
- **ML-DSA** (FIPS 204): firmas digitales, niveles 44, 65 y 87.

Ademas incluye X25519 (RFC 7748), ChaCha20-Poly1305 (RFC 8439) y HKDF
(RFC 5869), tambien propios, para los esquemas hibridos.

!!! note "Por que hibrido"
    Los grupos hibridos combinan ML-KEM con X25519 (o con una curva NIST). Un
    atacante tiene que romper **los dos** algoritmos para obtener el secreto.
    Asi, si algun dia se encontrara un fallo en ML-KEM, la conexion seguiria
    protegida como hoy.

## HTTP/3 y RPC: postcuantico sin hacer nada

El handshake TLS 1.3 de QUIC es codigo propio de wsbuilder. Desde esta version
ofrece X25519MLKEM768 en primer lugar y lo negocia siempre que el otro extremo
lo soporte (los navegadores actuales lo soportan):

```python
from wsbuilder import App, Http3Client
from wsbuilder.http3_server import Http3Server

app = App()
app.enable_tls()                            # certificado clasico de desarrollo
server = Http3Server("0.0.0.0", 8443, app, app.tls)

with Http3Client("127.0.0.1", 8443, server_name="localhost", trust=app.tls.ca) as client:
    client.request("GET", "/")
    print(client.post_quantum)              # True: X25519MLKEM768
```

Cada peticion HTTP/3 indica en `request.tls` que se negocio:

```python
@app.api("/estado")
def estado(request):
    return {
        "key_exchange": request.tls["key_exchange"],   # "X25519MLKEM768"
        "post_quantum": request.tls["post_quantum"],   # True
    }
```

### Politica de intercambio de claves

`key_exchange` acepta tres politicas en `Http3Server`, `Http3Client`,
`RpcClient`, `QuicConnection` y `CertificateManager`:

| Politica | Comportamiento |
|---|---|
| `"hybrid"` (defecto) | Prefiere grupos postcuanticos y sigue aceptando clientes clasicos. |
| `"pq"` | Solo grupos con ML-KEM. Un extremo sin ML-KEM se rechaza con una alerta TLS. |
| `"classical"` | Sin ML-KEM (para depurar o comparar). |

```python
server = Http3Server("0.0.0.0", 8443, app, app.tls, key_exchange="pq")
rpc = RpcClient("https://users.internal:8443", trust=ca, key_exchange="pq")
```

Tambien admite una lista explicita de grupos:

```python
from wsbuilder.quic.tls import GROUP_MLKEM1024, GROUP_SECP384R1MLKEM1024

Http3Server(..., key_exchange=[GROUP_SECP384R1MLKEM1024, GROUP_MLKEM1024])
```

Grupos disponibles, por orden de preferencia: `X25519MLKEM768`,
`SecP256r1MLKEM768`, `SecP384r1MLKEM1024`, `MLKEM1024`, `MLKEM768` y los
clasicos `X25519` y `secp256r1`.

### Cifrado simetrico

El cifrado simetrico no necesita cambiar: una clave de 256 bits conserva 128
bits de seguridad frente al algoritmo de Grover. Para usar solo AES-256-GCM,
como pide el perfil CNSA 2.0:

```python
from wsbuilder.quic.tls import CNSA2_CIPHER_SUITES

Http3Server(..., cipher_suites=CNSA2_CIPHER_SUITES)
```

## Certificados ML-DSA (PKI postcuantica)

`wsbuilder.pqc.x509` crea una autoridad de certificacion ML-DSA y emite
certificados para servidores y clientes (mTLS). El DER, el X.509, el PKCS#8 y
la validacion de cadenas son codigo propio. Los ficheros siguen el perfil del
IETF, asi que otras herramientas con ML-DSA (OpenSSL 3.5+) los leen.

```python
from wsbuilder.pqc.x509 import PQCertificateAuthority

ca = PQCertificateAuthority.generate("CA interna PQ")          # ML-DSA-65
servidor = ca.issue_server("users.internal", dns_names=["users.internal"])
cliente = ca.issue_client("billing")

servidor.write("/etc/users", "server")                         # server.crt, server.key (0600)
open("ca.pem", "wb").write(ca.certificate_pem)
```

En una aplicacion, `app.enable_pq_tls()` hace lo mismo en una linea:

```python
app = App()
tls = app.enable_pq_tls(
    ca=ca,
    common_name="users.internal",
    client_ca_pem=ca.certificate_pem,      # mTLS: exige certificado de cliente
    require_client_cert=True,
)

# HTTP/3 (handshake propio de wsbuilder):
server = Http3Server("0.0.0.0", 8443, app, app.tls, key_exchange="pq")

# TCP, HTTP/1.1 y HTTP/2 (requiere Python con OpenSSL 3.5+):
app.run("0.0.0.0", 8444, ssl_context=app.tls)
```

El cliente presenta su certificado ML-DSA igual que uno clasico:

```python
with RpcClient("https://users.internal:8443", trust=ca, client_material=cliente,
               key_exchange="pq") as users:
    users.call("/users.get", {"id": 7})
```

Con esa configuracion la conexion es postcuantica de extremo a extremo:
X25519MLKEM768 para las claves, ML-DSA para autenticar a los dos lados y
AES-GCM o ChaCha20-Poly1305 para los datos.

!!! warning "Certificados publicos"
    Las autoridades publicas y los navegadores todavia no emiten ni aceptan
    certificados ML-DSA. Usalos en redes internas y entre servicios. Hacia
    navegadores, usa un certificado clasico: el intercambio de claves sigue
    siendo postcuantico (X25519MLKEM768).

## Cifrar datos en la aplicacion

`pqc.seal()` cifra para quien tenga la clave privada: secretos de
configuracion, campos de la base de datos o mensajes entre servicios. Combina
X25519 y ML-KEM-768 y cifra con ChaCha20-Poly1305:

```python
from wsbuilder import pqc

privada = pqc.generate_kem_key()           # "X25519-ML-KEM-768"
publica = privada.public_key()

blob = pqc.seal(publica, b"numero de tarjeta", aad=b"user:42")
pqc.open_sealed(privada, blob, aad=b"user:42")     # b"numero de tarjeta"
```

`aad` se autentica pero no se cifra. Sirve para atar el texto cifrado a su
contexto, de modo que no se pueda copiar a otro registro.

Las claves se guardan como texto, por ejemplo en una variable de entorno:

```python
texto = privada.to_text()                  # -----BEGIN WSBUILDER PQ PRIVATE KEY-----
privada = pqc.load_private_key(os.environ["APP_PQ_KEY"])
```

Algoritmos: `"X25519-ML-KEM-768"` (defecto), `"X25519-ML-KEM-1024"`,
`"ML-KEM-768"` y `"ML-KEM-1024"`.

## Firmas

```python
clave = pqc.generate_signing_key()         # ML-DSA-65
firma = pqc.sign(clave, b"documento", context=b"contratos")
pqc.verify(clave.public_key(), b"documento", firma, context=b"contratos")   # True
```

`context` ata la firma a un uso: una firma hecha para `"contratos"` no
verifica en otro contexto.

## Tokens de autenticacion postcuanticos

`app.enable_pq_tokens()` emite tokens bearer firmados con ML-DSA, parecidos a
un JWT pero imposibles de falsificar con un ordenador cuantico:

```python
from wsbuilder import App, Response

app = App()
tokens = app.enable_pq_tokens(os.environ.get("APP_TOKEN_KEY"), issuer="auth.internal")

@app.api("/login", methods=("POST",))
def login(request):
    # ... comprobar credenciales ...
    return Response.json({"token": tokens.issue({"sub": "ada", "role": "admin"}, ttl=3600)})

@app.api("/admin")
@tokens.protect(require=lambda claims: claims.get("role") == "admin")
def admin(request):
    return {"hola": request.token_claims["sub"]}
```

- Sin token o con un token invalido responde `401`; si `require` devuelve
  `False`, `403`.
- Se comprueban `exp`, `nbf`, `iss` y `aud`.
- Un servicio que solo verifica recibe solo claves publicas
  (`TokenAuthority(public_keys=[...])`), asi que no puede emitir tokens.
- Rotacion: pasa varias claves publicas; el `kid` del token elige la correcta.

!!! note "Tamano"
    Una firma ML-DSA-65 ocupa 3309 bytes y un token unos 4,5 KB. Si el tamano
    importa, usa `algorithm="ML-DSA-44"` (unos 3,3 KB).

## Diagnostico

```python
from wsbuilder import pqc
pqc.status()
```

Devuelve que protege cada capa: los grupos de HTTP/3, si el OpenSSL de TCP
ofrece X25519MLKEM768 y los algoritmos disponibles.

## Rendimiento y limites

Valores aproximados en Python puro:

| Operacion | Tiempo |
|---|---|
| ML-KEM-768 generar / encapsular / desencapsular | ~5 ms |
| ML-DSA-65 firmar | ~50-120 ms |
| ML-DSA-65 verificar | ~8 ms |
| Handshake HTTP/3 X25519MLKEM768 + ML-DSA-65 mTLS | ~0,2 s |

- El handshake postcuantico solo se paga al abrir la conexion: HTTP/3 y RPC la
  reutilizan para todas las llamadas.
- La aritmetica de Python no es de tiempo constante. Para un servicio de red
  esto es aceptable, pero no ejecutes firmas en una maquina compartida donde
  un atacante pueda medir tiempos operacion a operacion.
- `HelloRetryRequest` no esta implementado. El cliente de wsbuilder envia dos
  key shares (X25519MLKEM768 y X25519) para no necesitarlo.
- En TCP con Python 3.11-3.14 no se pueden elegir los grupos. `"pq"` fuerza
  TLS 1.3, pero no puede impedir que un cliente clasico negocie X25519. Para
  exigir postcuantico, usa HTTP/3.
