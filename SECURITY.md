# Política de seguridad

## Versiones soportadas

wsbuilder está en la serie 0.x. Solo la última versión publicada recibe
correcciones de seguridad.

| Versión | Soportada |
| --- | --- |
| 0.1.x (última) | Sí |
| < 0.1 | No |

Las correcciones se publican como una nueva versión de parche (0.1.y) y se
anuncian en las [notas de la versión](https://github.com/jorgelsc-dev/wsbuilder/releases) y, cuando
proceda, en un aviso de seguridad de GitHub (GHSA).

## Criptografía propia y sin auditar

Toda la criptografía de wsbuilder está escrita desde cero en este repositorio,
sin dependencias: SHA-1/SHA-2/SHA-3, HMAC, HKDF, AES-GCM, ChaCha20-Poly1305,
P-256/P-384, X25519, Ed25519, RSA, ML-KEM (FIPS 203), ML-DSA (FIPS 204), ASN.1,
X.509 y TLS 1.3.

**Ninguna de estas implementaciones ha sido auditada por terceros.** Se prueban
contra los vectores publicados (NIST ACVP, RFC), contra los ~13.000 casos de
[Wycheproof](https://github.com/C2SP/wycheproof) en cada PR
(`tests/wycheproof.rs`: AEAD, HMAC, HKDF, X25519, Ed25519, ECDSA, ECDH, RSA,
ML-KEM y ML-DSA), con pruebas de propiedades (`tests/crypto_props.rs`) y con
pruebas de integración, pero eso no sustituye a una auditoría independiente: no hay garantías de tiempo
constante en todas las plataformas ni de resistencia a canales laterales. Si tu
caso de uso exige criptografía certificada o auditada, termina TLS en un
componente auditado delante de wsbuilder.

## Cómo reportar una vulnerabilidad

**No abras un issue público, ni una discusión, ni un PR con los detalles.**

Usa el reporte privado de vulnerabilidades de GitHub:

1. Ve a la pestaña [Security](https://github.com/jorgelsc-dev/wsbuilder/security)
   del repositorio.
2. Pulsa **Report a vulnerability** (o entra directamente en
   <https://github.com/jorgelsc-dev/wsbuilder/security/advisories/new>).
3. Describe el problema: versión o commit, componente afectado, impacto,
   pasos para reproducirlo y, si lo tienes, una prueba de concepto mínima.

El reporte solo lo ven el mantenedor (@jorgelsc-dev) y quien lo envía. Desde
ahí se coordina la corrección y, si corresponde, se solicita un CVE.

## Plazos de respuesta

| Etapa | Plazo objetivo |
| --- | --- |
| Acuse de recibo | 5 días hábiles |
| Evaluación inicial (confirmación y gravedad) | 14 días |
| Corrección publicada para gravedad crítica o alta | 30 días |
| Corrección publicada para gravedad media o baja | 90 días |
| Divulgación pública | al publicar la corrección, o a los 90 días si se acuerda |

Son objetivos de un proyecto mantenido por una persona, no un SLA. Si un plazo
no se puede cumplir, se te avisará en el propio reporte.

## Alcance

Dentro del alcance (código de este repositorio):

- **TLS 1.3 y PKI**: handshakes de servidor y cliente, verificación de
  certificados y cadenas, mTLS, X.509/ASN.1/PEM, emisión y rotación.
- **Criptografía poscuántica**: ML-KEM, ML-DSA, grupos híbridos de TLS, claves
  WSPQ, `seal`/`open_sealed` y tokens `wspq1`.
- **Primitivas criptográficas**: hash, MAC, KDF, AEAD, curvas elípticas, RSA,
  generación de números aleatorios.
- **Parsers HTTP**: HTTP/1.x (incluido chunked, trailers y 100-continue),
  HTTP/2 y HPACK, HTTP/3, QPACK y QUIC; límites y agotamiento de recursos.
- **WebSocket**: handshake, comprobación de origen, marcos y límites.
- **Proxy inverso (ProxyI)**: enrutado, normalización de rutas, cabeceras,
  streaming y acceso a su dashboard.
- **DNS y mDNS**: parser de mensajes, reenvío a upstreams, amplificación y
  envenenamiento.
- Seguridad de la app: ACL, rate limit, cookies de afinidad firmadas,
  `EndpointGuard`, ORM (inyección SQL) y descargas de modelos.

Fuera del alcance:

- Vulnerabilidades de la libc, de `libsqlite3` o del sistema operativo.
- Configuraciones inseguras elegidas a propósito (por ejemplo, exponer el
  dashboard o las métricas a Internet desactivando sus protecciones).
- Los ejemplos de `examples/` y la app de demostración, salvo que el fallo
  esté en la librería.
- Denegaciones de servicio que requieren un volumen de tráfico desproporcionado
  frente a los límites configurados.

## Agradecimientos

Si quieres, se te citará en el aviso de seguridad y en las notas de la versión.
