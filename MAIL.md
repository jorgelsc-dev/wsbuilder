# Correo con wsbuilder

`wsbuilder::mail` proporciona una base SMTP sin dependencias externas:

- recepción local y submission autenticado;
- `AUTH PLAIN` y `AUTH LOGIN`;
- STARTTLS y SMTPS mediante `TlsServerConfig`;
- límites de tamaño, líneas, destinatarios y conexiones;
- rechazo de open relay y usuarios desconocidos;
- usuarios persistentes con sal y verificador iterado;
- entrega atómica de copias `.eml` en buzones persistentes.

## Ejemplo mínimo

```rust,no_run
use wsbuilder::{MailServer, MailServerConfig, MailStore};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = MailStore::open("var/mail")?;
    store.add_user("alice@example.com", "cambia-esta-clave")?;

    let config = MailServerConfig::new("mail.example.com", "example.com")?;
    // Para Internet: configura `config.tls` y deja `allow_insecure_auth=false`.
    let server = MailServer::bind(store, "0.0.0.0:25", config)?;
    server.start()?;
    std::thread::park();
    Ok(())
}
```

El servidor solo entrega a usuarios locales. Para submission se debe usar una
instancia separada en el puerto 587 con `require_auth=true` y TLS obligatorio.
No se debe habilitar `allow_insecure_auth` fuera de loopback o de una red de
confianza.

## DNS y operación

El DNS público debe contener, como mínimo, `MX` hacia el host de correo, `A` o
`AAAA` para ese host, `PTR` inverso configurado por el proveedor de la IP, SPF,
DKIM y DMARC. El modulo SMTP no implementa IMAP/POP3, firma DKIM, antispam,
listas de reputación, reintentos de entrega externa ni políticas de backup; esos
son componentes necesarios para un servicio de correo de Internet completo.
