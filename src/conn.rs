//! Conexion aceptada por el servidor: TCP en claro, TLS 1.3 o un stream HTTP/3.
//!
//! Expone lo que el servidor necesita de un socket (timeouts, cierre,
//! clonado para escribir desde otro hilo) con la misma forma en ambos casos.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use crate::tls::{TlsInfo, TlsStream};

pub enum Conn {
    Tcp(TcpStream),
    Tls(TlsStream),
    /// Stream de una peticion HTTP/3 (WebSocket sobre HTTP/3, RFC 9220).
    H3(crate::http3_server::Http3WebSocketStream),
}

impl Conn {
    pub fn try_clone(&self) -> io::Result<Conn> {
        Ok(match self {
            Conn::Tcp(s) => Conn::Tcp(s.try_clone()?),
            Conn::Tls(s) => Conn::Tls(s.try_clone()?),
            Conn::H3(s) => Conn::H3(s.clone()),
        })
    }

    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match self {
            Conn::Tcp(s) => s.set_read_timeout(t),
            Conn::Tls(s) => s.set_read_timeout(t),
            Conn::H3(s) => {
                s.set_read_timeout(t);
                Ok(())
            }
        }
    }

    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match self {
            Conn::Tcp(s) => s.set_write_timeout(t),
            Conn::Tls(s) => s.set_write_timeout(t),
            Conn::H3(_) => Ok(()),
        }
    }

    pub fn set_nodelay(&self, v: bool) -> io::Result<()> {
        match self {
            Conn::Tcp(s) => s.set_nodelay(v),
            Conn::Tls(s) => s.set_nodelay(v),
            Conn::H3(_) => Ok(()),
        }
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        match self {
            Conn::Tcp(s) => s.peer_addr(),
            Conn::Tls(s) => s.peer_addr(),
            Conn::H3(s) => Ok(s.peer_addr()),
        }
    }

    /// En TLS envia close_notify antes de cerrar la escritura.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            Conn::Tcp(s) => s.shutdown(how),
            Conn::Tls(s) => s.shutdown(how),
            Conn::H3(s) => {
                s.close();
                Ok(())
            }
        }
    }

    pub fn tls_info(&self) -> Option<Arc<TlsInfo>> {
        match self {
            Conn::Tcp(_) => None,
            Conn::Tls(s) => Some(Arc::clone(s.info())),
            Conn::H3(s) => s.tls_info(),
        }
    }

    pub fn is_tls(&self) -> bool {
        matches!(self, Conn::Tls(_) | Conn::H3(_))
    }
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Conn::Tcp(s) => s.read(buf),
            Conn::Tls(s) => s.read(buf),
            Conn::H3(s) => s.read_into(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&*self).write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        (&*self).write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&*self).flush()
    }
}

/// Escribir solo necesita `&Conn`: TLS sella con su propio cerrojo.
impl Write for &Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match *self {
            Conn::Tcp(s) => (&*s).write(buf),
            Conn::Tls(s) => {
                s.write_shared(buf)?;
                Ok(buf.len())
            }
            Conn::H3(s) => {
                s.write_all_data(buf)?;
                Ok(buf.len())
            }
        }
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        match *self {
            Conn::Tcp(s) => (&*s).write_all(buf),
            Conn::Tls(s) => s.write_shared(buf),
            Conn::H3(s) => s.write_all_data(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match *self {
            Conn::Tcp(s) => (&*s).flush(),
            Conn::Tls(_) | Conn::H3(_) => Ok(()),
        }
    }
}
