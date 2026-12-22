//! Una conexion QUIC: datagramas entran, datagramas salen (RFC 9000, RFC 9001).
//!
//! El cifrado va en tres niveles, cada uno con sus claves y su espacio de
//! numeros de paquete: Initial, Handshake y 1-RTT. Los streams se reensamblan
//! aqui y no en HTTP/3 porque el orden es una garantia del transporte.
//!
//! La misma estructura sirve de servidor y de cliente: solo cambia que
//! secreto protege cada
//! sentido, quien habla primero, que ids de stream son propios y que mitad
//! del handshake TLS corre. El handshake es el de [`crate::tls`].
//!
//! Hilos: la conexion pertenece al hilo que posee el socket UDP. Otros hilos
//! (handlers, WebSocket, respuestas en streaming) solo usan un [`QuicSender`]
//! para encolar bytes; [`QuicConnection::drain_outbound`] los empaqueta.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::address::{AmplificationLimit, PathValidator};
use super::crypto::{
    apply_header_protection, decode_packet_number, initial_secrets, remove_header_protection, retry_integrity_tag,
    PacketKeys, AEAD_TAG_SIZE, VERSION_1,
};
use super::frames::{
    pad_to, parse_frames, serialize_frames, AckFrame, Frame, CRYPTO_BUFFER_EXCEEDED, FLOW_CONTROL_ERROR,
    FRAME_ENCODING_ERROR, STREAM_LIMIT_ERROR, TRANSPORT_PARAMETER_ERROR,
};
use super::packet::{
    build_long_header, build_short_header, is_long_header, new_connection_id, parse_long_header, LongHeader,
    MIN_INITIAL_DATAGRAM, PACKET_HANDSHAKE, PACKET_INITIAL, PACKET_RETRY,
};
use super::recovery::{LossRecovery, SentPacket};
use super::varint::{decode_varint, encode_varint};
use super::{now, Level, QuicError, QuicResult};
use crate::json::Json;
use crate::tls::{
    ClientHandshake, ClientStep, NamedGroup, ServerFlight, ServerHandshake, TlsClientConfig, TlsError, TlsInfo,
    TlsServerConfig, ALERT_INTERNAL_ERROR, ALERT_MISSING_EXTENSION, ALERT_NO_APPLICATION_PROTOCOL,
};

pub const MAX_DATAGRAM_SIZE: usize = 1350;
/// Mayor carga de stream en un frame, dejando sitio a la cabecera.
pub const STREAM_CHUNK_SIZE: usize = 1000;
/// Mayor carga de un paquete Initial o Handshake. Los handshakes poscuanticos
/// son grandes (una clave ML-KEM ocupa 1,2 KB, un certificado ML-DSA varios),
/// asi que sus datos CRYPTO se cortan para caber en datagramas de ~1200.
pub const LONG_PACKET_PAYLOAD: usize = 1100;
/// Mayor carga de un paquete 1-RTT (cabecera corta).
pub const SHORT_PACKET_PAYLOAD: usize = 1250;
/// Datagramas retenidos por el limite antiamplificacion.
pub const MAX_AMPLIFICATION_BACKLOG: usize = 64;
/// Ventanas de recepcion anunciadas y repuestas al entregar (RFC 9000 s. 4).
pub const STREAM_RECEIVE_WINDOW: u64 = 262_144;
pub const CONNECTION_RECEIVE_WINDOW: u64 = 1_048_576;
/// Streams que el par puede abrir de cada tipo.
pub const MAX_PEER_STREAMS: u64 = 100;
/// Bytes CRYPTO aceptados por nivel antes de rechazar el handshake.
pub const MAX_CRYPTO_BUFFER: u64 = 65_536;
/// Lo que un paquete 1-RTT anade alrededor de sus datos de stream.
pub const PACKET_OVERHEAD_ESTIMATE: usize = 64;
/// Paquetes 1-RTT retenidos mientras termina el handshake (RFC 9001 5.7).
pub const MAX_EARLY_SHORT_PACKETS: usize = 16;
pub const IDLE_TIMEOUT_MS: u64 = 30_000;
/// Numeros de paquete pendientes de reconocer por nivel.
const MAX_PENDING_ACKS: usize = 1024;

// Identificadores de parametros de transporte (RFC 9000 seccion 18.2).
pub const TP_ORIGINAL_DESTINATION_CONNECTION_ID: u64 = 0x00;
pub const TP_MAX_IDLE_TIMEOUT: u64 = 0x01;
pub const TP_MAX_UDP_PAYLOAD_SIZE: u64 = 0x03;
pub const TP_INITIAL_MAX_DATA: u64 = 0x04;
pub const TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL: u64 = 0x05;
pub const TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE: u64 = 0x06;
pub const TP_INITIAL_MAX_STREAM_DATA_UNI: u64 = 0x07;
pub const TP_INITIAL_MAX_STREAMS_BIDI: u64 = 0x08;
pub const TP_INITIAL_MAX_STREAMS_UNI: u64 = 0x09;
pub const TP_INITIAL_SOURCE_CONNECTION_ID: u64 = 0x0f;
pub const TP_RETRY_SOURCE_CONNECTION_ID: u64 = 0x10;

pub type TransportParameters = BTreeMap<u64, Vec<u8>>;

pub fn encode_transport_parameters(values: &TransportParameters) -> Vec<u8> {
    let mut out = Vec::new();
    for (key, value) in values {
        encode_varint(*key, &mut out);
        encode_varint(value.len() as u64, &mut out);
        out.extend_from_slice(value);
    }
    out
}

pub fn decode_transport_parameters(data: &[u8]) -> QuicResult<TransportParameters> {
    let mut offset = 0;
    let mut values = TransportParameters::new();
    while offset < data.len() {
        let (key, o) = decode_varint(data, offset)?;
        let (value, o) = super::varint::decode_varint_prefixed_bytes(data, o)?;
        if values.insert(key, value.to_vec()).is_some() {
            return Err(QuicError::new(format!("duplicate transport parameter 0x{key:x}")));
        }
        offset = o;
    }
    Ok(values)
}

fn tp_int(value: u64) -> Vec<u8> {
    super::varint::varint(value)
}

// ------------------------------------------------------------ StreamBuffer

/// Reensambla un sentido de un stream a partir de trozos con offset.
///
/// Con `retain = false` los bytes entregados solo se cuentan: el llamante los
/// consume del valor que devuelve `add`.
#[derive(Debug, Clone)]
pub struct StreamBuffer {
    pub retain: bool,
    pub data: Vec<u8>,
    /// Bytes contiguos entregados hasta ahora.
    pub received: u64,
    /// Uno mas que el mayor byte enviado por el par.
    pub highest: u64,
    /// Limite de recepcion anunciado para este stream.
    pub limit: u64,
    pending: BTreeMap<u64, Vec<u8>>,
    pending_bytes: usize,
    pub final_size: Option<u64>,
    /// El fin del stream ya se entrego al nivel superior.
    pub fin_delivered: bool,
}

impl StreamBuffer {
    pub fn new(retain: bool, limit: u64) -> StreamBuffer {
        StreamBuffer {
            retain,
            data: Vec::new(),
            received: 0,
            highest: 0,
            limit,
            pending: BTreeMap::new(),
            pending_bytes: 0,
            final_size: None,
            fin_delivered: false,
        }
    }

    pub fn complete(&self) -> bool {
        self.final_size.is_some_and(|f| self.received >= f)
    }

    /// Devuelve los bytes que acaban de quedar contiguos (pueden ser 0).
    pub fn add(&mut self, offset: u64, payload: &[u8], fin: bool) -> Vec<u8> {
        let end = offset + payload.len() as u64;
        self.highest = self.highest.max(end);
        if fin {
            self.final_size = Some(end);
        }
        if offset > self.received {
            // Llego antes de tiempo: se guarda hasta que se llene el hueco.
            // Trozos solapados no pueden inflar la memoria por encima de dos
            // ventanas; lo que exceda se descarta y el par lo reenviara.
            let previous = self.pending.get(&offset).map_or(0, Vec::len);
            if self.pending_bytes + payload.len() - previous > 2 * self.limit.max(MAX_CRYPTO_BUFFER) as usize {
                return Vec::new();
            }
            self.pending_bytes = self.pending_bytes + payload.len() - previous;
            self.pending.insert(offset, payload.to_vec());
            return Vec::new();
        }
        let start = (self.received - offset) as usize;
        let mut grew = if start < payload.len() {
            payload[start..].to_vec()
        } else {
            Vec::new()
        };
        self.received += grew.len() as u64;
        while let Some((&held, _)) = self.pending.first_key_value() {
            if held > self.received {
                break;
            }
            let queued = self.pending.remove(&held).expect("present");
            self.pending_bytes -= queued.len();
            let skip = (self.received - held) as usize;
            if skip < queued.len() {
                grew.extend_from_slice(&queued[skip..]);
                self.received += (queued.len() - skip) as u64;
            }
        }
        if self.retain {
            self.data.extend_from_slice(&grew);
        }
        grew
    }
}

// --------------------------------------------------------------- Outbound

enum OutItem {
    Data { stream: u64, piece: Vec<u8>, fin: bool },
    Reset { stream: u64, code: u64 },
}

#[derive(Default)]
struct OutState {
    queue: VecDeque<OutItem>,
    queued_bytes: HashMap<u64, usize>,
}

type Notify = Arc<dyn Fn() + Send + Sync>;

struct Outbound {
    state: Mutex<OutState>,
    room: Condvar,
    closed: AtomicBool,
    notify: Mutex<Option<Notify>>,
}

/// Extremo clonable para encolar bytes de stream desde cualquier hilo.
#[derive(Clone)]
pub struct QuicSender(Arc<Outbound>);

impl QuicSender {
    fn lock(&self) -> std::sync::MutexGuard<'_, OutState> {
        self.0.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn notify(&self) {
        let callback = self.0.notify.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(f) = callback {
            f();
        }
    }

    /// Llamado (desde el hilo productor) cada vez que se encolan bytes, para
    /// que el hilo del socket los envie sin esperar a su siguiente sondeo.
    pub fn set_on_outbound(&self, f: Option<Notify>) {
        *self.0.notify.lock().unwrap_or_else(|p| p.into_inner()) = f;
    }

    /// Encola bytes; cada stream conserva su offset de envio.
    pub fn queue_stream_data(&self, stream_id: u64, payload: &[u8], fin: bool) {
        {
            let mut st = self.lock();
            if payload.is_empty() {
                st.queue.push_back(OutItem::Data {
                    stream: stream_id,
                    piece: Vec::new(),
                    fin,
                });
            } else {
                let chunks: Vec<&[u8]> = payload.chunks(STREAM_CHUNK_SIZE).collect();
                let last = chunks.len() - 1;
                for (i, piece) in chunks.into_iter().enumerate() {
                    st.queue.push_back(OutItem::Data {
                        stream: stream_id,
                        piece: piece.to_vec(),
                        fin: fin && i == last,
                    });
                }
            }
            *st.queued_bytes.entry(stream_id).or_insert(0) += payload.len();
        }
        self.notify();
    }

    /// Abandona nuestro lado del stream: descarta lo encolado y envia
    /// RESET_STREAM.
    pub fn reset_stream(&self, stream_id: u64, error_code: u64) {
        {
            let mut st = self.lock();
            st.queue.retain(|item| match item {
                OutItem::Data { stream, .. } | OutItem::Reset { stream, .. } => *stream != stream_id,
            });
            st.queue.push_back(OutItem::Reset {
                stream: stream_id,
                code: error_code,
            });
            st.queued_bytes.remove(&stream_id);
            self.0.room.notify_all();
        }
        self.notify();
    }

    /// Bytes encolados y aun sin empaquetar (de un stream o de todos).
    pub fn queued_stream_bytes(&self, stream_id: Option<u64>) -> usize {
        let st = self.lock();
        match stream_id {
            Some(id) => st.queued_bytes.get(&id).copied().unwrap_or(0),
            None => st.queued_bytes.values().sum(),
        }
    }

    /// Bloquea hasta que `stream_id` tenga como mucho `max_queued` bytes
    /// encolados. `false` si vence el plazo o la conexion se cierra.
    pub fn wait_for_send_room(&self, stream_id: u64, max_queued: usize, timeout: Option<Duration>) -> bool {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut st = self.lock();
        while !self.is_closed() && st.queued_bytes.get(&stream_id).copied().unwrap_or(0) > max_queued {
            let mut wait = Duration::from_millis(100);
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return false;
                }
                wait = wait.min(d - now);
            }
            st = self.0.room.wait_timeout(st, wait).unwrap_or_else(|p| p.into_inner()).0;
        }
        !self.is_closed()
    }

    pub fn is_closed(&self) -> bool {
        self.0.closed.load(Ordering::SeqCst)
    }
}

// ------------------------------------------------------------- conexion

/// Lo que los streams entregan al nivel superior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Bytes nuevos y contiguos; `fin` cuando el stream quedo completo.
    Data { stream_id: u64, data: Vec<u8>, fin: bool },
    /// El par abandono su lado del stream.
    Reset { stream_id: u64, error_code: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Server,
    Client,
}

enum Tls {
    Server(Box<ServerHandshake>),
    Client(Box<ClientHandshake>),
}

struct KeyPair {
    recv: PacketKeys,
    send: PacketKeys,
}

#[derive(Hash, PartialEq, Eq)]
enum BlockedKey {
    Stream(u64),
    Connection,
}

type Outgoing = Vec<(Level, Vec<Frame>)>;

/// Configuracion comun a ambas mitades (sin uso hoy mas alla de los valores
/// por defecto; se reserva para ajustar ventanas y limites).
#[derive(Debug, Clone)]
pub struct QuicConfig {
    pub idle_timeout_ms: u64,
}

impl Default for QuicConfig {
    fn default() -> Self {
        QuicConfig {
            idle_timeout_ms: IDLE_TIMEOUT_MS,
        }
    }
}

/// Una conexion QUIC alimentada con datagramas completos.
pub struct QuicConnection {
    pub role: Role,
    /// Direccion del par (el cliente para un servidor, el servidor para un cliente).
    pub peer_address: SocketAddr,
    pub host_cid: Vec<u8>,
    pub peer_cid: Vec<u8>,
    pub original_dcid: Option<Vec<u8>>,
    keys: [Option<KeyPair>; 3],
    packet_numbers: [u64; 3],
    largest_received: [i64; 3],
    crypto: [StreamBuffer; 3],
    crypto_send_offset: [u64; 3],
    streams: HashMap<u64, StreamBuffer>,
    recv_max_data: u64,
    recv_highest_total: u64,
    recv_consumed: u64,
    sender: QuicSender,
    send_offsets: HashMap<u64, u64>,
    peer_max_data: Option<u64>,
    peer_stream_max: HashMap<u64, u64>,
    sent_data_total: u64,
    blocked_reported: HashMap<BlockedKey, u64>,
    reset_streams: HashSet<u64>,
    pub handshake_complete: bool,
    closed: bool,
    pub alpn: Option<String>,
    pub peer_transport_parameters: Option<TransportParameters>,
    pending_acks: [Vec<u64>; 3],
    pub recovery: LossRecovery,
    pub amplification: AmplificationLimit,
    pub paths: PathValidator,
    probe_address: Option<SocketAddr>,
    current_source: Option<SocketAddr>,
    current_datagram_len: usize,
    initial_token: Vec<u8>,
    amplification_backlog: Vec<Vec<u8>>,
    tls: Tls,
    early_short: Vec<Vec<u8>>,
    /// Tras un Retry: `(dcid original del cliente, scid que eligio el Retry)`.
    pub retry_context: Option<(Vec<u8>, Vec<u8>)>,
    events: Vec<StreamEvent>,
    /// Motivo del cierre, si lo hubo.
    pub error: Option<String>,
    pub last_activity: f64,
    // Solo cliente.
    retry_seen: bool,
    retry_source_cid: Option<Vec<u8>>,
    next_bidi: u64,
    next_uni: u64,
    max_bidi_streams: Option<u64>,
    client_hello: Vec<u8>,
}

fn tls_error_code(e: &TlsError) -> (u64, String) {
    match e {
        TlsError::Alert { alert, .. } => (0x100 + *alert as u64, e.to_string()),
        TlsError::PeerAlert(a) => (0x100 + *a as u64, e.to_string()),
        TlsError::Io(_) => (0x100 + ALERT_INTERNAL_ERROR as u64, e.to_string()),
    }
}

impl QuicConnection {
    fn base(role: Role, peer_address: SocketAddr, tls: Tls) -> QuicConnection {
        QuicConnection {
            role,
            peer_address,
            host_cid: new_connection_id(8),
            peer_cid: Vec::new(),
            original_dcid: None,
            keys: [None, None, None],
            packet_numbers: [0; 3],
            largest_received: [-1; 3],
            crypto: [
                StreamBuffer::new(true, MAX_CRYPTO_BUFFER),
                StreamBuffer::new(true, MAX_CRYPTO_BUFFER),
                StreamBuffer::new(true, MAX_CRYPTO_BUFFER),
            ],
            crypto_send_offset: [0; 3],
            streams: HashMap::new(),
            recv_max_data: CONNECTION_RECEIVE_WINDOW,
            recv_highest_total: 0,
            recv_consumed: 0,
            sender: QuicSender(Arc::new(Outbound {
                state: Mutex::new(OutState::default()),
                room: Condvar::new(),
                closed: AtomicBool::new(false),
                notify: Mutex::new(None),
            })),
            send_offsets: HashMap::new(),
            peer_max_data: None,
            peer_stream_max: HashMap::new(),
            sent_data_total: 0,
            blocked_reported: HashMap::new(),
            reset_streams: HashSet::new(),
            handshake_complete: false,
            closed: false,
            alpn: None,
            peer_transport_parameters: None,
            pending_acks: Default::default(),
            recovery: LossRecovery::default(),
            amplification: AmplificationLimit::default(),
            paths: PathValidator::default(),
            probe_address: None,
            current_source: None,
            current_datagram_len: 0,
            initial_token: Vec::new(),
            amplification_backlog: Vec::new(),
            tls,
            early_short: Vec::new(),
            retry_context: None,
            events: Vec::new(),
            error: None,
            last_activity: now(),
            retry_seen: false,
            retry_source_cid: None,
            next_bidi: 0,
            next_uni: 2,
            max_bidi_streams: None,
            client_hello: Vec::new(),
        }
    }

    /// Conexion de servidor para el cliente en `client_address`. La
    /// configuracion TLS debe ofrecer el ALPN (`h3`).
    pub fn server(config: Arc<TlsServerConfig>, client_address: SocketAddr) -> QuicConnection {
        QuicConnection::base(
            Role::Server,
            client_address,
            Tls::Server(Box::new(ServerHandshake::new(config))),
        )
    }

    /// Conexion de cliente hacia `server_address`; llamar a [`start`](Self::start).
    pub fn client(config: TlsClientConfig, server_name: &str, server_address: SocketAddr) -> QuicConnection {
        let mut c = QuicConnection::base(
            Role::Client,
            server_address,
            Tls::Client(Box::new(ClientHandshake::new(config, server_name))),
        );
        c.amplification.validate();
        let odcid = new_connection_id(8);
        c.peer_cid = odcid.clone();
        c.install_initial_keys(&odcid);
        c.original_dcid = Some(odcid);
        c
    }

    /// Extremo para encolar bytes desde otros hilos.
    pub fn sender(&self) -> QuicSender {
        self.sender.clone()
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Marca la conexion como cerrada y despierta a los productores.
    pub fn mark_closed(&mut self) {
        self.closed = true;
        self.sender.0.closed.store(true, Ordering::SeqCst);
        self.sender.0.room.notify_all();
    }

    /// Eventos de stream acumulados desde la ultima llamada.
    pub fn take_events(&mut self) -> Vec<StreamEvent> {
        std::mem::take(&mut self.events)
    }

    /// `true` si ya se abrio algun paquete Initial del par.
    pub fn initial_received(&self) -> bool {
        self.largest_received[0] >= 0
    }

    pub fn has_keys(&self, level: Level) -> bool {
        self.keys[level.index()].is_some()
    }

    // -- claves ---------------------------------------------------------

    fn install_initial_keys(&mut self, destination_cid: &[u8]) {
        let (client, server) = initial_secrets(destination_cid);
        let (recv, send) = match self.role {
            Role::Server => (client, server),
            Role::Client => (server, client),
        };
        self.keys[0] = Some(KeyPair {
            recv: PacketKeys::initial(&recv),
            send: PacketKeys::initial(&send),
        });
    }

    fn install(&mut self, level: Level, client_secret: &[u8], server_secret: &[u8]) {
        let suite = match &self.tls {
            Tls::Server(t) => t.suite(),
            Tls::Client(t) => t.suite(),
        }
        .unwrap_or(crate::tls::CipherSuite::Aes128GcmSha256);
        let make = |s: &[u8]| PacketKeys::new(s, suite.aead(), suite.hash());
        let (recv, send) = match self.role {
            Role::Server => (make(client_secret), make(server_secret)),
            Role::Client => (make(server_secret), make(client_secret)),
        };
        self.keys[level.index()] = Some(KeyPair { recv, send });
    }

    /// Lo negociado por TLS (valido tras el ServerHello).
    pub fn tls_info(&self) -> TlsInfo {
        match &self.tls {
            Tls::Server(t) => t.info(),
            Tls::Client(t) => t.info(),
        }
    }

    fn negotiated(&self) -> bool {
        self.has_keys(Level::Handshake)
    }

    /// Grupo TLS negociado, o `None` antes del ServerHello.
    pub fn key_exchange_group(&self) -> Option<NamedGroup> {
        self.negotiated().then(|| self.tls_info().group)
    }

    /// `true` cuando el intercambio de claves incluyo ML-KEM.
    pub fn post_quantum(&self) -> bool {
        self.key_exchange_group().is_some_and(|g| g.is_post_quantum())
    }

    fn transport_parameters(&self) -> Vec<u8> {
        let mut values = TransportParameters::new();
        values.insert(TP_INITIAL_SOURCE_CONNECTION_ID, self.host_cid.clone());
        values.insert(TP_INITIAL_MAX_DATA, tp_int(CONNECTION_RECEIVE_WINDOW));
        values.insert(TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL, tp_int(STREAM_RECEIVE_WINDOW));
        values.insert(TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE, tp_int(STREAM_RECEIVE_WINDOW));
        values.insert(TP_INITIAL_MAX_STREAM_DATA_UNI, tp_int(STREAM_RECEIVE_WINDOW));
        values.insert(TP_INITIAL_MAX_STREAMS_BIDI, tp_int(MAX_PEER_STREAMS));
        values.insert(TP_INITIAL_MAX_STREAMS_UNI, tp_int(MAX_PEER_STREAMS));
        values.insert(TP_MAX_IDLE_TIMEOUT, tp_int(IDLE_TIMEOUT_MS));
        values.insert(TP_MAX_UDP_PAYLOAD_SIZE, tp_int(MAX_DATAGRAM_SIZE as u64));
        if self.role == Role::Server {
            if let Some(odcid) = &self.original_dcid {
                values.insert(TP_ORIGINAL_DESTINATION_CONNECTION_ID, odcid.clone());
            }
            if let Some((original, retry_scid)) = &self.retry_context {
                // RFC 9000 7.3: tras un Retry el servidor nombra ambos ids para
                // que el cliente vea que nadie los altero.
                values.insert(TP_ORIGINAL_DESTINATION_CONNECTION_ID, original.clone());
                values.insert(TP_RETRY_SOURCE_CONNECTION_ID, retry_scid.clone());
            }
        }
        encode_transport_parameters(&values)
    }

    /// Parametro del par como entero; ausente vale 0. `None` (sin limite)
    /// cuando el par no envio parametros.
    fn peer_parameter(&self, key: u64) -> Option<u64> {
        let params = self.peer_transport_parameters.as_ref()?;
        Some(
            params
                .get(&key)
                .and_then(|raw| decode_varint(raw, 0).ok())
                .map_or(0, |(v, _)| v),
        )
    }

    // -- recepcion ------------------------------------------------------

    /// Procesa un datagrama UDP y devuelve los datagramas de respuesta.
    pub fn receive_datagram(&mut self, data: &[u8], address: Option<SocketAddr>) -> Vec<Vec<u8>> {
        self.amplification.on_received(data.len());
        self.last_activity = now();
        self.current_source = address;
        self.current_datagram_len = data.len();
        let mut outgoing: Outgoing = Vec::new();
        if let Some(addr) = address {
            if addr != self.peer_address {
                self.on_address_change(addr, &mut outgoing);
            }
        }
        let mut offset = 0;
        while offset < data.len() && !self.closed {
            if data[offset] == 0 {
                // Relleno del datagrama: ningun paquete empieza por cero.
                break;
            }
            if !is_long_header(data[offset]) {
                self.receive_short(&data[offset..], &mut outgoing);
                break;
            }
            let Ok(header) = parse_long_header(data, offset) else {
                break;
            };
            self.receive_long(
                &data[offset..offset + header.packet_length],
                &header,
                offset,
                &mut outgoing,
            );
            if header.packet_length == 0 {
                break;
            }
            offset += header.packet_length;
        }
        self.current_source = None;
        self.flush(outgoing)
    }

    fn receive_long(&mut self, packet: &[u8], header: &LongHeader, start: usize, outgoing: &mut Outgoing) {
        if header.version != VERSION_1 {
            return;
        }
        let pn_offset = header.payload_offset - start;
        match self.role {
            Role::Client => {
                if header.packet_type == PACKET_RETRY {
                    self.on_retry(packet, header, outgoing);
                    return;
                }
                if header.destination_cid != self.host_cid {
                    return; // No es para esta conexion.
                }
                if header.packet_type == PACKET_INITIAL && self.largest_received[0] < 0 {
                    self.peer_cid = header.source_cid.clone();
                }
            }
            Role::Server => {
                if header.packet_type == PACKET_INITIAL && self.current_datagram_len < MIN_INITIAL_DATAGRAM {
                    return; // RFC 9000 14.1: un Initial de cliente llega en >= 1200 octetos.
                }
                if header.packet_type == PACKET_INITIAL && self.keys[0].is_none() {
                    self.original_dcid = Some(header.destination_cid.clone());
                    self.peer_cid = header.source_cid.clone();
                    self.install_initial_keys(&header.destination_cid);
                }
            }
        }
        let level = match header.packet_type {
            PACKET_INITIAL => Level::Initial,
            PACKET_HANDSHAKE => Level::Handshake,
            _ => return, // 0-RTT no se sirve.
        };
        if self.keys[level.index()].is_none() {
            return;
        }
        self.open_packet(level, packet.to_vec(), pn_offset, outgoing);
    }

    fn receive_short(&mut self, packet: &[u8], outgoing: &mut Outgoing) {
        if self.keys[2].is_none() {
            return;
        }
        if !self.handshake_complete && self.role == Role::Server {
            // El servidor tiene las claves 1-RTT antes de que el cliente se
            // haya autenticado (su Finished, y su certificado con TLS mutuo):
            // el paquete espera, sin abrir, a que acabe el handshake.
            if self.early_short.len() < MAX_EARLY_SHORT_PACKETS {
                self.early_short.push(packet.to_vec());
            }
            return;
        }
        let pn_offset = 1 + self.host_cid.len();
        self.open_packet(Level::Application, packet.to_vec(), pn_offset, outgoing);
    }

    fn release_early_short(&mut self, outgoing: &mut Outgoing) {
        let pn_offset = 1 + self.host_cid.len();
        for packet in std::mem::take(&mut self.early_short) {
            if self.closed {
                break;
            }
            self.open_packet(Level::Application, packet, pn_offset, outgoing);
        }
    }

    fn open_packet(&mut self, level: Level, mut packet: Vec<u8>, pn_offset: usize, outgoing: &mut Outgoing) {
        let i = level.index();
        let Some(keys) = self.keys[i].as_ref() else {
            return;
        };
        if pn_offset >= packet.len() {
            return;
        }
        let Ok((truncated, pn_length)) = remove_header_protection(&keys.recv, &mut packet, pn_offset) else {
            return;
        };
        let number = decode_packet_number(truncated, pn_length, self.largest_received[i]);
        let split = pn_offset + pn_length;
        // Un paquete que no abre se descarta sin mas: puede ser una inyeccion
        // o un paquete para claves ya sustituidas.
        let Some(payload) = keys.recv.open(number, &packet[..split], &packet[split..]) else {
            return;
        };
        self.largest_received[i] = self.largest_received[i].max(number as i64);
        let frames = match parse_frames(&payload) {
            Ok(f) => f,
            Err(e) => {
                self.close_with_error(level, FRAME_ENCODING_ERROR, &e.0, outgoing);
                return;
            }
        };
        // RFC 9000 13.2.1: solo se reconocen paquetes que piden acuse, o dos
        // pares se cruzarian ACKs para siempre.
        if frames.iter().any(Frame::is_ack_eliciting) {
            let pending = &mut self.pending_acks[i];
            if pending.len() >= MAX_PENDING_ACKS {
                pending.remove(0);
            }
            pending.push(number);
        }
        self.handle_frames(level, frames, outgoing);
    }

    fn handle_frames(&mut self, level: Level, frames: Vec<Frame>, outgoing: &mut Outgoing) {
        for frame in frames {
            if self.closed {
                return;
            }
            match frame {
                Frame::Crypto { offset, data } => {
                    if offset + data.len() as u64 > MAX_CRYPTO_BUFFER {
                        self.close_with_error(level, CRYPTO_BUFFER_EXCEEDED, "CRYPTO data exceeds buffer", outgoing);
                        return;
                    }
                    let fresh = self.crypto[level.index()].add(offset, &data, false);
                    if !fresh.is_empty() {
                        self.advance_handshake(level, outgoing);
                    }
                }
                Frame::Stream {
                    stream_id,
                    offset,
                    data,
                    fin,
                } => {
                    if level == Level::Application {
                        self.on_stream_frame(stream_id, offset, &data, fin, outgoing);
                    }
                }
                Frame::PathChallenge(data) => {
                    // Devolverlo es como el par valida su propio camino nuevo.
                    outgoing.push((Level::Application, vec![Frame::PathResponse(data)]));
                }
                Frame::PathResponse(data) => {
                    if let (Some(candidate), Some(source)) = (self.probe_address, self.current_source) {
                        if candidate == source && self.paths.on_response(&data, source) {
                            self.peer_address = candidate;
                            self.amplification.validate();
                            self.probe_address = None;
                        }
                    }
                }
                Frame::Ack(ack) => self.on_ack(level, &ack, outgoing),
                Frame::MaxData(m) => {
                    if let Some(current) = self.peer_max_data {
                        self.peer_max_data = Some(current.max(m));
                    }
                }
                Frame::MaxStreamData { stream_id, maximum } => {
                    if let Some(current) = self.stream_send_limit(stream_id) {
                        self.peer_stream_max.insert(stream_id, current.max(maximum));
                    }
                }
                Frame::MaxStreams { maximum, bidirectional } => {
                    if bidirectional {
                        self.max_bidi_streams = Some(self.max_bidi_streams.unwrap_or(0).max(maximum));
                    }
                }
                Frame::ConnectionClose { error_code, reason, .. } => {
                    if self.error.is_none() {
                        let reason = String::from_utf8_lossy(&reason);
                        self.error = Some(format!("closed by peer (0x{error_code:x}) {reason}").trim().to_string());
                    }
                    self.mark_closed();
                }
                Frame::HandshakeDone => self.handshake_complete = true,
                Frame::ResetStream {
                    stream_id, error_code, ..
                } => self.events.push(StreamEvent::Reset { stream_id, error_code }),
                // RFC 9000 3.5: el par ya no lee; se responde con RESET_STREAM.
                Frame::StopSending { stream_id, error_code } if !self.reset_streams.contains(&stream_id) => {
                    self.sender.reset_stream(stream_id, error_code);
                }
                _ => {}
            }
        }
    }

    /// Paquete desde otra direccion: se sondea el camino antes de fiarse.
    fn on_address_change(&mut self, address: SocketAddr, outgoing: &mut Outgoing) {
        if self.role == Role::Client {
            return;
        }
        if self.paths.is_validated(&address) {
            self.peer_address = address;
            return;
        }
        if self.keys[2].is_none() {
            return;
        }
        let data = self.paths.challenge(address);
        self.probe_address = Some(address);
        outgoing.push((Level::Application, vec![Frame::PathChallenge(data)]));
    }

    fn on_ack(&mut self, level: Level, ack: &AckFrame, outgoing: &mut Outgoing) {
        // ack_delay_exponent por defecto: 3 (microsegundos * 8).
        let delay = (ack.delay.min(1 << 40) << 3) as f64 / 1_000_000.0;
        let (_acked, lost) = self.recovery.on_ack_received(level, ack, delay, now());
        self.retransmit(level, &lost, outgoing);
    }

    /// Reenvia lo que llevaba un paquete perdido, no el paquete: un numero se
    /// usa una vez. Los ACK se descartan: repetirlos no dice nada nuevo.
    fn retransmit(&mut self, level: Level, lost: &[SentPacket], outgoing: &mut Outgoing) {
        let frames: Vec<Frame> = lost
            .iter()
            .flat_map(|p| p.frames.iter())
            .filter(|f| !matches!(f, Frame::Ack(_)))
            .filter(|f| !matches!(f, Frame::Stream { stream_id, .. } if self.reset_streams.contains(stream_id)))
            .cloned()
            .collect();
        if !frames.is_empty() {
            outgoing.push((level, frames));
        }
    }

    /// Deja al llamante mover el temporizador de perdidas.
    pub fn on_timeout(&mut self, at: f64) -> Vec<Vec<u8>> {
        if self.closed {
            return Vec::new();
        }
        let probes = self.recovery.on_timeout(at);
        let mut by_level: Outgoing = Vec::new();
        for level in Level::ALL {
            let frames: Vec<Frame> = probes
                .iter()
                .filter(|p| p.level == level)
                .flat_map(|p| p.frames.iter())
                .filter(|f| !matches!(f, Frame::Ack(_)))
                .cloned()
                .collect();
            if !frames.is_empty() {
                by_level.push((level, frames));
            }
        }
        if by_level.is_empty() {
            return Vec::new();
        }
        self.flush(by_level)
    }

    /// Cuando llamar a [`on_timeout`](Self::on_timeout), si hay algo pendiente.
    pub fn loss_timer(&self) -> Option<f64> {
        if self.closed {
            return None;
        }
        self.recovery.loss_detection_timer()
    }

    // -- handshake ------------------------------------------------------

    /// Siguiente mensaje de handshake completo en el buffer de `level`.
    fn next_message(&mut self, level: Level) -> Option<Vec<u8>> {
        let data = &mut self.crypto[level.index()].data;
        if data.len() < 4 {
            return None;
        }
        let length = 4 + (((data[1] as usize) << 16) | ((data[2] as usize) << 8) | data[3] as usize);
        if data.len() < length {
            return None; // El mensaje ocupa mas paquetes.
        }
        Some(data.drain(..length).collect())
    }

    fn send_crypto(&mut self, level: Level, data: Vec<u8>, outgoing: &mut Outgoing) {
        let i = level.index();
        let offset = self.crypto_send_offset[i];
        self.crypto_send_offset[i] += data.len() as u64;
        outgoing.push((level, vec![Frame::Crypto { offset, data }]));
    }

    fn fail(&mut self, level: Level, code: u64, reason: &str, outgoing: &mut Outgoing) {
        if self.error.is_none() {
            self.error = Some(reason.to_string());
        }
        self.close_with_error(level, code, reason, outgoing);
    }

    fn fail_tls(&mut self, level: Level, e: &TlsError, outgoing: &mut Outgoing) {
        // RFC 9001 4.8: una alerta TLS se convierte en CRYPTO_ERROR 0x100+alerta.
        let (code, reason) = tls_error_code(e);
        self.fail(level, code, &reason, outgoing);
    }

    fn advance_handshake(&mut self, level: Level, outgoing: &mut Outgoing) {
        while !self.closed {
            let Some(message) = self.next_message(level) else {
                return;
            };
            match (self.role, level) {
                (Role::Server, Level::Initial) if self.keys[1].is_none() => {
                    self.server_on_client_hello(&message, outgoing);
                }
                (Role::Server, Level::Handshake) => {
                    let Tls::Server(tls) = &mut self.tls else { return };
                    match tls.on_client_message(&message) {
                        Ok(true) if !self.handshake_complete => {
                            self.handshake_complete = true;
                            // Terminar el handshake prueba que el par esta donde dice.
                            self.amplification.validate();
                            outgoing.push((Level::Application, vec![Frame::HandshakeDone]));
                            self.release_early_short(outgoing);
                        }
                        Ok(_) => {}
                        Err(e) => self.fail_tls(level, &e, outgoing),
                    }
                }
                (Role::Client, Level::Initial) if self.keys[1].is_none() => {
                    let Tls::Client(tls) = &mut self.tls else { return };
                    match tls.on_server_hello(&message) {
                        Ok(ClientStep::Retry(hello)) => self.send_crypto(Level::Initial, hello, outgoing),
                        Ok(ClientStep::HandshakeKeys) => {
                            let (c, s) = (tls.client_handshake_secret.clone(), tls.server_handshake_secret.clone());
                            self.install(Level::Handshake, &c, &s);
                        }
                        Err(e) => self.fail_tls(level, &e, outgoing),
                    }
                }
                (Role::Client, Level::Handshake) if self.keys[2].is_none() => {
                    let Tls::Client(tls) = &mut self.tls else { return };
                    match tls.on_server_message(&message) {
                        Ok(None) => {}
                        Ok(Some(flight)) => {
                            let (c, s) = (
                                tls.client_application_secret.clone(),
                                tls.server_application_secret.clone(),
                            );
                            self.on_server_authenticated(outgoing);
                            if self.closed {
                                return;
                            }
                            self.install(Level::Application, &c, &s);
                            self.send_crypto(Level::Handshake, flight, outgoing);
                            self.handshake_complete = true;
                        }
                        Err(e) => self.fail_tls(level, &e, outgoing),
                    }
                }
                // Mensajes posteriores (p. ej. NewSessionTicket): se ignoran.
                _ => {}
            }
        }
    }

    fn server_on_client_hello(&mut self, message: &[u8], outgoing: &mut Outgoing) {
        let params = self.transport_parameters();
        let Tls::Server(tls) = &mut self.tls else { return };
        tls.quic_transport_parameters = Some(params);
        let flight = match tls.on_client_hello(message) {
            Ok(f) => f,
            Err(e) => {
                self.fail_tls(Level::Initial, &e, outgoing);
                return;
            }
        };
        let (server_hello, encrypted) = match flight {
            ServerFlight::Retry(hrr) => {
                self.send_crypto(Level::Initial, hrr, outgoing);
                return;
            }
            ServerFlight::Hello {
                server_hello,
                encrypted,
            } => (server_hello, encrypted),
        };
        let peer = tls.hello.quic_transport_parameters.clone();
        let alpn = tls.alpn.clone();
        let secrets = [
            tls.client_handshake_secret.clone(),
            tls.server_handshake_secret.clone(),
            tls.client_application_secret.clone(),
            tls.server_application_secret.clone(),
        ];
        let Some(peer) = peer else {
            let code = 0x100 + ALERT_MISSING_EXTENSION as u64;
            self.fail(Level::Initial, code, "missing quic_transport_parameters", outgoing);
            return;
        };
        let Some(alpn) = alpn else {
            let code = 0x100 + ALERT_NO_APPLICATION_PROTOCOL as u64;
            self.fail(Level::Initial, code, "no application protocol in common", outgoing);
            return;
        };
        let params = match decode_transport_parameters(&peer) {
            Ok(p) => p,
            Err(e) => {
                self.fail(Level::Initial, TRANSPORT_PARAMETER_ERROR, &e.0, outgoing);
                return;
            }
        };
        if params.get(&TP_INITIAL_SOURCE_CONNECTION_ID) != Some(&self.peer_cid) {
            self.fail(
                Level::Initial,
                TRANSPORT_PARAMETER_ERROR,
                "initial_source_connection_id does not match",
                outgoing,
            );
            return;
        }
        self.alpn = Some(String::from_utf8_lossy(&alpn).into_owned());
        self.peer_transport_parameters = Some(params);
        self.peer_max_data = self.peer_parameter(TP_INITIAL_MAX_DATA);
        self.install(Level::Handshake, &secrets[0], &secrets[1]);
        self.install(Level::Application, &secrets[2], &secrets[3]);
        self.send_crypto(Level::Initial, server_hello, outgoing);
        self.send_crypto(Level::Handshake, encrypted, outgoing);
    }

    /// Comprueba los parametros de transporte del servidor (RFC 9000 7.3).
    fn on_server_authenticated(&mut self, outgoing: &mut Outgoing) {
        let Tls::Client(tls) = &self.tls else { return };
        let alpn = tls.alpn.clone();
        let raw = tls.peer_quic_transport_parameters.clone();
        let Some(alpn) = alpn else {
            let code = 0x100 + ALERT_NO_APPLICATION_PROTOCOL as u64;
            self.fail(
                Level::Handshake,
                code,
                "server selected no application protocol",
                outgoing,
            );
            return;
        };
        self.alpn = Some(String::from_utf8_lossy(&alpn).into_owned());
        let Some(raw) = raw else {
            let code = 0x100 + ALERT_MISSING_EXTENSION as u64;
            self.fail(Level::Handshake, code, "missing quic_transport_parameters", outgoing);
            return;
        };
        let params = match decode_transport_parameters(&raw) {
            Ok(p) => p,
            Err(e) => {
                self.fail(Level::Handshake, TRANSPORT_PARAMETER_ERROR, &e.0, outgoing);
                return;
            }
        };
        let problem = if params.get(&TP_ORIGINAL_DESTINATION_CONNECTION_ID) != self.original_dcid.as_ref() {
            Some("original_destination_connection_id does not match")
        } else if self.retry_seen && params.get(&TP_RETRY_SOURCE_CONNECTION_ID) != self.retry_source_cid.as_ref() {
            Some("retry_source_connection_id does not match")
        } else if params.get(&TP_INITIAL_SOURCE_CONNECTION_ID) != Some(&self.peer_cid) {
            Some("initial_source_connection_id does not match")
        } else {
            None
        };
        if let Some(problem) = problem {
            self.fail(Level::Handshake, TRANSPORT_PARAMETER_ERROR, problem, outgoing);
            return;
        }
        self.peer_transport_parameters = Some(params);
        self.peer_max_data = self.peer_parameter(TP_INITIAL_MAX_DATA);
    }

    /// RFC 9000 17.2.5: empezar de nuevo con el token del servidor.
    fn on_retry(&mut self, packet: &[u8], header: &LongHeader, outgoing: &mut Outgoing) {
        if self.retry_seen || self.largest_received[0] >= 0 {
            return; // Un solo Retry, y solo antes de recibir un Initial.
        }
        if packet.len() < 16 || header.source_cid == self.peer_cid || header.token.len() <= 16 {
            return;
        }
        let (body, tag) = packet.split_at(packet.len() - 16);
        let Some(odcid) = self.original_dcid.clone() else {
            return;
        };
        if !crate::crypto::constant_time_eq(&retry_integrity_tag(&odcid, body), tag) {
            return; // No viene de quien vio nuestro Initial.
        }
        self.retry_seen = true;
        self.retry_source_cid = Some(header.source_cid.clone());
        self.initial_token = header.token[..header.token.len() - 16].to_vec();
        self.peer_cid = header.source_cid.clone();
        self.install_initial_keys(&header.source_cid);
        // Los numeros de paquete siguen (RFC 9000 17.2.5.3); lo enviado con
        // las claves viejas ya no se reconocera.
        self.recovery = LossRecovery::default();
        let hello = self.client_hello.clone();
        outgoing.push((Level::Initial, vec![Frame::Crypto { offset: 0, data: hello }]));
    }

    // -- streams --------------------------------------------------------

    fn is_local_stream(&self, stream_id: u64) -> bool {
        let client_initiated = stream_id & 1 == 0;
        client_initiated == (self.role == Role::Client)
    }

    fn on_stream_frame(&mut self, stream_id: u64, offset: u64, data: &[u8], fin: bool, outgoing: &mut Outgoing) {
        if !self.streams.contains_key(&stream_id) {
            if self.is_local_stream(stream_id) {
                let opened = if stream_id & 2 == 0 {
                    self.next_bidi
                } else {
                    self.next_uni
                };
                // Solo los bidireccionales propios ya abiertos reciben datos.
                if stream_id & 2 != 0 || stream_id >= opened {
                    return;
                }
            } else if (stream_id >> 2) >= MAX_PEER_STREAMS {
                self.close_with_error(
                    Level::Application,
                    STREAM_LIMIT_ERROR,
                    "stream limit exceeded",
                    outgoing,
                );
                return;
            }
            self.streams
                .insert(stream_id, StreamBuffer::new(false, STREAM_RECEIVE_WINDOW));
        }
        let buffer = self.streams.get_mut(&stream_id).expect("inserted");
        let end = offset + data.len() as u64;
        let grown = end.saturating_sub(buffer.highest);
        if end > buffer.limit || self.recv_highest_total + grown > self.recv_max_data {
            self.close_with_error(
                Level::Application,
                FLOW_CONTROL_ERROR,
                "data exceeds the receive window",
                outgoing,
            );
            return;
        }
        self.recv_highest_total += grown;
        let fresh = buffer.add(offset, data, fin);
        let complete = buffer.complete();
        let deliver_fin = complete && !buffer.fin_delivered;
        if deliver_fin {
            buffer.fin_delivered = true;
        }
        self.recv_consumed += fresh.len() as u64;
        self.replenish_windows(stream_id, outgoing);
        if !fresh.is_empty() || deliver_fin {
            self.events.push(StreamEvent::Data {
                stream_id,
                data: fresh,
                fin: complete,
            });
        }
    }

    /// Anuncia mas espacio cuando se ha entregado media ventana.
    fn replenish_windows(&mut self, stream_id: u64, outgoing: &mut Outgoing) {
        let mut frames = Vec::new();
        if let Some(buffer) = self.streams.get_mut(&stream_id) {
            if buffer.final_size.is_none() && buffer.limit - buffer.received < STREAM_RECEIVE_WINDOW / 2 {
                buffer.limit = buffer.received + STREAM_RECEIVE_WINDOW;
                frames.push(Frame::MaxStreamData {
                    stream_id,
                    maximum: buffer.limit,
                });
            }
        }
        if self.recv_max_data - self.recv_consumed.min(self.recv_max_data) < CONNECTION_RECEIVE_WINDOW / 2 {
            self.recv_max_data = self.recv_consumed + CONNECTION_RECEIVE_WINDOW;
            frames.push(Frame::MaxData(self.recv_max_data));
        }
        if !frames.is_empty() {
            outgoing.push((Level::Application, frames));
        }
    }

    fn close_with_error(&mut self, level: Level, code: u64, reason: &str, outgoing: &mut Outgoing) {
        outgoing.push((level, vec![Frame::close(code, reason)]));
        if self.error.is_none() {
            self.error = Some(reason.to_string());
        }
        self.mark_closed();
    }

    // -- control de flujo de envio -----------------------------------------

    /// Mayor offset que el par deja enviar en `stream_id`, o `None`.
    fn stream_send_limit(&self, stream_id: u64) -> Option<u64> {
        if let Some(m) = self.peer_stream_max.get(&stream_id) {
            return Some(*m);
        }
        self.peer_transport_parameters.as_ref()?;
        let key = if stream_id & 2 != 0 {
            TP_INITIAL_MAX_STREAM_DATA_UNI
        } else if self.is_local_stream(stream_id) {
            // Stream que abrimos: para el par es "remote".
            TP_INITIAL_MAX_STREAM_DATA_BIDI_REMOTE
        } else {
            TP_INITIAL_MAX_STREAM_DATA_BIDI_LOCAL
        };
        self.peer_parameter(key)
    }

    fn flow_allowance(&self, stream_id: u64, offset: u64, size: usize) -> (usize, Option<u64>) {
        let mut allowed = size as u64;
        let stream_limit = self.stream_send_limit(stream_id);
        if let Some(limit) = stream_limit {
            allowed = allowed.min(limit.saturating_sub(offset));
        }
        if let Some(max) = self.peer_max_data {
            allowed = allowed.min(max.saturating_sub(self.sent_data_total));
        }
        (allowed as usize, stream_limit)
    }

    /// DATA_BLOCKED / STREAM_DATA_BLOCKED, una vez por valor de limite.
    fn blocked_frames(&mut self, stream_id: u64, offset: u64, size: usize, stream_limit: Option<u64>) -> Vec<Frame> {
        let mut frames = Vec::new();
        if let Some(limit) = stream_limit {
            if offset + size as u64 > limit && self.blocked_reported.get(&BlockedKey::Stream(stream_id)) != Some(&limit)
            {
                self.blocked_reported.insert(BlockedKey::Stream(stream_id), limit);
                frames.push(Frame::StreamDataBlocked {
                    stream_id,
                    maximum: limit,
                });
            }
        }
        if let Some(max) = self.peer_max_data {
            if self.sent_data_total + size as u64 > max
                && self.blocked_reported.get(&BlockedKey::Connection) != Some(&max)
            {
                self.blocked_reported.insert(BlockedKey::Connection, max);
                frames.push(Frame::DataBlocked(max));
            }
        }
        frames
    }

    // -- envio ----------------------------------------------------------

    /// Empaqueta lo encolado. Llamar desde el hilo del socket.
    ///
    /// Los bytes esperan mientras no hay claves 1-RTT, o mientras el control
    /// de flujo del par, la ventana de congestion o el limite antiamplificacion
    /// los frenan; un stream bloqueado no retiene a los demas.
    pub fn drain_outbound(&mut self) -> Vec<Vec<u8>> {
        if self.closed || self.keys[2].is_none() {
            return Vec::new();
        }
        let pending: VecDeque<OutItem> = std::mem::take(&mut self.sender.lock().queue);
        let mut datagrams = Vec::new();
        let mut keep: Vec<OutItem> = Vec::new();
        let mut blocked: HashSet<u64> = HashSet::new();
        let mut control: Vec<Frame> = Vec::new();
        let mut stopped = false;
        for item in pending {
            let (stream_id, mut piece, mut fin) = match item {
                OutItem::Reset { stream, code } => {
                    // Su tamano final es lo que el par ya recibio.
                    let final_size = self.send_offsets.get(&stream).copied().unwrap_or(0);
                    control.push(Frame::ResetStream {
                        stream_id: stream,
                        error_code: code,
                        final_size,
                    });
                    self.reset_streams.insert(stream);
                    keep.retain(|k| !matches!(k, OutItem::Data { stream: s, .. } if *s == stream));
                    continue;
                }
                OutItem::Data { stream, piece, fin } => (stream, piece, fin),
            };
            if self.reset_streams.contains(&stream_id) {
                continue; // Nada mas sale por un stream reseteado.
            }
            if stopped || blocked.contains(&stream_id) {
                keep.push(OutItem::Data {
                    stream: stream_id,
                    piece,
                    fin,
                });
                continue;
            }
            let offset = self.send_offsets.get(&stream_id).copied().unwrap_or(0);
            let (allowed, stream_limit) = self.flow_allowance(stream_id, offset, piece.len());
            let mut rest = None;
            if allowed < piece.len() {
                control.extend(self.blocked_frames(stream_id, offset, piece.len(), stream_limit));
                blocked.insert(stream_id);
                if allowed == 0 {
                    keep.push(OutItem::Data {
                        stream: stream_id,
                        piece,
                        fin,
                    });
                    continue;
                }
                let tail = piece.split_off(allowed);
                rest = Some(OutItem::Data {
                    stream: stream_id,
                    piece: tail,
                    fin,
                });
                fin = false;
            }
            if !self
                .recovery
                .congestion
                .can_send(piece.len() + PACKET_OVERHEAD_ESTIMATE)
            {
                // Ventana de congestion llena: esperar acuses.
                stopped = true;
                keep.push(OutItem::Data {
                    stream: stream_id,
                    piece,
                    fin,
                });
                keep.extend(rest);
                continue;
            }
            let length = piece.len();
            let frame = Frame::Stream {
                stream_id,
                offset,
                data: piece.clone(),
                fin,
            };
            let sent = self.flush(vec![(Level::Application, vec![frame])]);
            if sent.is_empty() && !self.amplification_backlog.is_empty() {
                // El limite antiamplificacion retuvo el paquete: ya esta en el
                // backlog y saldra cuando el par envie mas.
                stopped = true;
            }
            self.send_offsets.insert(stream_id, offset + length as u64);
            self.sent_data_total += length as u64;
            datagrams.extend(sent);
            keep.extend(rest);
        }
        if !control.is_empty() {
            datagrams.extend(self.flush(vec![(Level::Application, control)]));
        }
        let mut st = self.sender.lock();
        let newer = std::mem::take(&mut st.queue);
        st.queue = keep.into_iter().collect();
        st.queue.extend(newer);
        let mut queued: HashMap<u64, usize> = HashMap::new();
        for item in &st.queue {
            if let OutItem::Data { stream, piece, .. } = item {
                *queued.entry(*stream).or_insert(0) += piece.len();
            }
        }
        st.queued_bytes = queued;
        self.sender.0.room.notify_all();
        datagrams
    }

    fn take_ack_frame(&mut self, level: Level) -> Option<Frame> {
        let pending = std::mem::take(&mut self.pending_acks[level.index()]);
        AckFrame::from_numbers(&pending).map(Frame::Ack)
    }

    fn pads_datagram(&self, level: Level) -> bool {
        match level {
            Level::Initial => true,
            Level::Handshake => self.role == Role::Client && !self.handshake_complete,
            Level::Application => false,
        }
    }

    fn flush(&mut self, mut outgoing: Outgoing) -> Vec<Vec<u8>> {
        // Se reconoce en cada nivel donde llego algo, aunque no haya mas que
        // enviar: sin esto el par reenvia sin fin y acaba abandonando.
        for level in Level::ALL {
            let sent = outgoing.iter().any(|(l, f)| *l == level && !f.is_empty());
            if !sent && !self.pending_acks[level.index()].is_empty() {
                outgoing.push((level, Vec::new()));
            }
        }
        let mut datagrams = Vec::new();
        for (level, mut frames) in outgoing {
            if self.keys[level.index()].is_none() {
                continue;
            }
            if let Some(ack) = self.take_ack_frame(level) {
                frames.insert(0, ack);
            }
            if frames.is_empty() {
                continue;
            }
            for packet_frames in packetize(level, frames) {
                if let Some(packet) = self.build_packet(level, &packet_frames) {
                    datagrams.push(packet);
                }
            }
        }
        let mut all = std::mem::take(&mut self.amplification_backlog);
        all.extend(datagrams);
        let mut allowed = Vec::new();
        let mut iter = all.into_iter();
        for datagram in iter.by_ref() {
            if !self.amplification.may_send(datagram.len()) {
                // Seccion 8: contestar a una direccion quiza falsificada con
                // mas del triple de lo recibido nos convertiria en amplificador.
                self.amplification_backlog.push(datagram);
                break;
            }
            self.amplification.on_sent(datagram.len());
            allowed.push(datagram);
        }
        for datagram in iter {
            if self.amplification_backlog.len() >= MAX_AMPLIFICATION_BACKLOG {
                break;
            }
            self.amplification_backlog.push(datagram);
        }
        allowed
    }

    fn build_packet(&mut self, level: Level, frames: &[Frame]) -> Option<Vec<u8>> {
        let i = level.index();
        self.keys[i].as_ref()?;
        let number = self.packet_numbers[i];
        self.packet_numbers[i] += 1;
        let mut payload = serialize_frames(frames);
        pad_to(&mut payload, 4);
        let header = |payload_len: usize, this: &QuicConnection| -> Vec<u8> {
            match level {
                Level::Application => build_short_header(&this.peer_cid, number, 4, 0),
                _ => build_long_header(
                    if level == Level::Initial {
                        PACKET_INITIAL
                    } else {
                        PACKET_HANDSHAKE
                    },
                    VERSION_1,
                    &this.peer_cid,
                    &this.host_cid,
                    number,
                    4,
                    payload_len + AEAD_TAG_SIZE,
                    if level == Level::Initial {
                        &this.initial_token
                    } else {
                        &[]
                    },
                ),
            }
        };
        let mut head = header(payload.len(), self);
        if self.pads_datagram(level) && head.len() + payload.len() + AEAD_TAG_SIZE < MIN_INITIAL_DATAGRAM {
            // Un datagrama con Initial debe llegar al minimo, para que la
            // respuesta no amplifique trafico hacia una direccion falsa. Se
            // rellena con frames PADDING dentro del paquete.
            let target = MIN_INITIAL_DATAGRAM - AEAD_TAG_SIZE;
            pad_to(&mut payload, target - head.len());
            head = header(payload.len(), self);
            if head.len() + payload.len() > target {
                payload.truncate(target - head.len());
                head = header(payload.len(), self);
            }
        }
        let keys = &self.keys[i].as_ref()?.send;
        let mut packet = head.clone();
        packet.extend(keys.seal(number, &head, &payload));
        apply_header_protection(keys, &mut packet, head.len() - 4, 4);
        // Un paquete solo-ACK no se retransmite ni ocupa la ventana.
        let ack_eliciting = frames.iter().any(|f| !matches!(f, Frame::Ack(_)));
        if ack_eliciting {
            self.recovery.on_packet_sent(SentPacket {
                packet_number: number,
                time_sent: now(),
                ack_eliciting: true,
                in_flight: true,
                size: packet.len(),
                frames: frames.iter().filter(|f| !matches!(f, Frame::Ack(_))).cloned().collect(),
                level,
            });
        }
        Some(packet)
    }

    // -- cliente --------------------------------------------------------

    /// Los datagramas que abren la conexion (el ClientHello). Solo cliente.
    pub fn start(&mut self) -> Vec<Vec<u8>> {
        let params = self.transport_parameters();
        let Tls::Client(tls) = &mut self.tls else {
            return Vec::new();
        };
        tls.quic_transport_parameters = Some(params);
        let hello = tls.client_hello();
        self.client_hello = hello.clone();
        let mut outgoing = Vec::new();
        self.send_crypto(Level::Initial, hello, &mut outgoing);
        self.flush(outgoing)
    }

    /// Streams de peticion que el servidor deja abrir, o `None`.
    pub fn peer_max_bidi_streams(&self) -> Option<u64> {
        let initial = self.peer_parameter(TP_INITIAL_MAX_STREAMS_BIDI);
        match self.max_bidi_streams {
            None => initial,
            Some(m) => Some(initial.unwrap_or(0).max(m)),
        }
    }

    /// Streams de peticion aun disponibles en esta conexion.
    pub fn streams_left(&self) -> u64 {
        match self.peer_max_bidi_streams() {
            None => {
                if self.handshake_complete {
                    1 << 30
                } else {
                    0
                }
            }
            Some(limit) => limit.saturating_sub(self.next_bidi / 4),
        }
    }

    pub fn open_bidi_stream(&mut self) -> u64 {
        let id = self.next_bidi | if self.role == Role::Server { 1 } else { 0 };
        self.next_bidi += 4;
        id
    }

    pub fn open_uni_stream(&mut self) -> u64 {
        let id = self.next_uni | if self.role == Role::Server { 1 } else { 0 };
        self.next_uni += 4;
        id
    }

    /// Datagramas con CONNECTION_CLOSE; la conexion queda terminada.
    pub fn close(&mut self, error_code: u64, reason: &str) -> Vec<Vec<u8>> {
        if self.closed {
            return Vec::new();
        }
        let level = if self.keys[2].is_some() && (self.handshake_complete || self.role == Role::Server) {
            Level::Application
        } else if self.keys[1].is_some() {
            Level::Handshake
        } else {
            Level::Initial
        };
        let datagrams = self.flush(vec![(level, vec![Frame::close(error_code, reason)])]);
        self.mark_closed();
        datagrams
    }

    pub fn describe(&self) -> Json {
        let levels: Vec<Json> = Level::ALL
            .iter()
            .filter(|l| self.has_keys(**l))
            .map(|l| Json::from(l.name()))
            .collect();
        let negotiated = self.negotiated();
        let info = self.tls_info();
        crate::obj! {
            "protocol" => "QUIC",
            "role" => if self.role == Role::Server { "server" } else { "client" },
            "alpn" => self.alpn.clone().map(Json::from).unwrap_or(Json::Null),
            "handshake_complete" => self.handshake_complete,
            "key_exchange" => if negotiated { Json::from(info.group.name()) } else { Json::Null },
            "post_quantum" => self.post_quantum(),
            "cipher_suite" => if negotiated { Json::from(format!("0x{:04x}", info.cipher_suite.code())) } else { Json::Null },
            "host_connection_id" => crate::crypto::hex(&self.host_cid),
            "peer_connection_id" => crate::crypto::hex(&self.peer_cid),
            "levels" => Json::Array(levels),
            "streams" => self.streams.len(),
            "recovery" => self.recovery.describe(),
            "amplification" => self.amplification.describe(),
            "paths" => self.paths.describe(),
        }
    }
}

/// Reparte frames en paquetes que quepan en un datagrama. Los CRYPTO grandes
/// (vuelos poscuanticos) se cortan; el resto va entero.
fn packetize(level: Level, frames: Vec<Frame>) -> Vec<Vec<Frame>> {
    let limit = if level == Level::Application {
        SHORT_PACKET_PAYLOAD
    } else {
        LONG_PACKET_PAYLOAD
    };
    let step = LONG_PACKET_PAYLOAD - 16;
    let mut pieces = Vec::new();
    for frame in frames {
        match frame {
            Frame::Crypto { offset, data } if data.len() > step => {
                for (i, chunk) in data.chunks(step).enumerate() {
                    pieces.push(Frame::Crypto {
                        offset: offset + (i * step) as u64,
                        data: chunk.to_vec(),
                    });
                }
            }
            other => pieces.push(other),
        }
    }
    let mut packets = Vec::new();
    let mut current: Vec<Frame> = Vec::new();
    let mut size = 0;
    for frame in pieces {
        let length = frame.encoded_len();
        if !current.is_empty() && size + length > limit {
            packets.push(std::mem::take(&mut current));
            size = 0;
        }
        size += length;
        current.push(frame);
    }
    if !current.is_empty() {
        packets.push(current);
    }
    packets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quic::testutil::configs;
    use crate::x509::PrivateKey;

    fn addr(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    /// Lleva datagramas entre ambos extremos; descarta uno de cada
    /// `drop_every` (0 = ninguno). Devuelve lo que cada uno recibio por stream.
    fn exchange(
        client: &mut QuicConnection,
        server: &mut QuicConnection,
        mut to_server: Vec<Vec<u8>>,
        drop_every: usize,
        echo: bool,
    ) -> (HashMap<u64, Vec<u8>>, HashMap<u64, Vec<u8>>) {
        let mut to_client: Vec<Vec<u8>> = Vec::new();
        let mut got_client: HashMap<u64, Vec<u8>> = HashMap::new();
        let mut got_server: HashMap<u64, Vec<u8>> = HashMap::new();
        let mut counter = 0usize;
        let mut clock = now();
        for _ in 0..2000 {
            let mut keep = |_: &Vec<u8>| {
                counter += 1;
                drop_every == 0 || counter % drop_every != 0
            };
            let batch: Vec<Vec<u8>> = to_server.drain(..).filter(|d| keep(d)).collect();
            for d in batch {
                to_client.extend(server.receive_datagram(&d, Some(addr(5000))));
            }
            for event in server.take_events() {
                if let StreamEvent::Data { stream_id, data, fin } = event {
                    let entry = got_server.entry(stream_id).or_default();
                    entry.extend(data);
                    if fin && echo {
                        let reply: Vec<u8> = entry.iter().rev().copied().collect();
                        server.sender().queue_stream_data(stream_id, &reply, true);
                    }
                }
            }
            to_client.extend(server.drain_outbound());
            let batch: Vec<Vec<u8>> = to_client.drain(..).filter(|d| keep(d)).collect();
            for d in batch {
                to_server.extend(client.receive_datagram(&d, None));
            }
            for event in client.take_events() {
                if let StreamEvent::Data { stream_id, data, .. } = event {
                    got_client.entry(stream_id).or_default().extend(data);
                }
            }
            to_server.extend(client.drain_outbound());
            if to_server.is_empty() && to_client.is_empty() {
                // Red en silencio: adelantar el reloj hasta el siguiente temporizador.
                let next = [client.loss_timer(), server.loss_timer()]
                    .into_iter()
                    .flatten()
                    .reduce(f64::min);
                let Some(next) = next else { break };
                clock = clock.max(next) + 0.001;
                to_server.extend(client.on_timeout(clock));
                to_client.extend(server.on_timeout(clock));
                if to_server.is_empty() && to_client.is_empty() && client.loss_timer().is_none() {
                    break;
                }
            }
            let done = got_client.values().map(Vec::len).sum::<usize>() > 0
                && client.sender().queued_stream_bytes(None) == 0
                && server.sender().queued_stream_bytes(None) == 0
                && client.recovery.sent.iter().all(BTreeMap::is_empty)
                && server.recovery.sent.iter().all(BTreeMap::is_empty);
            if done {
                break;
            }
        }
        (got_client, got_server)
    }

    fn handshake_and_echo(key: PrivateKey, drop_every: usize) {
        let (server_cfg, client_cfg) = configs(key);
        let mut client = QuicConnection::client(client_cfg, "localhost", addr(4433));
        let mut server = QuicConnection::server(server_cfg, addr(5000));
        let first = client.start();
        assert!(first.iter().all(|d| d.len() >= MIN_INITIAL_DATAGRAM));
        let stream = client.open_bidi_stream();
        assert_eq!(stream, 0);
        let body: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
        client.sender().queue_stream_data(stream, &body, true);
        let (got_client, got_server) = exchange(&mut client, &mut server, first, drop_every, true);
        assert!(client.handshake_complete && server.handshake_complete);
        assert_eq!(client.alpn.as_deref(), Some("h3"));
        assert_eq!(server.alpn.as_deref(), Some("h3"));
        assert!(client.post_quantum() && server.post_quantum());
        assert_eq!(got_server.get(&0), Some(&body));
        let expected: Vec<u8> = body.iter().rev().copied().collect();
        assert_eq!(got_client.get(&0), Some(&expected));
        assert_eq!(client.streams_left(), MAX_PEER_STREAMS - 1);
        let d = server.describe();
        assert_eq!(d.get("protocol").and_then(Json::as_str), Some("QUIC"));
        let closing = client.close(0, "bye");
        assert!(client.is_closed());
        for datagram in closing {
            server.receive_datagram(&datagram, Some(addr(5000)));
        }
        assert!(server.is_closed());
        assert!(server.sender().is_closed());
    }

    #[test]
    fn handshake_streams_and_close() {
        handshake_and_echo(PrivateKey::generate_ec(), 0);
    }

    #[test]
    fn survives_packet_loss() {
        handshake_and_echo(PrivateKey::generate_ec(), 4);
    }

    #[test]
    fn ml_dsa_handshake_is_split_across_datagrams() {
        handshake_and_echo(PrivateKey::generate_mldsa(crate::mldsa::ML_DSA_65), 0);
    }

    #[test]
    fn stream_buffer_reassembles_out_of_order() {
        let mut b = StreamBuffer::new(true, 1000);
        assert!(b.add(5, b"fgh", true).is_empty());
        assert_eq!(b.add(0, b"abc", false), b"abc");
        assert!(!b.complete());
        assert_eq!(b.add(2, b"cde", false), b"defgh");
        assert!(b.complete());
        assert_eq!(b.data, b"abcdefgh");
    }

    #[test]
    fn transport_errors_close_the_connection() {
        let (server_cfg, mut client_cfg) = configs(PrivateKey::generate_ec());
        client_cfg.alpn = vec![b"h2".to_vec()];
        let mut client = QuicConnection::client(client_cfg, "localhost", addr(4433));
        let mut server = QuicConnection::server(server_cfg, addr(5000));
        let mut to_client = Vec::new();
        for d in client.start() {
            to_client.extend(server.receive_datagram(&d, Some(addr(5000))));
        }
        assert!(server.is_closed());
        assert!(server.error.as_deref().unwrap().contains("application protocol"));
        for d in to_client {
            client.receive_datagram(&d, None);
        }
        assert!(client.is_closed());
        assert!(client.error.as_deref().unwrap().contains("0x178"));
        // Un Initial pequeno (sin relleno) se ignora.
        let mut server = QuicConnection::server(configs(PrivateKey::generate_ec()).0, addr(5000));
        assert!(server
            .receive_datagram(&[0xc0, 0, 0, 0, 1, 0, 0, 0], Some(addr(5000)))
            .is_empty());
        assert!(!server.initial_received());
    }

    #[test]
    fn transport_parameters_roundtrip() {
        let mut values = TransportParameters::new();
        values.insert(TP_INITIAL_MAX_DATA, tp_int(1 << 20));
        values.insert(TP_INITIAL_SOURCE_CONNECTION_ID, vec![1, 2, 3]);
        let encoded = encode_transport_parameters(&values);
        assert_eq!(decode_transport_parameters(&encoded).unwrap(), values);
        let mut dup = encoded.clone();
        dup.extend(&encoded);
        assert!(decode_transport_parameters(&dup).is_err());
    }
}
