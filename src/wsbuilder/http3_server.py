"""A UDP listener that serves HTTP/3 over QUIC.

HTTP/3 does not share the TCP listener: QUIC runs on UDP, so this is a
separate socket on the same port number. A client finds it through the
Alt-Svc header an HTTP/1 or HTTP/2 response advertises, which is why
:func:`alt_svc_header` exists here rather than being left to the caller.

Connections are keyed by the destination connection id the client picks,
which is what lets a connection survive a change of address -- the property
QUIC has and TCP does not.
"""

import select
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cryptography  # noqa: F401  (the QUIC handshake needs the tls extra)

from . import http3
from .http import _close_response_stream, _status_allows_body
from .http3_websocket import Http3WebSocketStream
from .logs import get_log
from .quic.address import AddressValidator
from .quic.connection import LEVEL_INITIAL, QuicConnection
from .quic.crypto import retry_integrity_tag
from .quic.packet import (
    PACKET_INITIAL,
    build_retry,
    is_long_header,
    new_connection_id,
    parse_long_header,
)
from .quic.tls import (
    DEFAULT_KEY_EXCHANGE,
    group_name,
    load_certificate_chain_der,
    load_private_key_pem,
    resolve_cipher_suites,
    resolve_groups,
)

DEFAULT_MAX_CONNECTIONS = 256
#: Same ceiling HTTPServer applies to HTTP/1 and HTTP/2 request bodies.
DEFAULT_MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024


def alt_svc_header(port, max_age=86400):
    """The Alt-Svc value that points a client at this listener."""
    return f'h3=":{int(port)}"; ma={int(max_age)}'


def certificate_chain_der(material):
    """DER for the leaf and any chain, which is what TLS puts on the wire.

    Read with wsbuilder's own PEM parser, so classical and ML-DSA
    (post-quantum) certificates are handled alike.
    """
    chain = load_certificate_chain_der(material.certificate_pem, getattr(material, "chain_pem", b""))
    if not chain:
        raise ValueError("the TLS material holds no certificate")
    return chain


def _tls_meta(connection):
    """What ``request.tls`` says about an HTTP/3 connection."""
    group = getattr(connection, "key_exchange_group", None)
    return {
        "enabled": True,
        "version": "TLSv1.3",
        "alpn": connection.alpn,
        "key_exchange": group_name(group) if group is not None else None,
        "post_quantum": bool(getattr(connection, "post_quantum", False)),
    }


#: Server-initiated unidirectional stream id 3 carries the control stream.
CONTROL_STREAM_ID = 3


class Http3Server:
    """Serves an app over QUIC on a UDP socket."""

    #: Short enough that bytes queued by a handler thread leave promptly.
    ACCEPT_TIMEOUT_SECONDS = 0.02
    #: Connections silent this long are dropped; matches the max_idle_timeout
    #: transport parameter the server advertises (RFC 9000 section 10.1).
    IDLE_TIMEOUT_SECONDS = 30.0
    #: Threads that run request handlers, so a slow one never holds up the
    #: socket thread that every connection's packets go through.
    MAX_DISPATCH_WORKERS = 32
    #: Bytes a streamed response may have queued before its producer waits.
    MAX_PENDING_STREAM_BYTES = 256 * 1024
    #: How long a producer waits for room before the stream is given up.
    STREAM_STALL_TIMEOUT_SECONDS = 30.0

    def __init__(self, host, port, app, tls, *, max_connections=DEFAULT_MAX_CONNECTIONS,
                 require_address_validation=False,
                 max_request_body_bytes=DEFAULT_MAX_REQUEST_BODY_BYTES,
                 key_exchange=DEFAULT_KEY_EXCHANGE, cipher_suites=None):
        self.host = host
        #: Post-quantum key exchange policy: ``"hybrid"`` (default, prefers
        #: X25519MLKEM768), ``"pq"`` (refuse peers without ML-KEM) or
        #: ``"classical"``; see :func:`wsbuilder.quic.tls.resolve_groups`.
        self.key_exchange = key_exchange
        resolve_groups(key_exchange)
        self.cipher_suites = resolve_cipher_suites(cipher_suites)
        self.max_request_body_bytes = int(max_request_body_bytes)
        if self.max_request_body_bytes < 0:
            raise ValueError("max_request_body_bytes must be at least 0")
        self.port = port
        self.app = app
        self.tls = tls
        self.max_connections = int(max_connections)
        #: Answer a first Initial with a Retry, so the client proves it can
        #: receive at the address it claims before we commit any work.
        self.require_address_validation = bool(require_address_validation)
        self.addresses = AddressValidator()
        self.retries_sent = 0
        self.server_address = (host, port)
        self.connections = {}
        self._sock = None
        self._stop = threading.Event()
        self._serving = threading.Event()
        self._dispatch_pool = ThreadPoolExecutor(
            max_workers=self.MAX_DISPATCH_WORKERS, thread_name_prefix="http3-dispatch"
        )

    # -- lifecycle -----------------------------------------------------

    def stop(self):
        self._stop.set()
        self._wake()

    def _wake(self):
        """Ask the socket thread to send what handler threads have queued."""
        pipe = getattr(self, "_wake_w", None)
        if pipe is None:
            return
        try:
            pipe.send(b"\x00")
        except OSError:
            pass  # Full (a wakeup is already pending) or closed.

    def _drain_wakeups(self):
        try:
            while self._wake_r.recv(4096):
                pass
        except OSError:
            pass

    def wait_until_serving(self, timeout=None):
        return self._serving.wait(timeout)

    def _material(self):
        provider = getattr(self.tls, "current", None)
        return provider() if callable(provider) else self.tls

    def serve_forever(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(self.ACCEPT_TIMEOUT_SECONDS)
        self._sock = sock
        # Handler threads queue responses; this pair wakes the socket thread
        # so they leave at once rather than at the next receive timeout.
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self.server_address = sock.getsockname()[:2]
        host, port = self.server_address
        get_log(self.app).info("http3", f"listening on udp://{host}:{port}/")
        self._serving.set()
        try:
            while not self._stop.is_set():
                try:
                    readable, _, _ = select.select(
                        [sock, self._wake_r], [], [], self.ACCEPT_TIMEOUT_SECONDS
                    )
                except (OSError, ValueError):
                    if self._stop.is_set():
                        break
                    raise
                if self._wake_r in readable:
                    self._drain_wakeups()
                    self._send_outbound()
                if sock not in readable:
                    self._tick()
                    continue
                try:
                    datagram, address = sock.recvfrom(65535)
                except TimeoutError:
                    # The idle gap is where loss timers get a chance to fire;
                    # without this a probe would wait for the next datagram,
                    # which on a lossy path may never come.
                    self._tick()
                    continue
                except OSError as e:
                    if self._stop.is_set():
                        break
                    get_log(self.app).warning("http3", f"receive error: {e}")
                    continue
                try:
                    for reply in self.handle_datagram(datagram, address):
                        sock.sendto(reply, address)
                except Exception as e:
                    get_log(self.app).exception("http3", f"error from {address}: {e}", e)
                self._send_outbound()
        finally:
            self._serving.clear()
            for pipe in (self._wake_r, self._wake_w):
                try:
                    pipe.close()
                except OSError:
                    pass
            try:
                sock.close()
            finally:
                for connection in {id(c): c for c in self.connections.values()}.values():
                    self._drop(connection)
                self._dispatch_pool.shutdown(wait=False, cancel_futures=True)

    def _tick(self, now=None):
        """Fire any due loss timer, send queued stream bytes, and send what both ask for."""
        moment = time.monotonic() if now is None else now
        self._expire_idle(moment)
        sent = 0
        for connection in {id(c): c for c in self.connections.values()}.values():
            deadline = connection.loss_timer()
            if deadline is None or deadline > moment:
                continue
            for datagram in connection.on_timeout(now=moment):
                try:
                    self._sock.sendto(datagram, connection.client_address)
                    sent += 1
                except OSError:
                    break
        return sent + self._send_outbound()

    def _send_outbound(self):
        """Send stream bytes that handler threads queued. Runs on the socket thread."""
        sent = 0
        for connection in {id(c): c for c in self.connections.values()}.values():
            for datagram in connection.drain_outbound():
                try:
                    self._sock.sendto(datagram, connection.client_address)
                    sent += 1
                except OSError:
                    break
        return sent

    def connection_count(self):
        """Distinct connections; each one is reachable under several ids."""
        return len({id(c) for c in self.connections.values()})

    def _expire_idle(self, now=None):
        """Drop connections that have not been heard from within the idle timeout."""
        moment = time.monotonic() if now is None else now
        cutoff = moment - self.IDLE_TIMEOUT_SECONDS
        stale = {
            id(c): c
            for c in self.connections.values()
            if getattr(c, "last_activity", moment) < cutoff
        }
        for connection in stale.values():
            self._drop(connection)
        return len(stale)

    # -- routing -------------------------------------------------------

    @staticmethod
    def _destination_cid(datagram):
        if not datagram:
            return None
        if is_long_header(datagram[0]):
            return parse_long_header(datagram).destination_cid
        # A short header gives no length, and we always issue 8-octet ids.
        return datagram[1:9] if len(datagram) >= 9 else None

    def handle_datagram(self, datagram, address):
        key = self._destination_cid(datagram)
        if key is None:
            return []
        connection = self.connections.get(key)
        if connection is None:
            connection = self.connections.get(bytes(key))
        now = time.monotonic()
        if connection is None:
            if self.connection_count() >= self.max_connections:
                self._expire_idle(now)
                if self.connection_count() >= self.max_connections:
                    return []
            retry = self._maybe_retry(datagram, address)
            if retry is not None:
                # b"" means a Retry already went out for this client's first
                # flight (a post-quantum ClientHello spans two datagrams).
                return [retry] if retry else []
            connection = self._new_connection(address)
            retry_context = self.__dict__.pop("_retry_context", None)
            if retry_context is not None:
                connection.retry_context = retry_context
                # A valid token proves the address (RFC 9000 section 8.1.3),
                # which lifts the amplification limit for the large
                # post-quantum server flight.
                connection.amplification.validate()
            replies = list(connection.receive_datagram(datagram, address=address))
            if connection.largest_received[LEVEL_INITIAL] < 0:
                # Nothing in the datagram opened with the Initial keys, so
                # it holds no table slot: anyone can send a parseable header.
                return []
            # The client's chosen id routes its first flight; ours routes
            # everything after the handshake tells it which to use.
            self.connections[bytes(key)] = connection
            self.connections[connection.host_cid] = connection
        else:
            replies = list(connection.receive_datagram(datagram, address=address))
        connection.last_activity = now
        # Answers queued while handling this datagram leave in the same reply.
        replies.extend(connection.drain_outbound())
        if connection.closed:
            self._drop(connection)
        return replies

    def _maybe_retry(self, datagram, address):
        """Answer an unvalidated Initial with a Retry, or None to proceed."""
        if not self.require_address_validation or not is_long_header(datagram[0]):
            return None
        try:
            header = parse_long_header(datagram)
        except (ValueError, IndexError):
            return None  # Malformed (QuicPacketError is a ValueError): let it be dropped later.
        if header.packet_type != PACKET_INITIAL:
            return None
        if header.token:
            original = self.addresses.validate(header.token, address)
            if original is not None:
                # Already proved; let the handshake run, and remember which
                # ids the transport parameters must vouch for.
                self._retry_context = (bytes(original), bytes(header.destination_cid))
                return None

        recent = self.__dict__.setdefault("_recent_retries", {})
        now = time.monotonic()
        marker = (tuple(address), bytes(header.destination_cid))
        if now - recent.get(marker, -60.0) < 10.0:
            return b""
        if len(recent) > 4096:
            for stale in [k for k, t in recent.items() if now - t >= 10.0]:
                del recent[stale]
        recent[marker] = now
        token = self.addresses.issue(address, header.destination_cid)
        new_cid = new_connection_id(8)
        body = build_retry(header.version, header.source_cid, new_cid, token, b"")
        packet = body + retry_integrity_tag(header.destination_cid, body)
        self.retries_sent += 1
        return packet

    def _new_connection(self, address):
        material = self._material()
        private_key = load_private_key_pem(
            material.private_key_pem, password=getattr(material, "key_password", None)
        )
        connection = QuicConnection(
            certificate_chain_der(material),
            private_key,
            alpn_protocols=("h3",),
            client_address=address,
            on_stream_data=self._on_stream_data,
            client_trust=self._client_trust(),
            require_client_certificate=bool(getattr(self.tls, "require_client_cert", False)),
            key_exchange=self.key_exchange,
            cipher_suites=self.cipher_suites,
        )
        connection.on_outbound = self._wake
        # RFC 9114 section 6.2.1: the server opens a control stream carrying
        # SETTINGS, which is where a client learns CONNECT is allowed.
        connection.queue_stream_data(CONTROL_STREAM_ID, http3.build_control_stream(), fin=False)
        return connection

    def _client_trust(self):
        """Mutual TLS: the CAs client certificates must chain to, or None.

        Taken from the TLS provider's ``client_ca_pem`` (a
        :class:`~wsbuilder.CertificateManager` built with ``client_ca_pem``),
        the same setting that turns on client certificates over TCP.
        """
        pem = getattr(self.tls, "client_ca_pem", None)
        if not pem:
            return None
        cached = getattr(self, "_client_trust_cache", None)
        if cached is not None and cached[0] == pem:
            return cached[1]
        from .quic.tls import CertificateTrust

        trust = CertificateTrust.from_pem(pem)
        self._client_trust_cache = (pem, trust)
        return trust

    def _drop(self, connection):
        connection.closed = True
        for key in [k for k, value in self.connections.items() if value is connection]:
            self.connections.pop(key, None)
        # CONNECTION_CLOSE and server shutdown do not deliver a stream FIN.
        # Wake handlers waiting for WebSocket input on those connections.
        for stream in getattr(connection, "h3_streams", {}).values():
            if stream.websocket is not None:
                stream.websocket.push_eof()

    # -- application ---------------------------------------------------

    def _on_stream_data(self, connection, stream_id, data, complete):
        """Feed request bytes into HTTP/3 and answer when the stream ends."""
        if stream_id % 4 == 2 or stream_id % 4 == 3:
            # Unidirectional: control and QPACK streams. We only need to read
            # far enough to ignore them, since our QPACK uses no dynamic table.
            return []
        streams = getattr(connection, "h3_streams", None)
        if streams is None:
            streams = {}
            connection.h3_streams = streams
        stream = streams.get(stream_id)
        if stream is None:
            stream = http3.RequestStream(stream_id, max_body_bytes=self.max_request_body_bytes)
            streams[stream_id] = stream
        if stream.answered and stream.websocket is None:
            return []

        try:
            ready = stream.feed(data, fin=complete)
        except http3.H3Error as e:
            get_log(self.app).warning("http3", f"stream {stream_id}: {e}")
            if stream.websocket is not None:
                stream.websocket.push_eof()
            self._reject_request_stream(connection, stream, e)
            return []

        if stream.body_rejected:
            if not stream.answered:
                from .http import Response

                stream.answered = True
                self._send_response(
                    connection,
                    stream_id,
                    Response.text("Payload Too Large", status=413),
                    send_body=True,
                )
            return []

        if stream.websocket is not None:
            self._pump_websocket(stream)
            return []

        if not stream.answered and stream.headers is not None:
            try:
                extended = http3.is_extended_connect(stream)
            except http3.H3Error as e:
                get_log(self.app).warning("http3", f"malformed request on stream {stream_id}: {e}")
                self._reject_request_stream(connection, stream, e)
                return []
            if extended:
                # RFC 9220: a WebSocket request is answered at once and its
                # stream stays open, so the body is never waited for.
                stream.answered = True
                self._open_websocket(connection, stream)
                return []

        if not ready or stream.answered:
            return []
        stream.answered = True

        tls_meta = _tls_meta(connection)
        peer = getattr(connection, "peer_certificate", None)
        if peer is not None:
            from .quic.tls import describe_certificate

            # Verified against client_ca_pem during the handshake.
            tls_meta["peer_cert"] = describe_certificate(peer)
        try:
            request = http3.build_request(stream, connection.client_address, tls_meta)
        except http3.H3Error as e:
            get_log(self.app).warning("http3", f"malformed request on stream {stream_id}: {e}")
            self._reject_request_stream(connection, stream, e)
            return []
        # The response is queued from the worker; the socket loop sends it.
        self._dispatch_pool.submit(self._dispatch, connection, stream_id, request)
        return []

    @staticmethod
    def _reject_request_stream(connection, stream, error):
        stream.answered = True
        stream.buffer.clear()
        stream.body.clear()
        reset = getattr(connection, "reset_stream", None)
        if callable(reset):
            reset(stream.id, error.code)

    def _dispatch(self, connection, stream_id, request):
        """Run the app for one request on a worker thread and queue the answer."""
        from .http import Response

        try:
            response = self.app.dispatch(request)
        except Exception as e:
            get_log(self.app).exception("http3", f"dispatch failed on stream {stream_id}: {e}", e)
            response = Response.text("Internal Server Error", status=500)
        if connection.closed:
            if getattr(response, "is_stream", False):
                try:
                    close = getattr(response.stream, "close", None)
                    if callable(close):
                        close()
                except Exception as e:
                    get_log(self.app).exception("http3", f"streaming cleanup on stream {stream_id} failed: {e}", e)
            return
        try:
            self._send_response(connection, stream_id, response, send_body=request.method != "HEAD")
        except Exception as e:
            get_log(self.app).exception("http3", f"response failed on stream {stream_id}: {e}", e)

    def _send_response(self, connection, stream_id, response, *, send_body):
        """Queue a response. A streamed body is sent chunk by chunk as it is produced."""
        if (
            not getattr(response, "is_stream", False)
            or not send_body
            or not _status_allows_body(response.status)
        ):
            payload = http3.build_response_frames(response, send_body=send_body)
            connection.queue_stream_data(stream_id, payload, fin=True)
            return

        from .http import _iter_stream_chunks

        try:
            connection.queue_stream_data(
                stream_id,
                http3.encode_headers_frame(http3.build_response_head(response.status, response.headers)),
                fin=False,
            )
        except BaseException:
            _close_response_stream(response)
            raise

        wait_for_room = getattr(connection, "wait_for_send_room", None)

        def pump():
            completed = False
            try:
                for chunk in _iter_stream_chunks(response.stream):
                    if connection.closed:
                        break
                    # Backpressure: a producer faster than the peer (flow
                    # control, congestion window) waits here instead of
                    # queueing without bound.
                    if callable(wait_for_room) and not wait_for_room(
                        stream_id,
                        self.MAX_PENDING_STREAM_BYTES,
                        timeout=self.STREAM_STALL_TIMEOUT_SECONDS,
                    ):
                        get_log(self.app).warning(
                            "http3", f"streaming response on stream {stream_id} stalled; stopping"
                        )
                        break
                    connection.queue_stream_data(stream_id, http3.encode_frame(http3.FRAME_DATA, chunk))
                else:
                    completed = True
            except Exception as e:
                get_log(self.app).exception("http3", f"streaming response on stream {stream_id} failed: {e}", e)
            finally:
                # Closing the producer lets its own cleanup run (for example a
                # realtime client deregistering itself) once the peer is gone.
                try:
                    close = getattr(response.stream, "close", None)
                    if callable(close):
                        close()
                except Exception as e:
                    get_log(self.app).exception("http3", f"streaming cleanup on stream {stream_id} failed: {e}", e)
                finally:
                    reset = getattr(connection, "reset_stream", None)
                    if completed or not callable(reset):
                        connection.queue_stream_data(stream_id, b"", fin=True)
                    else:
                        # A FIN would present the truncated body as complete.
                        reset(stream_id, http3.H3_INTERNAL_ERROR)

        try:
            threading.Thread(target=pump, name=f"http3-stream-{stream_id}", daemon=True).start()
        except BaseException:
            _close_response_stream(response)
            raise

    def _open_websocket(self, connection, stream):
        """Answer an extended CONNECT: accept it onto a route, or refuse it."""
        tls_meta = _tls_meta(connection)
        peer = getattr(connection, "peer_certificate", None)
        if peer is not None:
            from .quic.tls import describe_certificate

            # Verified against client_ca_pem during the handshake.
            tls_meta["peer_cert"] = describe_certificate(peer)
        try:
            request = http3.build_request(stream, connection.client_address, tls_meta)
        except http3.H3Error as e:
            get_log(self.app).warning("http3", f"malformed WebSocket request on stream {stream.id}: {e}")
            connection.queue_stream_data(stream.id, self._refusal(400, "Bad Request"), fin=True)
            return

        route = self.app.ws_routes.get(request.path)
        if route is None:
            connection.queue_stream_data(stream.id, self._refusal(404, "Not Found"), fin=True)
            return
        if request.headers.get("sec-websocket-version", "") != "13":
            connection.queue_stream_data(
                stream.id,
                http3.encode_headers_frame(
                    http3.build_response_head(426, {"sec-websocket-version": "13"})
                ),
                fin=True,
            )
            return

        origin_headers = dict(request.headers)
        origin_headers.setdefault("host", request.headers.get("host", ""))
        if not self.app.websocket_origin_allowed(route, origin_headers, request):
            get_log(self.app).warning(
                "http3", f"refused cross-origin WebSocket: {request.headers.get('origin', '')!r}"
            )
            connection.queue_stream_data(stream.id, self._refusal(403, "Forbidden"), fin=True)
            return

        security = getattr(self.app, "security", None)
        if security is not None:
            decision = security.evaluate(request)
            if not decision.allowed:
                response = decision.to_response()
                security.observe_response(request, response.status)
                self._send_response(connection, stream.id, response, send_body=True)
                return

        subprotocol = self._choose_subprotocol(request, route)
        headers = {"sec-websocket-protocol": subprotocol} if subprotocol else {}
        connection.queue_stream_data(
            stream.id,
            http3.encode_headers_frame(http3.build_response_head(200, headers)),
            fin=False,
        )
        transport = Http3WebSocketStream(connection, stream.id)
        stream.websocket = transport
        self._pump_websocket(stream)

        threading.Thread(
            target=self._run_websocket,
            args=(route, transport, request, subprotocol),
            name=f"http3-ws-{stream.id}",
            daemon=True,
        ).start()

    @staticmethod
    def _refusal(status, text):
        """A complete small response, as the frames for a stream."""
        from .http import Response

        return http3.build_response_frames(Response.text(text, status=status))

    @staticmethod
    def _choose_subprotocol(request, route):
        offered = [item.strip() for item in request.headers.get("sec-websocket-protocol", "").split(",")]
        supported = tuple(route.get("subprotocols", ()) or ())
        for candidate in offered:
            if candidate and candidate in supported:
                return candidate
        return ""

    def _pump_websocket(self, stream):
        """Hand the WebSocket bytes that just arrived to the transport."""
        transport = stream.websocket
        payload = bytes(stream.body)
        stream.body.clear()
        transport.push(payload)
        if stream.finished:
            transport.push_eof()

    @staticmethod
    def _run_websocket(route, transport, request, subprotocol):
        """Run the route's handler over the stream, the way the HTTP/1 path does."""
        from .ws import WebSocket

        ws = WebSocket(
            transport,
            request.client,
            subprotocol,
            request.headers,
            supported_subprotocols=route.get("subprotocols", ()),
            idle_timeout=route.get("idle_timeout", 0.0),
            keepalive_interval=route.get("keepalive_interval", 0.0),
            pong_timeout=route.get("pong_timeout", 0.0),
            auto_pong=route.get("auto_pong", True),
            on_close=route.get("on_close"),
            on_error=route.get("on_error"),
            on_timeout=route.get("on_timeout"),
            io_poll_interval=route.get("io_poll_interval", 1.0),
            ping_payload=route.get("ping_payload", b""),
            max_frame_bytes=route.get("max_frame_bytes"),
            max_message_bytes=route.get("max_message_bytes"),
        )
        try:
            route["handler"](ws, request)
        except Exception as e:
            get_log().exception("ws", f"handler error over HTTP/3: {e}", e)
        finally:
            transport.close()

    def describe(self):
        return {
            "protocol": "HTTP/3",
            "address": f"{self.server_address[0]}:{self.server_address[1]}",
            "connections": len({id(c) for c in self.connections.values()}),
            "alt_svc": alt_svc_header(self.server_address[1]),
            "address_validation": self.require_address_validation,
            "key_exchange": self.key_exchange if isinstance(self.key_exchange, str) else [
                group_name(g) for g in self.key_exchange
            ],
            "post_quantum_connections": sum(
                1 for c in {id(c): c for c in self.connections.values()}.values() if c.post_quantum
            ),
            "retries_sent": self.retries_sent,
            "recovery": [
                c.recovery.describe()
                for c in {id(c): c for c in self.connections.values()}.values()
            ],
        }


def install_http3(app, tls, host="0.0.0.0", port=0, attr_name="http3", **options):
    """Attach an :class:`Http3Server` to an app without starting it.

    ``options`` go to :class:`Http3Server` (``key_exchange``,
    ``cipher_suites``, ``require_address_validation``...).
    """
    server = Http3Server(host, port, app, tls, **options)
    setattr(app, str(attr_name or "http3"), server)
    return server


__all__ = [
    "Http3Server",
    "alt_svc_header",
    "certificate_chain_der",
    "install_http3",
]
