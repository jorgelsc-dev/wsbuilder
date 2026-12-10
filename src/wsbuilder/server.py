import errno
import signal
import socket
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .http import Request, Response, parse_http_request, send_http_response
from .http1 import (
    BufferedReader,
    connection_header_value,
    read_chunked_body,
    should_keep_alive,
)
from .http2 import CONNECTION_PREFACE as HTTP2_PREFACE
from .logs import get_log
from .ws import _websocket_handshake_error_response, handshake_websocket_with_options, is_ws_request


class _ReaderWriter:
    """Reads through the connection's buffer, writes straight to the socket."""

    __slots__ = ("_reader", "_conn")

    def __init__(self, reader, conn):
        self._reader = reader
        self._conn = conn

    def recv(self, size):
        return self._reader.recv(size)

    def sendall(self, payload):
        return self._conn.sendall(payload)

    def __getattr__(self, name):
        # Timeouts, close and peer details still belong to the socket.
        return getattr(self._conn, name)


def _first_set(*values):
    for value in values:
        if value is not None:
            return value
    return None


class HTTPServer:
    MAX_CONNECTION_WORKERS = 64
    MAX_REQUEST_HEADER_BYTES = 64 * 1024
    MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024
    ACCEPT_TIMEOUT_SECONDS = 0.5
    ACQUIRE_WORKER_TIMEOUT_SECONDS = 1.0
    REQUEST_READ_TIMEOUT_SECONDS = 10.0
    #: How long a reused connection waits for the next request line.
    KEEPALIVE_TIMEOUT_SECONDS = 5.0
    #: Requests served per connection; 0 means unlimited, 1 disables reuse.
    MAX_KEEPALIVE_REQUESTS = 100
    #: Answer HTTP/2 over ALPN and to a cleartext preface.
    ENABLE_HTTP2 = True
    #: Concurrent HTTP/2 streams advertised in SETTINGS.
    MAX_CONCURRENT_STREAMS = 100
    #: How long shutdown waits for in-flight connections before giving up.
    GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 10.0
    #: Stop gracefully on SIGTERM when serving from the main thread.
    HANDLE_SIGTERM = True
    #: WebSocket frame/message ceilings; None keeps the ``wsbuilder.ws``
    #: defaults. A route's own ``max_*_bytes`` wins over these.
    MAX_WS_FRAME_BYTES = None
    MAX_WS_MESSAGE_BYTES = None
    #: Open WebSocket connections. An upgraded connection gives its HTTP
    #: worker slot back, so long-lived sockets cannot starve plain requests;
    #: handshakes beyond this budget are answered 503.
    MAX_WS_CONNECTIONS = 1024
    #: Handler threads shared by every HTTP/2 connection of this server.
    MAX_HTTP2_HANDLER_THREADS = 64
    #: ``Retry-After`` sent with the 503 for connections over capacity.
    OVERLOAD_RETRY_AFTER_SECONDS = 1

    #: Constructor keyword -> (attribute it overrides, type, smallest value).
    LIMIT_OPTIONS = {
        "max_connection_workers": ("MAX_CONNECTION_WORKERS", int, 1),
        "max_request_header_bytes": ("MAX_REQUEST_HEADER_BYTES", int, 1),
        "max_request_body_bytes": ("MAX_REQUEST_BODY_BYTES", int, 0),
        "request_read_timeout": ("REQUEST_READ_TIMEOUT_SECONDS", float, 0.001),
        "keepalive_timeout": ("KEEPALIVE_TIMEOUT_SECONDS", float, 0.001),
        "max_keepalive_requests": ("MAX_KEEPALIVE_REQUESTS", int, 0),
        "max_concurrent_streams": ("MAX_CONCURRENT_STREAMS", int, 1),
        "graceful_shutdown_timeout": ("GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS", float, 0.0),
        "max_ws_frame_bytes": ("MAX_WS_FRAME_BYTES", int, 1),
        "max_ws_message_bytes": ("MAX_WS_MESSAGE_BYTES", int, 1),
        "max_ws_connections": ("MAX_WS_CONNECTIONS", int, 1),
        "max_http2_handler_threads": ("MAX_HTTP2_HANDLER_THREADS", int, 1),
    }

    def __init__(self, host, port, app, ssl_context=None, **limits):
        """Bind ``app`` to ``host:port``.

        ``limits`` take the keywords in ``LIMIT_OPTIONS`` and override the
        matching class attribute for this server only; ``None`` keeps it.
        """
        self._apply_limits(limits)
        self.host = host
        self.port = port
        self.app = app
        self._sock = None
        self.ssl_context = ssl_context
        self._stop = threading.Event()
        self._serving = threading.Event()
        self._workers = set()
        self._workers_lock = threading.Lock()
        self._local = threading.local()
        self._ws_limiter = threading.BoundedSemaphore(self.MAX_WS_CONNECTIONS)
        self._http2_pool = None
        self._http2_pool_lock = threading.Lock()
        self.server_address = (host, port)

    def _apply_limits(self, limits):
        unknown = sorted(set(limits) - set(self.LIMIT_OPTIONS))
        if unknown:
            raise TypeError(f"unknown HTTPServer limit(s): {', '.join(unknown)}")
        for name, value in limits.items():
            if value is None:
                continue
            attribute, kind, minimum = self.LIMIT_OPTIONS[name]
            if isinstance(value, bool):
                raise TypeError(f"{name} must be a number, not a bool")
            converted = kind(value)
            if converted < minimum:
                raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
            setattr(self, attribute, converted)

    def stop(self):
        """Ask a running ``serve_forever`` loop to finish accepting.

        Connections already being served finish their current request and
        are then closed; ``serve_forever`` waits for them, up to
        ``GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS``, before closing the app.
        """
        self._stop.set()

    def active_connections(self):
        """Number of connections currently held by a worker thread."""
        with self._workers_lock:
            return len(self._workers)

    def _install_sigterm_handler(self):
        """Route SIGTERM to ``stop``; return the previous handler to restore."""
        if not self.HANDLE_SIGTERM or threading.current_thread() is not threading.main_thread():
            return None

        def _on_sigterm(_signum, _frame):
            get_log(self.app).info("shutdown", "SIGTERM received. stopping server...")
            self.stop()

        try:
            return signal.signal(signal.SIGTERM, _on_sigterm)
        except (ValueError, OSError):
            return None

    def _drain_workers(self):
        """Wait for in-flight connections; return how many were still open."""
        deadline = time.monotonic() + max(0.0, float(self.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS))
        with self._workers_lock:
            pending = list(self._workers)
        if pending:
            get_log(self.app).info("shutdown", f"waiting for {len(pending)} open connection(s)...")
        for worker in pending:
            worker.join(max(0.0, deadline - time.monotonic()))
        return self.active_connections()

    def wait_until_serving(self, timeout=None):
        """Block until the listening socket is bound, for callers/tests."""
        return self._serving.wait(timeout)

    def _create_listening_socket(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(128)
        s.settimeout(self.ACCEPT_TIMEOUT_SECONDS)
        return s

    def serve_forever(self):
        for hook in self.app.startup_hooks:
            try:
                hook()
            except Exception as e:
                get_log(self.app).exception("startup", f"error: {e}", e)

        s = self._create_listening_socket()
        self._sock = s
        self.server_address = s.getsockname()[:2]
        scheme = "https" if self.ssl_context else "http"
        host, port = self.server_address
        get_log(self.app).info("server", f"listening on {scheme}://{host}:{port}/")
        worker_limiter = threading.BoundedSemaphore(self.MAX_CONNECTION_WORKERS)
        interrupted = False
        previous_sigterm = self._install_sigterm_handler()
        self._serving.set()
        try:
            while not self._stop.is_set():
                try:
                    conn, addr = s.accept()
                except TimeoutError:
                    continue
                except OSError as e:
                    # Transient accept failures (dropped handshake, fd
                    # exhaustion, ...) must not take the whole server down.
                    if self._stop.is_set():
                        break
                    get_log(self.app).warning("accept", f"error: {e}")
                    if e.errno in (errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM):
                        # Out of descriptors or memory: accept() fails again
                        # at once, so retrying immediately only spins a core
                        # and floods the log until a connection closes.
                        self._stop.wait(self.ACCEPT_BACKOFF_SECONDS)
                    continue
                acquired = worker_limiter.acquire(timeout=self.ACQUIRE_WORKER_TIMEOUT_SECONDS)
                if not acquired:
                    self._refuse_overloaded(conn, addr)
                    continue
                t = threading.Thread(
                    target=self._handle_conn_with_release,
                    args=(conn, addr, worker_limiter),
                    name=f"framework-http-{addr[0]}:{addr[1]}",
                    daemon=True,
                )
                with self._workers_lock:
                    self._workers.add(t)
                t.start()
        except KeyboardInterrupt:
            interrupted = True
            get_log(self.app).info("shutdown", "interrupted by user (Ctrl+C). stopping server...")
        finally:
            self._stop.set()
            self._serving.clear()
            s.close()
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
            remaining = self._drain_workers()
            with self._http2_pool_lock:
                pool, self._http2_pool = self._http2_pool, None
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if remaining:
                get_log(self.app).warning("shutdown", f"{remaining} connection(s) still open after timeout")
            try:
                if hasattr(self.app, "close"):
                    self.app.close()
            except Exception as e:
                get_log(self.app).exception("shutdown", f"app.close() error: {e}", e)
            if interrupted:
                get_log(self.app).info("shutdown", "server stopped.")

    def _refuse_overloaded(self, conn, addr):
        """Tell a client over capacity to come back later, then close.

        A plain-text 503 is only meaningful without TLS: over TLS the client
        expects a handshake, so the connection is simply closed.
        """
        metrics = getattr(self.app, "metrics", None)
        if metrics:
            metrics.error("server", "connection refused: no worker available")
        get_log(self.app).warning("server", f"over capacity, refusing {addr}")
        try:
            if not self.ssl_context:
                conn.settimeout(0.5)
                body = b"Service Unavailable"
                conn.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: text/plain; charset=utf-8\r\n"
                    + f"Retry-After: {int(self.OVERLOAD_RETRY_AFTER_SECONDS)}\r\n".encode()
                    + f"Content-Length: {len(body)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + body
                )
                conn.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # The client left, or its buffer is full: closing is all that is left.
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_conn_with_release(self, conn, addr, limiter):
        metrics = getattr(self.app, "metrics", None)
        if metrics:
            metrics.tcp_connection_open()
        slot = _WorkerSlot(limiter)
        self._local.slot = slot
        try:
            self.handle_conn(conn, addr)
        finally:
            self._local.slot = None
            if metrics:
                metrics.tcp_connection_close()
            with self._workers_lock:
                self._workers.discard(threading.current_thread())
            slot.release()

    def _serve_websocket(self, ws_route, reader, conn, addr, headers, request, path, metrics, security, started):
        """Complete the upgrade and run the route's handler until it returns.

        The connection gives its HTTP worker slot back first: a WebSocket may
        stay open for hours and is bounded by ``MAX_WS_CONNECTIONS`` instead.
        """
        ws = handshake_websocket_with_options(
            _ReaderWriter(reader, conn),
            addr,
            headers,
            supported_subprotocols=ws_route.get("subprotocols", ()),
            idle_timeout=ws_route.get("idle_timeout", 0.0),
            keepalive_interval=ws_route.get("keepalive_interval", 0.0),
            pong_timeout=ws_route.get("pong_timeout", 0.0),
            auto_pong=ws_route.get("auto_pong", True),
            on_close=ws_route.get("on_close"),
            on_error=ws_route.get("on_error"),
            on_timeout=ws_route.get("on_timeout"),
            io_poll_interval=ws_route.get("io_poll_interval", 1.0),
            ping_payload=ws_route.get("ping_payload", b""),
            max_frame_bytes=_first_set(ws_route.get("max_frame_bytes"), self.MAX_WS_FRAME_BYTES),
            max_message_bytes=_first_set(
                ws_route.get("max_message_bytes"), self.MAX_WS_MESSAGE_BYTES
            ),
        )
        if not ws:
            if metrics:
                elapsed = (time.time() - started) * 1000.0
                metrics.error("ws_handshake", "failed")
                metrics.http_response_sent(
                    request.method,
                    request.path,
                    400,
                    body_size=0,
                    duration_ms=elapsed,
                )
            if security:
                security.observe_response(request, 400)
            return False
        if metrics:
            metrics.ws_opened(path)
            elapsed = (time.time() - started) * 1000.0
            metrics.http_response_sent(
                request.method,
                request.path,
                101,
                body_size=0,
                duration_ms=elapsed,
            )
        if security:
            security.observe_response(request, 101)
        slot = getattr(self._local, "slot", None)
        if slot is not None:
            slot.release()
        try:
            ws_route["handler"](ws, request)
        except Exception as e:
            get_log(self.app).exception("ws", f"handler error: {e}", e)
            if metrics:
                metrics.error("ws_handler", e)
        finally:
            if metrics:
                metrics.ws_closed(path)
        return False

    def http2_handler_pool(self):
        """The handler pool shared by this server's HTTP/2 connections."""
        with self._http2_pool_lock:
            if self._http2_pool is None:
                self._http2_pool = ThreadPoolExecutor(
                    max_workers=int(self.MAX_HTTP2_HANDLER_THREADS),
                    thread_name_prefix="http2-handler",
                )
            return self._http2_pool

    def _reuse_allowed(self):
        # A draining server answers in-flight requests with Connection: close.
        return self.MAX_KEEPALIVE_REQUESTS != 1 and not self._stop.is_set()

    def _resolve_ssl_context(self):
        """Resolve the TLS context for one connection.

        Taking a manager or a callable here, rather than one fixed context, is
        what lets a rotating certificate reach new connections without
        restarting the server.
        """
        source = self.ssl_context
        if source is None:
            return None
        provider = getattr(source, "ssl_context", None)
        if callable(provider):
            return provider()
        if callable(source):
            return source()
        return source

    def handle_conn(self, conn, addr):
        try:
            context = self._resolve_ssl_context()
        except Exception as e:
            # A failed rotation (expired authority, unreachable store) must
            # refuse the connection, not kill the worker and strand the socket.
            get_log(self.app).warning("tls", f"could not resolve a context for {addr}: {e}")
            metrics = getattr(self.app, "metrics", None)
            if metrics:
                metrics.error("tls_context", e)
            try:
                conn.close()
            except OSError:
                pass
            return
        # Accepted sockets block forever by default; bound the handshake and
        # the HTTP/2 preface sniff the same way as the first request read.
        try:
            conn.settimeout(self.REQUEST_READ_TIMEOUT_SECONDS)
        except OSError:
            pass
        try:
            # Responses are written whole, or chunk by chunk on purpose:
            # holding small segments back (Nagle) only adds latency here.
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except (OSError, AttributeError):
            pass
        tls_meta = {
            "enabled": context is not None,
            "peer_cert": None,
            "cipher": None,
            "version": None,
        }
        if context is not None:
            try:
                conn = context.wrap_socket(conn, server_side=True)
                conn.settimeout(self.REQUEST_READ_TIMEOUT_SECONDS)
                tls_meta["peer_cert"] = conn.getpeercert()
                tls_meta["cipher"] = conn.cipher()
                tls_meta["version"] = conn.version()
                group_of = getattr(conn, "group", None)
                if callable(group_of):
                    # Python builds that report the key exchange group say
                    # whether it was post-quantum (X25519MLKEM768 and others).
                    group = group_of()
                    tls_meta["key_exchange"] = group
                    tls_meta["post_quantum"] = bool(group and "MLKEM" in str(group).upper())
            except ssl.SSLError as e:
                get_log(self.app).warning("tls", f"handshake error from {addr}: {e}")
                try:
                    conn.close()
                except OSError:
                    pass
                return
            except Exception as e:
                get_log(self.app).warning("tls", f"wrap error from {addr}: {e}")
                try:
                    conn.close()
                except OSError:
                    pass
                return
        with conn:
            reader = BufferedReader(conn)
            if self._negotiated_http2(conn, reader):
                self._serve_http2(conn, reader, addr, tls_meta)
                return
            served = 0
            while True:
                if served:
                    # Idle time between requests is cheaper to give up than a
                    # first read, so a reused connection waits less. Only the
                    # wait for the next request's first bytes uses it; an idle
                    # connection is closed without a 408.
                    try:
                        conn.settimeout(self.KEEPALIVE_TIMEOUT_SECONDS)
                        reader.wait_for_data()
                    except (ConnectionError, OSError):
                        return
                try:
                    keep_alive = self._serve_one_request(reader, conn, addr, tls_meta)
                except (ConnectionError, OSError):
                    return
                served += 1
                if not keep_alive:
                    return
                if 0 < self.MAX_KEEPALIVE_REQUESTS <= served:
                    return
                if self._stop.is_set():
                    return

    def _negotiated_http2(self, conn, reader):
        """Decide whether this connection speaks HTTP/2.

        Over TLS the answer comes from ALPN. In the clear there is no
        negotiation, so RFC 9113 section 3.3 has the client simply open with
        the connection preface; peeking for it costs one buffered read.
        """
        if not self.ENABLE_HTTP2:
            return False
        selected = getattr(conn, "selected_alpn_protocol", None)
        if callable(selected):
            try:
                if selected() == "h2":
                    return True
            except (OSError, ValueError, AttributeError):
                pass  # Not negotiated (or not a TLS socket): fall back to the preface.
        try:
            return reader.starts_with(HTTP2_PREFACE)
        except (ConnectionError, OSError):
            return False

    def _serve_http2(self, conn, reader, addr, tls_meta):
        from .http2 import Http2Connection

        metrics = getattr(self.app, "metrics", None)
        connection = Http2Connection(
            reader,
            self.app,
            tls=tls_meta,
            client_address=addr,
            max_streams=self.MAX_CONCURRENT_STREAMS,
            max_body_bytes=self.MAX_REQUEST_BODY_BYTES,
            max_header_bytes=self.MAX_REQUEST_HEADER_BYTES,
            handler_pool=self.http2_handler_pool(),
        )
        # The reader already owns any bytes read while sniffing, and writes
        # still go straight to the socket.
        connection.conn = _ReaderWriter(reader, conn)
        try:
            connection.serve()
        except Exception as e:
            get_log(self.app).warning("http2", f"connection error from {addr}: {e}")
            if metrics:
                metrics.error("http2", e)

    #: Pause after accept() fails for lack of descriptors or memory.
    ACCEPT_BACKOFF_SECONDS = 0.1

    #: Upper bound on the time spent draining an unread body before closing.
    LINGER_TIMEOUT_SECONDS = 2.0

    def _linger_close(self, conn, reader):
        """Drain what the client still sends before the socket is closed.

        Closing with unread request bytes makes the kernel answer with RST,
        which can destroy a response the client has not read yet. The write
        side is shut first, then incoming bytes are discarded until EOF, the
        linger timeout, or about one maximum body has been read.
        """
        reader.set_deadline(None)
        shutdown = getattr(conn, "shutdown", None)
        if not callable(shutdown):
            return  # Not a socket (a test double, for instance): nothing to drain.
        try:
            shutdown(socket.SHUT_WR)
        except (OSError, ValueError):
            pass
        deadline = time.monotonic() + self.LINGER_TIMEOUT_SECONDS
        budget = self.MAX_REQUEST_BODY_BYTES + self.MAX_REQUEST_HEADER_BYTES
        drained = 0
        while drained <= budget:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                conn.settimeout(remaining)
                chunk = conn.recv(65536)
            except (OSError, ValueError):
                return
            if not chunk:
                return
            drained += len(chunk)

    def _send_early_response(self, request, response, started, metrics, security, conn):
        """Answer before the body is read; the connection is not reused."""
        send_body = request.method != "HEAD"
        response.headers.setdefault("Connection", "close")
        send_http_response(conn, response, send_body=send_body, version=request.version)
        if metrics:
            metrics.http_request_started(request.method, request.path, body_size=0)
            metrics.http_response_sent(
                request.method,
                request.path,
                response.status,
                body_size=len(response.body) if send_body and not response.is_stream else 0,
                duration_ms=(time.time() - started) * 1000.0,
            )
        if security:
            security.observe_response(request, response.status)

    def _serve_one_request(self, reader, conn, addr, tls_meta):
        """Serve one message. Returns True when the connection may be reused."""
        metrics = getattr(self.app, "metrics", None)
        security = getattr(self.app, "security", None)
        try:
            conn.settimeout(self.REQUEST_READ_TIMEOUT_SECONDS)
        except OSError:
            pass
        # REQUEST_READ_TIMEOUT_SECONDS bounds the whole header block and body,
        # not each recv, so a client trickling bytes cannot hold the worker.
        reader.set_deadline(time.monotonic() + self.REQUEST_READ_TIMEOUT_SECONDS)
        try:
            return self._serve_one_request_with_deadline(reader, conn, addr, tls_meta, metrics, security)
        finally:
            reader.set_deadline(None)

    def _serve_one_request_with_deadline(self, reader, conn, addr, tls_meta, metrics, security):
        try:
            req = parse_http_request(
                reader,
                max_header_bytes=self.MAX_REQUEST_HEADER_BYTES,
            )
        except TimeoutError:
            send_http_response(conn, Response.text("Request Timeout", status=408))
            # The client may still be sending: drain before closing, or the
            # kernel answers its bytes with RST and the 408 is lost.
            self._linger_close(conn, reader)
            return False
        except ValueError as e:
            message = str(e).lower()
            if "too large" in message:
                status = 431
            elif "unsupported http version" in message:
                status = 505
            else:
                status = 400
            send_http_response(conn, Response.text(str(e), status=status))
            self._linger_close(conn, reader)
            return False
        if not req:
            return False

        headers = req["headers"]
        # Anything read past the header block belongs to this body, or to the
        # next pipelined request; the reader owns it either way.
        reader.unread(req["remainder"])
        body = b""
        transfer_encoding = headers.get("transfer-encoding", "").strip()
        content_length = headers.get("content-length")
        expectation = headers.get("expect", "").strip().lower()

        if transfer_encoding and content_length is not None:
            send_http_response(
                conn,
                Response.text(
                    "Content-Length and Transfer-Encoding cannot be combined",
                    status=400,
                ),
            )
            return False
        chunked_request = False
        if transfer_encoding:
            codings = [
                coding.strip().lower()
                for coding in transfer_encoding.split(",")
                if coding.strip()
            ]
            # chunked must be the final coding, and it is the only one this
            # server applies; gzip/deflate request bodies stay unsupported.
            if codings != ["chunked"]:
                send_http_response(
                    conn,
                    Response.text(
                        f"Unsupported Transfer-Encoding: {transfer_encoding}",
                        status=501,
                    ),
                )
                return False
            chunked_request = True
        if expectation and expectation != "100-continue":
            send_http_response(
                conn,
                Response.text("Expectation Failed", status=417),
            )
            return False
        if expectation and content_length is None and not chunked_request:
            send_http_response(
                conn,
                Response.text(
                    "100-continue requires Content-Length",
                    status=417,
                ),
            )
            return False

        raw_path = req["path"]
        path, _, query = raw_path.partition("?")
        started = time.time()
        try:
            request = Request(
                method=req["method"],
                path=path,
                query_string=query,
                headers=headers,
                body=b"",
                client=addr,
                tls=tls_meta,
                version=req["version"],
            )
        except (TypeError, ValueError) as e:
            send_http_response(
                conn,
                Response.text(f"Invalid request target: {e}", status=400),
            )
            return False

        # Security is decided on the headers alone, before 100 Continue and
        # before the body is read; dispatch() then skips the evaluation.
        security_check = getattr(self.app, "security_response", None)
        if callable(security_check):
            denied = security_check(request)
            if denied is not None:
                self._send_early_response(request, denied, started, metrics, security, conn)
                if chunked_request or (content_length not in (None, "") and content_length.strip("0")):
                    self._linger_close(conn, reader)
                return False

        trailers = {}
        if chunked_request:
            if expectation == "100-continue":
                try:
                    conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
                except (ConnectionError, OSError):
                    return False
            try:
                body, trailers = read_chunked_body(
                    reader,
                    max_body_bytes=self.MAX_REQUEST_BODY_BYTES,
                )
            except TimeoutError:
                send_http_response(conn, Response.text("Request Timeout", status=408))
                self._linger_close(conn, reader)
                return False
            except (ConnectionError, OSError):
                send_http_response(
                    conn,
                    Response.text("Incomplete Request Body", status=400),
                )
                return False
            except ValueError as e:
                status = 413 if "Too Large" in str(e) else 400
                send_http_response(conn, Response.text(str(e), status=status))
                if status == 413:
                    self._linger_close(conn, reader)
                return False
        elif content_length is not None:
            if not content_length or any(
                char < "0" or char > "9"
                for char in content_length
            ):
                send_http_response(conn, Response.text("Invalid Content-Length", status=400))
                return False
            # Compare digit counts first: int() refuses very long decimal
            # strings, and any length longer than the ceiling is too large.
            significant = content_length.lstrip("0")
            if len(significant) > len(str(self.MAX_REQUEST_BODY_BYTES)):
                send_http_response(
                    conn,
                    Response.text("Payload Too Large", status=413),
                )
                self._linger_close(conn, reader)
                return False
            cl = int(significant or "0")
            if cl < 0:
                send_http_response(conn, Response.text("Invalid Content-Length", status=400))
                return False
            if cl > self.MAX_REQUEST_BODY_BYTES:
                send_http_response(
                    conn,
                    Response.text("Payload Too Large", status=413),
                )
                self._linger_close(conn, reader)
                return False
            if expectation == "100-continue" and cl > 0:
                try:
                    conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
                except (ConnectionError, OSError):
                    return False
            try:
                body = reader.read_exactly(cl)
            except TimeoutError:
                send_http_response(conn, Response.text("Request Timeout", status=408))
                self._linger_close(conn, reader)
                return False
            except (ConnectionError, OSError):
                send_http_response(
                    conn,
                    Response.text("Incomplete Request Body", status=400),
                )
                return False

        request.body = body
        request.trailers = dict(trailers or {})
        # The request is complete: later reads (a WebSocket) are not bounded
        # by the request deadline but by the per-read timeout again.
        reader.set_deadline(None)
        try:
            conn.settimeout(self.REQUEST_READ_TIMEOUT_SECONDS)
        except OSError:
            pass
        if metrics:
            metrics.http_request_started(
                request.method,
                request.path,
                body_size=len(request.body),
            )

        ws_request = is_ws_request(headers)
        if ws_request and (
            request.method != "GET" or req["version"] != "HTTP/1.1"
        ):
            response = Response.text(
                "WebSocket upgrade requires GET over HTTP/1.1",
                status=405,
                headers={"Allow": "GET"},
            )
            send_http_response(
                conn,
                response,
                send_body=request.method != "HEAD",
            )
            if metrics:
                elapsed = (time.time() - started) * 1000.0
                metrics.http_response_sent(
                    request.method,
                    request.path,
                    response.status,
                    body_size=(
                        len(response.body)
                        if request.method != "HEAD"
                        else 0
                    ),
                    duration_ms=elapsed,
                )
            if security:
                security.observe_response(request, response.status)
            return False

        if ws_request and security and not getattr(request, "security_evaluated", False):
            # Apps without security_response() still get the upgrade checked.
            decision = security.evaluate(request)
            if not decision.allowed:
                response = decision.to_response()
                send_http_response(
                    conn,
                    response,
                    send_body=request.method != "HEAD",
                )
                if metrics:
                    elapsed = (time.time() - started) * 1000.0
                    metrics.http_response_sent(
                        request.method,
                        request.path,
                        response.status,
                        body_size=len(response.body),
                        duration_ms=elapsed,
                    )
                security.observe_response(request, response.status)
                return False

        if ws_request:
            ws_route = self.app.ws_routes.get(path)
            if not ws_route:
                response = Response.text("Not Found", status=404)
                send_http_response(
                    conn,
                    response,
                    send_body=request.method != "HEAD",
                )
                if metrics:
                    elapsed = (time.time() - started) * 1000.0
                    metrics.http_response_sent(
                        request.method,
                        request.path,
                        response.status,
                        body_size=len(response.body),
                        duration_ms=elapsed,
                    )
                if security:
                    security.observe_response(request, response.status)
                return False
            handshake_error = _websocket_handshake_error_response(headers)
            if handshake_error is None and not self.app.websocket_origin_allowed(
                ws_route, headers, request
            ):
                get_log(self.app).warning(
                    "ws", f"refused cross-origin WebSocket from {addr}: {headers.get('origin', '')!r}"
                )
                handshake_error = Response.text("Forbidden: WebSocket origin not allowed", status=403)
            ws_reserved = False
            if handshake_error is None:
                ws_reserved = self._ws_limiter.acquire(blocking=False)
                if not ws_reserved:
                    handshake_error = Response.text(
                        "Service Unavailable: too many WebSocket connections",
                        status=503,
                        headers={"Retry-After": str(int(self.OVERLOAD_RETRY_AFTER_SECONDS))},
                    )
            if handshake_error is not None:
                send_http_response(
                    conn,
                    handshake_error,
                    send_body=request.method != "HEAD",
                )
                if metrics:
                    elapsed = (time.time() - started) * 1000.0
                    metrics.error("ws_handshake", handshake_error.status)
                    metrics.http_response_sent(
                        request.method,
                        request.path,
                        handshake_error.status,
                        body_size=len(handshake_error.body),
                        duration_ms=elapsed,
                    )
                if security:
                    security.observe_response(request, handshake_error.status)
                return False
            # Frames that arrived with the upgrade request are already in the
            # reader's buffer, so the WebSocket must read through it.
            try:
                return self._serve_websocket(
                    ws_route, reader, conn, addr, headers, request, path, metrics, security, started
                )
            finally:
                self._ws_limiter.release()

        try:
            response = self.app.dispatch(request)
        except Exception as e:
            if metrics:
                elapsed = (time.time() - started) * 1000.0
                metrics.error("http_dispatch", e)
                metrics.http_response_sent(
                    request.method,
                    request.path,
                    500,
                    body_size=0,
                    duration_ms=elapsed,
                )
            if security:
                security.observe_response(request, 500)
            send_http_response(conn, Response.text("Internal Server Error", status=500))
            return False

        send_body = request.method != "HEAD"
        keep_alive = should_keep_alive(
            request.version,
            headers,
            response,
            send_body=send_body,
            server_allows=self._reuse_allowed(),
        )
        explicit = connection_header_value(request.version, keep_alive)
        if explicit is not None:
            response.headers.setdefault("Connection", explicit)

        try:
            sent = send_http_response(
                conn,
                response,
                send_body=send_body,
                keep_alive=keep_alive,
                version=request.version,
            )
            if sent is False:
                # An incomplete response cannot frame another request's reply.
                if metrics:
                    metrics.error("http_response", "response write failed")
                    metrics.http_request_aborted()
                return False
        except ValueError as e:
            if metrics:
                metrics.error("http_response", e)
            response = Response.text("Internal Server Error", status=500)
            keep_alive = False
            send_http_response(
                conn,
                response,
                send_body=send_body,
            )
        if metrics:
            elapsed = (time.time() - started) * 1000.0
            body_size = (
                0
                if response.is_stream or request.method == "HEAD"
                else len(response.body)
            )
            metrics.http_response_sent(
                request.method,
                request.path,
                response.status,
                body_size=body_size,
                duration_ms=elapsed,
            )
        if security:
            security.observe_response(request, response.status)
        return keep_alive


class _WorkerSlot:
    """One worker-limiter permit that can be given back early, exactly once."""

    __slots__ = ("_limiter", "_released", "_lock")

    def __init__(self, limiter):
        self._limiter = limiter
        self._released = False
        self._lock = threading.Lock()

    def release(self):
        with self._lock:
            if self._released:
                return
            self._released = True
        self._limiter.release()
