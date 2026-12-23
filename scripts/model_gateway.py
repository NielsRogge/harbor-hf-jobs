"""Authenticated front for a model server on 127.0.0.1, for a tunnel to point at. Stdlib only.

    MODEL_RELAY_TOKEN=... python3 scripts/model_gateway.py PORT UPSTREAM_PORT

In-sandbox agents (Pi) reach a model on a Mac through a tunnel, and anyone can call a tunnel's URL. So the
tunnel ends here, not at the model server: this passes on only GET /v1/models and POST /v1/chat/completions,
and only with "Authorization: Bearer $MODEL_RELAY_TOKEN". The server's admin and status pages stay local.

While a streamed reply is silent (a long prompt can take minutes to read), an SSE comment goes out every
GATEWAY_HEARTBEAT seconds (default 20), because tunnels cut connections that stay idle. If the server fails
after that has started, the error is sent as an SSE error event, since the 200 status is already out.
"""

import hmac
import http.client
import http.server
import json
import os
import queue
import socket
import sys
import threading

ALLOWED = {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}
MAX_BODY = 256 * 1024 * 1024
UPSTREAM_TIMEOUT = 900  # seconds without a byte from the server, as relay.py


def make_server(port: int, upstream_port: int, token: str, heartbeat: float = 20.0):
    if not token:
        raise SystemExit("model_gateway: set MODEL_RELAY_TOKEN")
    expected = b"Bearer " + token.encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 120  # a client that stops sending its request

        def log_message(self, *a):
            pass

        def _reply(self, status, message):
            body = json.dumps({"error": {"message": f"{status} {message}"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _start(self, status, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

        def _chunk(self, data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def handle_one(self):
            # Checked before the body is read; the connection closes after every reply.
            if not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), expected):
                return self._reply(401, "Unauthorized")
            if (self.command, self.path) not in ALLOWED:
                return self._reply(403, "Forbidden")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._reply(413, "Bad Content-Length")
            body = self.rfile.read(n) if n else None
            try:
                stream = bool(json.loads(body).get("stream")) if body else False
            except (ValueError, AttributeError):
                return self._reply(400, "Bad JSON")
            conn = http.client.HTTPConnection("127.0.0.1", upstream_port, timeout=UPSTREAM_TIMEOUT)
            events: queue.Queue = queue.Queue()

            def read():
                try:
                    conn.request(self.command, self.path, body=body, headers={"Content-Type": "application/json"})
                    r = conn.getresponse()
                    events.put(("head", r.status, r.getheader("Content-Type") or "application/json"))
                    while data := r.read1(65536):
                        events.put(("data", data))
                    events.put(("end",))
                except Exception as e:  # noqa: BLE001
                    events.put(("error", f"{type(e).__name__}: {e}"))

            threading.Thread(target=read, daemon=True).start()
            started, tail, sse = False, b"\n\n", stream
            try:
                while True:
                    try:
                        ev = events.get(timeout=heartbeat if sse else None)
                    except queue.Empty:
                        if not started:
                            self._start(200, "text/event-stream")
                            started = True
                        if tail.endswith((b"\n\n", b"\r\n\r\n")):  # never inside an event
                            self._chunk(b": waiting\n\n")
                        continue
                    if ev[0] == "head":
                        if not started:
                            self._start(ev[1], ev[2])
                            started, sse = True, stream and ev[1] == 200
                        elif ev[1] != 200:
                            detail = b""
                            while (more := events.get())[0] == "data":
                                detail += more[1]
                            self._error_event(f"{ev[1]} {detail[:500].decode('utf-8', 'replace')}")
                            break
                    elif ev[0] == "data":
                        self._chunk(ev[1])
                        tail = (tail + ev[1])[-4:]
                    elif ev[0] == "error":
                        if not started:
                            return self._reply(502, f"Bad Gateway: {ev[1]}")
                        if not sse:  # no way to report it in the body: cut the reply short
                            return None
                        self._error_event(f"502 Bad Gateway: {ev[1]}")
                        break
                    else:
                        break
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass  # the client went away; closing upstream below stops the generation
            finally:
                try:
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()

        def _error_event(self, message):
            self._chunk(b"\n\ndata: " + json.dumps({"error": {"message": message}}).encode() + b"\n\n")

        do_GET = do_POST = handle_one

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    make_server(int(sys.argv[1]), int(sys.argv[2]), os.environ.get("MODEL_RELAY_TOKEN", ""),
                float(os.environ.get("GATEWAY_HEARTBEAT") or 20)).serve_forever()
