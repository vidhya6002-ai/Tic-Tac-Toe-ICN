"""Shared networking layer: message framing over TCP, plus optional TLS.

WHY FRAMING?  TCP is a byte STREAM, not a message stream. One send() can
arrive as two recv() calls, and two sends can arrive glued together.
So every message is ONE line of JSON terminated by '\n'.

Example on the wire:   {"type": "MOVE", "cell": 4}\n

Message types
-------------
client -> server : LOGIN, FIND_MATCH, MOVE, CHAT, REMATCH, LEAVE_ROOM, PING, QUIT
                   (admin) STATS, BROADCAST
server -> client : AUTH_REQUIRED, AUTH_OK, AUTH_FAIL, WAITING_FOR_OPPONENT,
                   GAME_START, BOARD, YOUR_TURN, WAIT, INVALID, GAME_OVER,
                   CHAT, INFO, ANNOUNCE, OPPONENT_LEFT, PONG
                   (admin) ADMIN_OK, STATS
"""
import json
import socket
import ssl
import threading

ENCODING = "utf-8"
MAX_LINE = 64 * 1024          # refuse absurdly long messages (basic DoS protection)
DEFAULT_PORT = 5555


class Connection:
    """Wraps a (possibly TLS) socket and sends/receives whole JSON messages."""

    def __init__(self, sock):
        self.sock = sock
        self._buffer = b""
        self._send_lock = threading.Lock()   # several threads may send on one socket
        self.on_recv = None                  # optional hook(msg, size_bytes) - used by the IDS

    def send(self, msg_type, **data):
        data["type"] = msg_type
        payload = (json.dumps(data) + "\n").encode(ENCODING)
        with self._send_lock:
            self.sock.sendall(payload)

    def recv(self):
        while b"\n" not in self._buffer:
            chunk = self.sock.recv(4096)
            if not chunk:                                   # peer closed (FIN received)
                raise ConnectionError("connection closed by peer")
            self._buffer += chunk
            if len(self._buffer) > MAX_LINE:
                if self.on_recv:
                    self.on_recv({"type": "OVERSIZED"}, len(self._buffer))
                raise ConnectionError("message too large")
        line, self._buffer = self._buffer.split(b"\n", 1)
        try:
            msg = json.loads(line.decode(ENCODING))
            if not isinstance(msg, dict):
                msg = {"type": "MALFORMED"}
        except (ValueError, UnicodeDecodeError):
            msg = {"type": "MALFORMED"}
        if self.on_recv:
            self.on_recv(msg, len(line) + 1)
        return msg

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


# ---------------------------------------------------------------- TLS (optional)
def server_tls_context(certfile="cert.pem", keyfile="key.pem"):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile, keyfile)
    return ctx


def client_tls_context(cafile="cert.pem"):
    """Trust exactly our self-signed server certificate (copy cert.pem to each client)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False          # LAN IPs change; we pin the certificate instead
    ctx.load_verify_locations(cafile)
    return ctx
