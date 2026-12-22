"""Minimal RESP2 (Redis-protocol) server stub, stdlib-only, run in a thread as a stand-in Valkey server
(tests/test_cache_backends.py).

Implements AUTH, PING, GET, SET [NX], DEL and INFO (server process_id); replies +OK to anything else (covers CLIENT
SETINFO and friends from newer redis-py clients). `kill()` simulates a hard server death. Every command is counted in
server.calls (name -> count) for assertions.
"""
import os
import socketserver
import threading


class Handler(socketserver.StreamRequestHandler):
    def setup(self):
        super().setup()
        self.server._conns.add(self.connection)

    def finish(self):
        self.server._conns.discard(self.connection)
        super().finish()

    def _bulk(self, text):
        data = text.encode()
        self.wfile.write(b"$%d\r\n%s\r\n" % (len(data), data))

    def handle(self):
        while True:
            head = self.rfile.readline()
            if not head:
                return
            if not head.startswith(b"*"):
                self.wfile.write(b"-ERR protocol\r\n")
                return
            n = int(head[1:].strip())
            parts = []
            for _ in range(n):
                lenline = self.rfile.readline()
                size = int(lenline[1:].strip())
                parts.append(self.rfile.read(size))
                self.rfile.read(2)  # trailing \r\n
            cmd = parts[0].upper()
            srv = self.server
            srv.calls[cmd.decode()] = srv.calls.get(cmd.decode(), 0) + 1
            store, password = srv.store, srv.password
            if cmd == b"AUTH":
                supplied = parts[-1].decode()
                self.wfile.write(b"+OK\r\n" if supplied == password else b"-ERR invalid password\r\n")
            elif cmd == b"PING":
                self.wfile.write(b"+PONG\r\n")
            elif cmd == b"GET":
                value = store.get(parts[1])
                if value is None:
                    self.wfile.write(b"$-1\r\n")
                else:
                    self.wfile.write(b"$%d\r\n%s\r\n" % (len(value), value))
            elif cmd == b"SET":
                nx = any(p.upper() == b"NX" for p in parts[3:])
                if nx and parts[1] in store:
                    self.wfile.write(b"$-1\r\n")  # NX refused: null reply
                else:
                    store[parts[1]] = parts[2]
                    self.wfile.write(b"+OK\r\n")
            elif cmd == b"DEL":
                existed = parts[1] in store
                store.pop(parts[1], None)
                self.wfile.write(b":%d\r\n" % (1 if existed else 0))
            elif cmd == b"INFO":
                self._bulk("# Server\r\n"
                           f"process_id:{os.getpid()}\r\n")
            else:
                self.wfile.write(b"+OK\r\n")
            self.wfile.flush()


class StubServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host, port, password):
        super().__init__((host, port), Handler)
        self.store = {}
        self.password = password
        self._conns = set()
        self.calls = {}
        self.killed = False

    def kill(self):
        """Simulate hard server death: stop accepting AND sever live client connections
        (shutdown() alone leaves established handler threads serving happily)."""
        import socket as _socket
        if self.killed:
            return
        self.killed = True
        self.shutdown()
        self.server_close()
        for conn in list(self._conns):
            try:
                conn.shutdown(_socket.SHUT_RDWR)
                conn.close()
            except OSError:
                pass


def serve_in_thread(host, port, password):
    server = StubServer(host, port, password)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
