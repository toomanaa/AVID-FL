"""IoT device agent (runs on each emulated device; Python standard library only).

Every round the FL server sends the device its model update (standing in for the global
model download; local training is simulated at the server, see fl_server.py) and the
device uploads it back over TCP. This puts the real model traffic on the SDN data plane,
so rate limits and isolation act on it. The device also sends a small UDP heartbeat every
--hb-interval seconds and keeps trying to reconnect if cut off: this shows whether any
traffic from an isolated device still gets through.
"""
import argparse, socket, struct, threading, time

STOP = 0xFFFFFFFF


def heartbeats(dev, server, port, interval, stop):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    seq = 0
    while not stop.is_set():
        try:
            s.sendto(struct.pack("!IId", dev, seq, time.time()), (server, port))
        except OSError:
            pass
        seq += 1
        time.sleep(interval)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--server", default="10.0.0.100")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--hb-port", type=int, default=5001)
    p.add_argument("--hb-interval", type=float, default=0.2)
    a = p.parse_args()
    stop = threading.Event()
    threading.Thread(target=heartbeats, args=(a.id, a.server, a.hb_port, a.hb_interval, stop), daemon=True).start()
    while not stop.is_set():
        try:
            sock = socket.create_connection((a.server, a.port), timeout=2.0)
            sock.settimeout(None)
            sock.sendall(struct.pack("!I", a.id))
            while True:
                rnd, n = struct.unpack("!II", recv_exact(sock, 8))
                if rnd == STOP:
                    stop.set()
                    break
                payload = recv_exact(sock, n)
                sock.sendall(struct.pack("!II", rnd, n) + payload)
        except (OSError, ConnectionError):
            time.sleep(1.0)               # cut off or server busy: keep trying, as an attacker would


if __name__ == "__main__":
    main()
