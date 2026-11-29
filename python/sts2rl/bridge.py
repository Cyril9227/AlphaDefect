"""Two-machine setup: a remote collector (A) sends trajectories to the main learner (B) and fetches the latest weights from B (since 2026-10-28, decision record 155).

- B (learner): train.py starts BridgeServer when cfg.bridge_port > 0, listening only on cfg.bridge_bind (LAN address). A connection first sends a 32-byte token
  (hex string in cfg.bridge_token_file, one copy on each machine, not committed), then one byte for its purpose:
    b"T": trajectory stream -- consecutive frames, each decoded to a trajectory dict and put on the learner's input queue (treated exactly like local actor trajectories);
    b"W": weights -- the client sends 8 bytes "version I have"; the server waits for a newer version and replies [version 8 bytes][length 8 bytes][raw weight file bytes].
- A (collector): tools/remote/remote_actors.py starts actors (sts2rl.actor.run_actor, unchanged); one thread writes weights to a local
  /dev/shm weight file (actors poll it every second as usual), another encodes actor trajectories and sends them to B.
- No pickle on the wire (pickle can execute arbitrary code): trajectory dict -> JSON structure + raw bytes of numpy arrays, restored by dtype/shape,
  Ragged restored per field; whole frame zlib level-1 compressed. B decodes only arrays and basic types and never executes code.
Frame format: b"SLS2" + header length (8 bytes) + payload length (8 bytes) + header (JSON) + payload (zlib-compressed array bytes).
"""
from __future__ import annotations

import hmac
import json
import socket
import struct
import threading
import time
import zlib
from dataclasses import fields
from pathlib import Path

import numpy as np

from .features import Ragged

MAGIC = b"SLS2"
_RAGGED_FIELDS = [f.name for f in fields(Ragged)]
_ALLOWED_DTYPES = {"bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64"}
MAX_FRAME = 512 << 20      # per-frame limit (a full run is a few MB); guards against malformed lengths from the peer


def load_token(path: str) -> bytes:
    tok = bytes.fromhex(Path(path).read_text().strip())
    if len(tok) != 32:
        raise ValueError("Token must be 32 bytes (64 hexadecimal characters)")
    return tok


# ---------------------------------------------------------------- Encoding
def encode(obj) -> bytes:
    arrays: list[np.ndarray] = []

    def enc(x):
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            arrays.append(a)
            return {"__a": len(arrays) - 1, "dt": a.dtype.str, "sh": list(a.shape)}
        if isinstance(x, Ragged):
            return {"__r": {k: enc(getattr(x, k)) for k in _RAGGED_FIELDS}}
        if isinstance(x, dict):
            return {"__d": [[enc(k), enc(v)] for k, v in x.items()]}
        if isinstance(x, (list, tuple)):
            return [enc(v) for v in x]
        if isinstance(x, np.generic):
            return x.item()
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        raise TypeError(f"Unsupported trajectory type: {type(x)}")

    head = json.dumps(enc(obj), ensure_ascii=False, separators=(",", ":")).encode()
    payload = zlib.compress(b"".join(a.tobytes() for a in arrays), 1)
    sizes = json.dumps([a.nbytes for a in arrays]).encode()
    head = struct.pack("<Q", len(sizes)) + sizes + head
    return MAGIC + struct.pack("<QQ", len(head), len(payload)) + head + payload


def decode(head: bytes, payload: bytes):
    (ns,) = struct.unpack_from("<Q", head, 0)
    sizes = json.loads(head[8:8 + ns])
    tree = json.loads(head[8 + ns:])
    raw = zlib.decompress(payload, bufsize=max(1, sum(sizes)))
    if len(raw) != sum(sizes):
        raise ValueError("Payload length does not match array sizes")
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    def dec(x):
        if isinstance(x, dict):
            if "__a" in x:
                dt = np.dtype(x["dt"])
                if dt.name not in _ALLOWED_DTYPES:
                    raise ValueError(f"Unsupported array type: {dt}")
                i = int(x["__a"])
                return np.frombuffer(raw, dtype=dt, count=int(np.prod(x["sh"], dtype=np.int64)), offset=int(offs[i])).reshape(x["sh"]).copy()
            if "__r" in x:
                return Ragged(**{k: dec(v) for k, v in x["__r"].items() if k in _RAGGED_FIELDS})
            if "__d" in x:
                return {dec(k): dec(v) for k, v in x["__d"]}
            raise ValueError("Unknown object marker")
        if isinstance(x, list):
            return [dec(v) for v in x]
        return x

    return dec(tree)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n); view = memoryview(buf); got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("Remote peer closed the connection")
        got += k
    return bytes(buf)


def recv_frame(sock: socket.socket):
    if _recv_exact(sock, 4) != MAGIC:
        raise ValueError("Invalid frame header")
    hl, pl = struct.unpack("<QQ", _recv_exact(sock, 16))
    if hl > MAX_FRAME or pl > MAX_FRAME:
        raise ValueError("Frame is too large")
    return decode(_recv_exact(sock, hl), _recv_exact(sock, pl)), 20 + hl + pl


# ---------------------------------------------------------------- B: server
class BridgeServer:
    """Bridge in the learner: puts remote trajectories via put(item) (blocking = backpressure) and sends the latest weight file to remotes. stats() is for logging."""

    def __init__(self, bind: str, port: int, token: bytes, put, weights_path: Path):
        self.token, self.put, self.weights_path = token, put, Path(weights_path)
        self.version = -1
        self.lock = threading.Lock()
        self.n_traj = self.n_steps = self.n_bytes = self.n_bad = 0
        self.conns = 0
        self.last_seen = 0.0
        self.sock = socket.create_server((bind, port), reuse_port=False)
        threading.Thread(target=self._accept, daemon=True, name="bridge-accept").start()

    def set_version(self, v: int) -> None:
        self.version = v

    def stats(self) -> dict:
        with self.lock:
            out = {"remote_trajs": self.n_traj, "remote_steps": self.n_steps, "remote_mb": round(self.n_bytes / 2**20, 1),
                   "remote_bad": self.n_bad, "remote_conns": self.conns, "remote_idle_s": round(time.time() - self.last_seen, 1) if self.last_seen else None}
            self.n_traj = self.n_steps = self.n_bytes = 0
        return out

    def _accept(self) -> None:
        while True:
            try:
                c, addr = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(c, addr), daemon=True, name=f"bridge-{addr[0]}").start()

    def _serve(self, c: socket.socket, addr) -> None:
        counted = False
        try:
            c.settimeout(30)
            tok = _recv_exact(c, 32)
            if not hmac.compare_digest(tok, self.token):
                print(f"Bridge: disconnecting {addr[0]} due to an invalid token", flush=True)
                return
            role = _recv_exact(c, 1)
            c.settimeout(None)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.conns += 1
            counted = True
            print(f"Bridge: {addr[0]} connected ({'trajectories' if role == b'T' else 'weights'})", flush=True)
            if role == b"T":
                while True:
                    try:
                        item, nb = recv_frame(c)
                        if not isinstance(item, (list, tuple)) or len(item) != 3 or item[0] != "traj" or not isinstance(item[2], dict):
                            raise ValueError("Frame does not contain a trajectory")
                    except (ConnectionError, OSError):
                        raise
                    except Exception as e:      # bad frame: log it and disconnect (the peer reconnects); learning is unaffected
                        with self.lock:
                            self.n_bad += 1
                        print(f"Bridge: disconnecting {addr[0]} due to an invalid frame: {e}", flush=True)
                        return
                    with self.lock:
                        self.n_traj += 1; self.n_steps += int(item[2].get("len", 0)); self.n_bytes += nb; self.last_seen = time.time()
                    self.put(("traj", int(item[1]), item[2]))
            elif role == b"W":
                while True:
                    have = struct.unpack("<q", _recv_exact(c, 8))[0]
                    while self.version <= have:
                        time.sleep(0.2)
                    data = self.weights_path.read_bytes()
                    c.sendall(struct.pack("<qQ", self.version, len(data)) + data)
        except (ConnectionError, OSError) as e:
            print(f"Bridge: {addr[0]} disconnected: {e}", flush=True)
        finally:
            if counted:
                with self.lock:
                    self.conns -= 1
            try:
                c.close()
            except OSError:
                pass


# ---------------------------------------------------------------- A: client
def _connect(host: str, port: int, token: bytes, role: bytes) -> socket.socket:
    s = socket.create_connection((host, port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(token + role)
    s.settimeout(None)
    return s


def weights_loop(host: str, port: int, token: bytes, path: Path, stop: threading.Event, status: dict) -> None:
    """Continuously fetch the latest weights from B and write them atomically to path (actors read this file as usual). Reconnects on disconnect."""
    have = -1
    while not stop.is_set():
        try:
            s = _connect(host, port, token, b"W")
            while not stop.is_set():
                s.sendall(struct.pack("<q", have))
                v, n = struct.unpack("<qQ", _recv_exact(s, 16))
                if n > MAX_FRAME:
                    raise ValueError("Weights are too large")
                data = _recv_exact(s, n)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
                have = v; status["version"] = v; status["weights_t"] = time.time()
        except Exception as e:
            status["weights_err"] = f"{time.strftime('%H:%M:%S')} {e}"
            time.sleep(3)


def traj_loop(host: str, port: int, token: bytes, q, stop: threading.Event, status: dict) -> None:
    """Take trajectories from the local actor queue, encode and send them to B. On disconnect, pause and reconnect (actors are held back by queue backpressure)."""
    pending = None
    while not stop.is_set():
        try:
            s = _connect(host, port, token, b"T")
            status["connected"] = True
            while not stop.is_set():
                if pending is None:
                    try:
                        item = q.get(timeout=1.0)
                    except Exception:
                        continue
                    if item[0] != "traj":       # actor error: record locally, do not send to B (it would make B's learner exit)
                        status["actor_err"] = f"{time.strftime('%H:%M:%S')} actor {item[1]}: {str(item[2])[-300:]}"
                        status.setdefault("actor_errs", 0); status["actor_errs"] += 1
                        continue
                    pending = encode(item)
                s.sendall(pending)
                status["sent"] = status.get("sent", 0) + 1; status["sent_mb"] = status.get("sent_mb", 0.0) + len(pending) / 2**20
                pending = None
        except Exception as e:
            status["connected"] = False
            status["traj_err"] = f"{time.strftime('%H:%M:%S')} {e}"
            time.sleep(3)
