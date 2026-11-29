"""Inference path for search and eval, plus a shared inference process (2026-11-16, PIMC inference speedups; measurements and checks in tools/pimc_infer.py).

InferEngine: inference entry point for one network, Ragged -> (logits [N, M], value [N]), both float32 numpy on CPU.
  - torch.inference_mode + PolicyValueNet.forward_infer (policy and value only, bit-identical to those outputs of forward);
  - precision: "fp32" (default), "tf32" (TF32 matmuls), "bf16", "fp16" (autocast on GPU); outputs are always converted back to float32;
  - fast: on GPU use the learner's packed variable-length attention (PolicyValueNet._attend_packed, nested-tensor SDPA, no grouping or padding; ~1e-5 from grouped padding in fp32);
  - compile：torch.compile(forward_infer, dynamic=True)；
  - int8: dynamic quantization on CPU of the encoder's two FFN layers and the candidate and value heads (torch.ao.quantization.quantize_dynamic); threads: CPU thread count (0 = unchanged);
  - packed: on GPU, concatenate the batch inputs by dtype into a few blocks, one copy each (Batch.to copies each array separately, ~50 copies).
  Measured (reports/PIMC推理侧提速.md): nothing beyond fp32 helped search; bf16 and int8 deviate too much, do not use them for search.
serve / InferClient: one inference process per machine, shared by all search shards over a Unix socket. After the first request, the process
  waits until every connected client is waiting (sync clients have at most one request in flight), or wait_ms elapses, or max_rows frames accumulate, then runs one batched forward and splits the replies.
  Same batching as the actors' infer_wait_ms (actor.py), but across processes. On machines with saturated CPUs, pin the inference process to a dedicated fast core (taskset, nice),
  and use depth 1 (2 splits batching and forward across two threads, which contend for the GIL and measured slower).

Wire protocol (little-endian): each message = u32 length (excluding these 4 bytes) + u8 type + payload.
  Type 1 inference request: u32 N, ΣT, ΣM, flags (bit 0: privileged features tok_priv present), then modes i32[N], header i32[N, 34],
    records per frame i32[N], candidates per frame i32[N], tok_ints i32[ΣT, 5], tok_feats f32[ΣT, TOK_FEATS], (tok_priv f32[ΣT, 2]), cand_ints i32[ΣM, 5], cand_feats f32[ΣM, CAND_FEATS] (30 and 20 from format 29; both ends use the protocol constants).
    Reply type 1: u32 N, width W, logits f32[N, W] (-inf for missing candidates), value f32[N].
  Type 2 stats: reply type 2, JSON (batches, frames, per-stage timings).
  Type 9 error: payload is UTF-8 error text (the inference process keeps running).
"""
from __future__ import annotations

import contextlib
import json
import os
import selectors
import socket
import struct
import time

import numpy as np

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV

from .features import Batch, Ragged, collate_ragged

PRECISIONS = ("fp32", "tf32", "bf16", "fp16")
T_INFER, T_STATS, T_ERROR = 1, 2, 9


def parse_spec(spec: str) -> dict:
    """"fp32" / "tf32" / "bf16" / "fp16", optionally followed by ",int8", ",threads=N", ",nopack", ",fast", ",compile" -> InferEngine keyword args (e.g. "fp32,int8,threads=4")."""
    parts = spec.split(",")
    opt: dict = {"precision": parts[0]}
    for p in parts[1:]:
        if p == "int8":
            opt["int8"] = True
        elif p == "nopack":
            opt["packed"] = False
        elif p == "fast":
            opt["fast"] = True
        elif p == "compile":
            opt["compile"] = True
        elif p.startswith("threads="):
            opt["threads"] = int(p[8:])
        elif p:
            raise ValueError(f"unknown inference option: {p}")
    return opt


def load_net(ckpt: str, device: str = "cpu", ema: bool = False):
    """Load a checkpoint the way boss_pimc.Runner does (with ema, use the EMA weights if present)."""
    import torch
    from .model import ModelConfig, PolicyValueNet, load_state
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    state = blob.get("ema_state") if ema and blob.get("ema_state") else blob["state"]
    load_state(net, state)
    return net.to(device)


# ---------------------------------------------------------------- Copy the whole batch to GPU at once

def batch_to_packed(b: Batch, device, pin: bool = True) -> dict:
    """Equivalent of Batch.to: concatenate all arrays by dtype into one block each (int64, float32, bool), copy each once to device, then split back to the original shapes.
    Saves ~50 small copies on GPU (each a synchronous copy from pageable memory); values are identical to Batch.to's per-array copies."""
    import torch
    arrs = {}
    for k, v in b.__dict__.items():
        if isinstance(v, np.ndarray):
            arrs[k] = v
    for j, (idx, kg) in enumerate(b.groups):
        arrs[f"__group{j}"] = idx
    by: dict = {}
    for k, v in arrs.items():
        by.setdefault(v.dtype.str, []).append(k)
    out = {}
    for dt, keys in by.items():
        flat = np.concatenate([np.ascontiguousarray(arrs[k]).reshape(-1) for k in keys]) if keys else None
        t = torch.from_numpy(flat)
        if pin and str(device).startswith("cuda"):
            t = t.pin_memory()
        t = t.to(device, non_blocking=True)
        off = 0
        for k in keys:
            a = arrs[k]
            out[k] = t[off: off + a.size].view(a.shape)
            off += a.size
    for k, v in b.__dict__.items():
        if not isinstance(v, np.ndarray) and k != "groups":
            out[k] = v
    out["groups"] = [(out.pop(f"__group{j}"), kg) for j, (_, kg) in enumerate(b.groups)]
    return out


# ---------------------------------------------------------------- Inference entry point

class InferEngine:
    """Inference entry point for one network. run(r) -> (logits float32[N, W], value float32[N]) (numpy, CPU). See the module docstring."""

    def __init__(self, net, device: str = "cpu", precision: str = "fp32", int8: bool = False, threads: int = 0, packed: bool = True,
                 fast: bool = False, compile: bool = False):
        import torch
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        self.torch = torch
        self.device = str(device)
        self.cuda = self.device.startswith("cuda")
        if threads:
            torch.set_num_threads(int(threads))
        net = net.eval()
        net.infer_ready()
        if int8:
            if self.cuda:
                raise ValueError("int8 dynamic quantization is CPU-only")
            import copy
            # Quantize only the heavy layers: the two FFN layers of each encoder layer (attention in_proj is a parameter, not a Linear; out_proj is a Linear that cannot be dynamically quantized),
            # the combat and out-of-combat candidate heads, and the value head. Other Linears are mostly small zero-initialized maps; content_proj is applied once to the whole content table and cached (_content reads its .weight)
            spec = {n: torch.ao.quantization.default_dynamic_qconfig for n, m in net.named_modules()
                    if type(m) is torch.nn.Linear and (n.startswith("encoder.") or n.split(".")[0] in ("cand_mlp", "cand_mlp_m", "value_mlp", "value_mlp_m"))}
            net = torch.ao.quantization.quantize_dynamic(copy.deepcopy(net).cpu(), spec, dtype=torch.qint8)
            net.infer_ready()
            self.quantized = sorted(spec)
        self.net = net
        self.precision, self.int8, self.packed = precision, bool(int8), bool(packed)
        self.fast = bool(fast) and self.cuda
        # compile: torch.compile(forward_infer, dynamic=True) fuses small elementwise ops and reduces per-batch launches (shapes vary, so no CUDA Graphs)
        self.fwd = torch.compile(net.forward_infer, dynamic=True) if compile else net.forward_infer
        self.compiled = bool(compile)
        self.amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
        self.n_fwd = self.n_rows = 0
        self.t_collate = self.t_fwd = 0.0

    @contextlib.contextmanager
    def _ctx(self):
        """Forward-time settings: autocast, TF32, packed attention (net.fast). The latter two are process-/network-level switches restored on exit,
        so other InferEngines in the same process (sharing one network in offline comparisons) are unaffected."""
        torch = self.torch
        tf32_old, fast_old = torch.backends.cuda.matmul.allow_tf32, getattr(self.net, "fast", False)
        mha_old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.cuda.matmul.allow_tf32 = self.precision == "tf32"
            self.net.fast = self.fast
            if self.int8:       # the encoder layer's fused fast path reads tensors like linear1.weight, which quantized Linears lack, so use the regular path
                torch.backends.mha.set_fastpath_enabled(False)
            if self.amp is None:
                yield
            else:
                with torch.autocast(device_type="cuda" if self.cuda else "cpu", dtype=self.amp):
                    yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32_old
            self.net.fast = fast_old
            torch.backends.mha.set_fastpath_enabled(mha_old)

    def run_batch(self, b: Batch) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        t0 = time.perf_counter()
        with torch.inference_mode(), self._ctx():
            bd = batch_to_packed(b, self.device) if (self.packed and self.cuda) else b.to(self.device)
            logits, values = self.fwd(bd)
            out = logits.float().cpu().numpy(), values.float().cpu().numpy()
        self.t_fwd += time.perf_counter() - t0
        self.n_fwd += 1
        self.n_rows += len(out[1])
        return out

    def run(self, r: Ragged) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        b = collate_ragged(r)
        self.t_collate += time.perf_counter() - t0
        return self.run_batch(b)


# ---------------------------------------------------------------- Wire encoding

_REQ = struct.Struct("<IIII")
_RESP = struct.Struct("<II")


def _send(sock: socket.socket, typ: int, parts: list) -> None:
    n = 1 + sum(len(p) if isinstance(p, (bytes, bytearray, memoryview)) else p.nbytes for p in parts)
    sock.sendall(struct.pack("<IB", n, typ))
    for p in parts:
        sock.sendall(p if isinstance(p, (bytes, bytearray, memoryview)) else memoryview(np.ascontiguousarray(p)).cast("B"))


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return buf


def _recv_msg(sock: socket.socket) -> tuple[int, bytearray]:
    n, typ = struct.unpack("<IB", _recv_exact(sock, 5))
    return typ, _recv_exact(sock, n - 1)


def encode_ragged(r: Ragged, with_priv: bool = False) -> list:
    """Ragged -> inference request payload (several segments, passed straight to _send)."""
    N, ST, SC = len(r), len(r.tok_ints), len(r.cand_ints)
    h = r.header
    if h.shape[1] < HEADER_INTS:
        h = np.pad(h, ((0, 0), (0, HEADER_INTS - h.shape[1])))
    cf = r.cand_feats if r.cand_feats.shape[1] >= CAND_FEATS else np.pad(r.cand_feats, ((0, 0), (0, CAND_FEATS - r.cand_feats.shape[1])))
    parts = [_REQ.pack(N, ST, SC, 1 if with_priv else 0), r.modes().astype(np.int32), h.astype(np.int32),
             np.diff(r.tok_off).astype(np.int32), np.diff(r.cand_off).astype(np.int32),
             r.tok_ints.astype(np.int32), r.tok_feats.astype(np.float32)]
    if with_priv:
        parts.append(r.tok_priv.astype(np.float32))
    parts += [r.cand_ints.astype(np.int32), cf.astype(np.float32)]
    return parts


def decode_ragged(buf) -> Ragged:
    N, ST, SC, flags = _REQ.unpack_from(buf, 0)
    off = _REQ.size

    def take(dtype, count, shape):
        nonlocal off
        a = np.frombuffer(buf, dtype=dtype, count=count, offset=off).reshape(shape)
        off += a.nbytes
        return a

    modes = take(np.int32, N, (N,))
    header = take(np.int32, N * HEADER_INTS, (N, HEADER_INTS))
    tn = take(np.int32, N, (N,)); cn = take(np.int32, N, (N,))
    ti = take(np.int32, ST * TOK_INTS, (ST, TOK_INTS))
    tf = take(np.float32, ST * TOK_FEATS, (ST, TOK_FEATS))
    tp = take(np.float32, ST * TOK_PRIV, (ST, TOK_PRIV)) if flags & 1 else np.zeros((ST, TOK_PRIV), np.float32)
    ci = take(np.int32, SC * CAND_INTS, (SC, CAND_INTS))
    cf = take(np.float32, SC * CAND_FEATS, (SC, CAND_FEATS))
    r = Ragged(header, ti, tf, tp, np.concatenate([[0], np.cumsum(tn)]).astype(np.int64), ci, cf,
               np.concatenate([[0], np.cumsum(cn)]).astype(np.int64))
    r.mode = modes.astype(np.int64)
    return r


# ---------------------------------------------------------------- Shared inference process

class _Conn:
    __slots__ = ("sock", "name")

    def __init__(self, sock, name):
        self.sock, self.name = sock, name


def serve(engine: InferEngine, path: str, wait_ms: float = 2.0, max_rows: int = 1024, log=print, stop=None, depth: int = 1) -> dict:
    """Serve inference on Unix socket path until stop() (runs forever if not given) returns true. Batching rules in the module docstring. Returns stats.
    depth=1: the main thread receives, batches, collates, runs forward and replies, in sequence;
    depth=2: forward and replies go to a worker thread. While the GPU computes batch k, the main thread keeps receiving; once all idle clients have arrived (or wait_ms / max_rows is hit)
    it prepares batch k+1 in the queue, run right after batch k: collation overlaps forward, so under full load each batch takes max(collate, forward + reply) instead of their sum."""
    import queue
    import threading
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    lis = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    lis.bind(path)
    lis.listen(256)
    lis.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(lis, selectors.EVENT_READ, None)
    wake_r, wake_w = socket.socketpair()
    wake_r.setblocking(False)
    sel.register(wake_r, selectors.EVENT_READ, "wake")
    conns: dict[int, _Conn] = {}
    pending: list[tuple[_Conn, Ragged]] = []
    inflight: list[set] = []          # clients of batches handed to the worker and not yet fully replied
    to_close: list[_Conn] = []
    first_t = 0.0
    st = {"batches": 0, "rows": 0, "reqs": 0, "t_recv": 0.0, "t_collate": 0.0, "t_fwd": 0.0, "t_send": 0.0, "t_wait": 0.0,
          "rows_hist": {}, "t0": time.time(), "errors": 0, "depth": depth}
    wait = wait_ms / 1000.0
    jobs: queue.Queue = queue.Queue()
    log(f"inference process ready: {path} ({engine.device}, {engine.precision}{', int8' if engine.int8 else ''}, batch wait up to {wait_ms} ms, up to {max_rows} frames, pipeline depth {depth})")

    def close(c: _Conn):
        with contextlib.suppress(Exception):
            sel.unregister(c.sock)
        c.sock.close()
        conns.pop(id(c), None)

    def stats_json() -> bytes:
        s = dict(st)
        s["clients"] = len(conns)
        s["uptime"] = time.time() - st["t0"]
        return json.dumps(s).encode()

    def forward_reply(reqs, b, err):
        t1 = time.perf_counter()
        if err is None:
            try:
                logits, values = engine.run_batch(b)
            except Exception:       # a bad request must not bring down the process: every client in this batch gets an error reply
                import traceback
                err = traceback.format_exc()
        if err is not None:
            st["errors"] += 1
            log(f"inference error: {err}")
        t2 = time.perf_counter()
        i = 0
        for c, q in reqs:
            n = len(q)
            try:
                if err is not None:
                    _send(c.sock, T_ERROR, [err.encode()])
                else:
                    # each request gets only up to its own max candidate count (same width as a standalone forward)
                    w = max(1, int(np.diff(q.cand_off).max(initial=0)))
                    _send(c.sock, T_INFER, [_RESP.pack(n, w), np.ascontiguousarray(logits[i:i + n, :w]), values[i:i + n]])
            except OSError:
                to_close.append(c)
            i += n
        t3 = time.perf_counter()
        st["batches"] += 1; st["rows"] += i; st["reqs"] += len(reqs)
        st["t_fwd"] += t2 - t1; st["t_send"] += t3 - t2
        k = str(1 << max(0, (i - 1).bit_length()))
        st["rows_hist"][k] = st["rows_hist"].get(k, 0) + 1

    def worker():
        while True:
            job = jobs.get()
            if job is None:
                return
            forward_reply(*job)
            wake_w.send(b"x")

    th = None
    if depth > 1:
        th = threading.Thread(target=worker, name="infer-forward", daemon=True)
        th.start()

    def launch():
        """Turn pending into a batch: depth 1 computes it immediately; depth 2 hands it to the worker."""
        nonlocal pending
        reqs, pending = pending, []
        t0 = time.perf_counter()
        err, b = None, None
        try:
            r = reqs[0][1] if len(reqs) == 1 else Ragged.concat([q[1] for q in reqs])
            b = collate_ragged(r)
        except Exception:
            import traceback
            err = traceback.format_exc()
        st["t_collate"] += time.perf_counter() - t0
        if th is None:
            forward_reply(reqs, b, err)
        else:
            inflight.append({id(c) for c, _ in reqs})
            jobs.put((reqs, b, err))

    try:
        while stop is None or not stop():
            timeout = None
            if pending and len(inflight) < depth:
                timeout = max(0.0, first_t + wait - time.perf_counter())
            elif stop is not None:
                timeout = 0.5       # don't spin when the worker is full (spinning contends for the GIL); wait for its wakeup or a new request
            tw = time.perf_counter()
            events = sel.select(timeout)
            st["t_wait"] += time.perf_counter() - tw
            for key, _ in events:
                if key.data is None:
                    while True:
                        try:
                            s, _ = lis.accept()
                        except BlockingIOError:
                            break
                        s.setblocking(True)
                        c = _Conn(s, f"c{len(conns)}")
                        conns[id(c)] = c
                        sel.register(s, selectors.EVENT_READ, c)
                    continue
                if isinstance(key.data, str):       # "wake": the worker finished a batch
                    with contextlib.suppress(BlockingIOError):
                        n_done = len(wake_r.recv(4096))
                        del inflight[:n_done]
                    while to_close:
                        close(to_close.pop())
                    continue
                c = key.data
                tr = time.perf_counter()
                try:
                    typ, body = _recv_msg(c.sock)
                except (ConnectionError, OSError):
                    close(c)
                    continue
                if typ == T_INFER:
                    if not pending:
                        first_t = time.perf_counter()
                    pending.append((c, decode_ragged(body)))
                elif typ == T_STATS:
                    _send(c.sock, T_STATS, [stats_json()])
                st["t_recv"] += time.perf_counter() - tr
            if not pending or len(inflight) >= depth:
                continue
            busy = set().union(*inflight) if inflight else set()
            waiting = len({id(c) for c, _ in pending} | busy)
            rows = sum(len(q) for _, q in pending)
            if waiting >= len(conns) or rows >= max_rows or time.perf_counter() >= first_t + wait:
                launch()
    finally:
        if th is not None:
            jobs.put(None)
            th.join(timeout=5)
        sel.close()
        lis.close()
        wake_r.close(); wake_w.close()
        for c in list(conns.values()):
            c.sock.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
    return st


class InferClient:
    """Client for the shared inference process (sync: one request at a time). run(r) -> (logits float32[N, W], value float32[N]), W = max candidates in this batch."""

    def __init__(self, path: str, timeout: float = 120.0, with_priv: bool = False):
        self.path, self.with_priv = path, with_priv
        t_end = time.time() + timeout
        while True:
            try:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                self.sock.close()
                if time.time() > t_end:
                    raise
                time.sleep(0.2)
        self.n_req = self.n_rows = 0
        self.t_wait = 0.0

    def run(self, r: Ragged) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        _send(self.sock, T_INFER, encode_ragged(r, self.with_priv))
        typ, body = _recv_msg(self.sock)
        if typ == T_ERROR:
            raise RuntimeError("inference process error: " + bytes(body).decode("utf-8", "replace"))
        n, w = _RESP.unpack_from(body, 0)
        logits = np.frombuffer(body, np.float32, n * w, _RESP.size).reshape(n, w)
        values = np.frombuffer(body, np.float32, n, _RESP.size + 4 * n * w)
        self.t_wait += time.perf_counter() - t0
        self.n_req += 1; self.n_rows += n
        return logits, values

    def stats(self) -> dict:
        _send(self.sock, T_STATS, [])
        typ, body = _recv_msg(self.sock)
        return json.loads(bytes(body))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.sock.close()
