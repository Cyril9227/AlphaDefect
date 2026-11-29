"""Python client for the sts2-sim search service (serve mode of engine/Sts2SimServe).

Same protocol as Sts2Headless (one JSON line on stdin; stdout int32 length + payload; on error int32 -1 + message), plus slots:
  reset (mode=transplant: real-engine run save + next room id + target cell + room type) -> frame of the first decision
  step -> next decision frame; save slot -> "ok" (copies the current combat state); load slot -> frame; reseed -> frame (new future randomness, reshuffled draw pile)
  state -> JSON (candidate labels, HP/block, hand); close
The process is dotnet <dll> serve [vocab] (I/O as in sts2env.env._Process). The dll path comes from the argument, env var STS2SIM_DLL, or the default build output in the repo;
the vocab (one key per line, same as the real engine's vocab output) from the argument or env var STS2SIM_VOCAB; without it all server-side vocab IDs are 0.

Rollouts need many round trips, so send / recv are separate: several requests can be written to the pipe first and read back in order (pipelining), with several processes computing at once.
Requests are tiny and the total written at once is far below the pipe buffer (64 KB), so the server can never deadlock writing back.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .env import DOTNET, EngineError, _Process
from .protocol import Obs, parse

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SIM_DLL = REPO / "engine" / "Sts2SimServe" / "bin" / "Release" / "net9.0" / "Sts2SimServe.dll"


def sim_dll(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("STS2SIM_DLL") or DEFAULT_SIM_DLL)


class SimClient:
    """One Sts2SimServe process: the current state of one fight plus a set of slots. Sync methods do one round trip each; send / recv are for batched pipelining."""

    def __init__(self, dll: str | Path | None = None, log: Any = subprocess.DEVNULL, vocab: str | Path | None = None,
                 tables: str | Path | None = None):
        self.dll = sim_dll(dll)
        if not self.dll.exists():
            raise FileNotFoundError(f"Sts2SimServe not found: {self.dll} (set --sim-dll or STS2SIM_DLL)")
        vocab = vocab or os.environ.get("STS2SIM_VOCAB")
        tables = tables or os.environ.get("STS2SIM_TABLES")     # if given, use the ported observation encoder (needs a server built with -p:WithObs=true); otherwise the temporary encoder
        if tables and not vocab:
            raise ValueError("The transplanted observation encoder requires both a vocabulary and sim_tables.json")
        self._proc = _Process.__new__(_Process)     # borrow only its I/O; we launch it ourselves with an extra vocab argument
        env = dict(os.environ, DOTNET_ROOT=str(DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_TieredPGO="1")
        self._proc.p = subprocess.Popen([str(DOTNET), str(self.dll), "serve"] + ([str(vocab)] if vocab else []) + ([str(tables)] if tables else []),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0)
        self.inflight = 0          # requests sent but not yet read
        self.last_raw: bytes | None = None

    # ---- Low level: send, receive

    def send(self, req: dict) -> None:
        self._proc.send(req)
        self.inflight += 1

    def recv_raw(self) -> bytes:
        """Read one raw reply; raises EngineError on error (process still usable; also EngineError if the process exited)."""
        self.inflight -= 1
        return self._proc.recv()

    def drain(self) -> list[bytes | EngineError]:
        """Read all replies to sent requests in order; one failing reply does not affect the rest."""
        out: list[bytes | EngineError] = []
        while self.inflight:
            try:
                out.append(self.recv_raw())
            except EngineError as e:
                out.append(e)
                if self._proc.p.poll() is not None:     # process gone: no more replies will come
                    out.extend([EngineError("sts2-sim process exited")] * self.inflight)
                    self.inflight = 0
        return out

    def call_raw(self, req: dict) -> bytes:
        if self.inflight:
            raise RuntimeError("Pending pipelined replies must be drained first with drain()")
        self.send(req)
        return self.recv_raw()

    def _frame(self, req: dict) -> Obs:
        self.last_raw = self.call_raw(req)
        return parse(self.last_raw)

    # ---- Protocol

    def reset_transplant(self, save: dict, next_room_id: int, target: tuple[int, int] | list[int], room: str,
                         root_frame: bytes | None = None) -> Obs:
        """Real-engine run save at a map decision (Sts2Headless save op) -> imported into sts2-sim, entering the fight at target ([col, row]).
        root_frame: the real frame (raw bytes) of this fight's first decision; the ported encoder takes run-level fields from it."""
        return self._frame(transplant_req(save, next_room_id, target, room, root_frame))

    def root(self, frame: bytes) -> None:
        """Give the ported encoder a new root frame (the real engine's frame at the current decision)."""
        r = self.call_raw({"op": "root", "frame": base64.b64encode(frame).decode()})
        if r.strip() != b"ok":
            raise EngineError(f"Unexpected root response: {r[:80]!r}")

    def step(self, action: int) -> Obs:
        return self._frame({"op": "step", "action": int(action)})

    def save(self, slot: int) -> None:
        r = self.call_raw({"op": "save", "slot": int(slot)})
        if r.strip() != b"ok":
            raise EngineError(f"Unexpected save response for slot {slot}: {r[:80]!r}")

    def load(self, slot: int) -> Obs:
        return self._frame({"op": "load", "slot": int(slot)})

    def reseed(self, seed: int) -> Obs:
        return self._frame({"op": "reseed", "seed": int(seed) & 0xFFFFFFFF})

    def state(self) -> dict:
        return json.loads(self.call_raw({"op": "state"}).decode("utf-8"))

    def close(self) -> None:
        try:
            self.drain()
        except Exception:
            pass
        self._proc.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()


def transplant_req(save: dict, next_room_id: int, target, room: str, root_frame: bytes | None = None) -> dict:
    req = {"op": "reset", "mode": "transplant", "save": save, "next_room_id": int(next_room_id),
           "target": [int(target[0]), int(target[1])], "room": room}
    if root_frame is not None:
        req["root_frame"] = base64.b64encode(root_frame).decode()
    return req
