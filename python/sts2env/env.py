"""Engine process wrapper. Each process runs one game at a time (game logic is a singleton); parallelism comes from multiple processes."""
from __future__ import annotations

import json
import os
import selectors
import struct
import subprocess
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Sequence

from .protocol import Obs, parse

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DLL = Path(os.environ.get("STS2_DLL") or REPO / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll")
_dotnet_name = "dotnet.exe" if os.name == "nt" else "dotnet"
_local_dotnet = REPO / ".local" / "dotnet" / _dotnet_name
DOTNET = Path(os.environ.get("STS2_DOTNET") or (
    _local_dotnet if _local_dotnet.is_file() else Path.home() / ".dotnet" / _dotnet_name
))
# Rust engine (rust-engine/, `sts2-serve frames` speaks the same protocol as the C# serve); on rented machines use the static musl build, set via STS2_RUST_BIN
RUST_BIN = Path(os.environ.get("STS2_RUST_BIN", REPO / "rust-engine" / "target" / "release" / "sts2-serve"))
ENGINES = ("csharp", "rust")


class EngineError(RuntimeError):
    """Error reported by the engine (invalid request or game-logic exception). The process remains usable."""


def default_engine() -> str:
    """Engine to use when none is given: env var STS2_ENGINE (csharp / rust), default C#."""
    return os.environ.get("STS2_ENGINE", "csharp")


class _Process:
    def __init__(self, dll: Path, log: Any, engine: str = "csharp"):
        if engine not in ENGINES:
            raise ValueError(f"Unknown engine {engine}; available engines: {ENGINES}")
        if engine == "rust":
            # The Rust engine does not support candidate labels, mid-run starts (act_start) or route summaries (route_summary); see frames.rs
            cmd, env = [str(RUST_BIN), "frames"], None
        else:
            cmd = [str(DOTNET), str(dll), "serve"]
            env = dict(os.environ, DOTNET_ROOT=str(DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1",
                       DOTNET_TieredPGO="1")
            if _local_dotnet.is_file():
                env.setdefault("STS2_USER_DIR", str(REPO / ".local" / "game-user"))
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0)

    def send(self, req: dict) -> None:
        self.p.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        self.p.stdin.flush()

    def recv(self) -> bytes:
        head = self._read(4)
        (n,) = struct.unpack("<i", head)
        body = self._read(n)
        if n >= 4 and struct.unpack_from("<i", body)[0] == -1:
            raise EngineError(body[4:].decode("utf-8"))
        return body

    def _read(self, n: int) -> bytes:
        chunks, got = [], 0
        while got < n:
            c = self.p.stdout.read(n - got)
            if not c:
                raise EngineError(f"Engine process exited (return code {self.p.poll()})")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def close(self) -> None:
        try:
            self.send({"op": "close"})
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


class Sts2Env:
    """One engine process.

    reset_run(character, ascension, seed): full-run mode, starting from Neow.
    reset_combat(spec): combat mode, starts a single fight from a CombatSpec; done when the fight ends.
    step(action): action is a candidate index (0 .. obs.num_actions-1).
    """

    def __init__(self, dll: Path = DEFAULT_DLL, labels: bool = False, log: Any = subprocess.DEVNULL, engine: str | None = None):
        self.engine = engine or default_engine()
        self._proc = _Process(dll, log, self.engine)
        self.labels = labels

    def reset_run(self, character: str, ascension: int, seed: str, snapshots: bool = False) -> Obs:
        self._proc.send({"op": "reset", "mode": "run", "character": character, "ascension": ascension,
                         "seed": seed, "labels": self.labels, "snapshots": snapshots})
        return parse(self._proc.recv())

    def reset_combat(self, spec: dict) -> Obs:
        self._proc.send({"op": "reset", "mode": "combat", "spec": spec, "labels": self.labels})
        return parse(self._proc.recv())

    def step(self, action: int) -> Obs:
        self._proc.send({"op": "step", "action": int(action)})
        return parse(self._proc.recv())

    def vocab(self) -> list[str]:
        self._proc.send({"op": "vocab"})
        return self._proc.recv().decode("utf-8").split("\n")

    def player(self) -> dict:
        """Current player snapshot ({"snapshot": JSON text, "act", "floor"}), used for deck lookahead; does not step."""
        self._proc.send({"op": "player"})
        return json.loads(self._proc.recv().decode("utf-8"))

    # ---- State cloning (C# engine, engine/Sts2Headless/Engine/Clone/; unsupported by the Rust engine, raises EngineError).
    # Online rollouts during training: snapshot(0) at the decision point, restore(0, reseed=s, first=a) per rollout, then restore(0) to resume.
    # Example and self-check: tools/clone/env_fork_demo.py.

    def snapshot(self, slot: int = 0) -> dict:
        """Save the current state (as of the last reply) into slot; returns {"slot", "objects", "ms"}. Overwrites the slot. Does not step."""
        self._proc.send({"op": "snapshot", "slot": int(slot)})
        return json.loads(self._proc.recv().decode("utf-8"))

    def restore(self, slot: int = 0, reseed: int | None = None, first: int | None = None, replay: Sequence[int] | None = None,
                **extra: Any) -> Obs:
        """Restore the snapshot in slot (the snapshot is unchanged and can be restored repeatedly); returns the restored observation. Then, in order:
        replay (replay these actions), reseed (replace all future randomness and reshuffle the draw pile: changes only the hidden future), first (take this step after reseed).
        The engine honours first only with reseed; if first is given without reseed, we step(first) separately after restoring, with the same meaning.
        extra is merged into the request as-is (optional switches: keep_top, auto_single, snapshot, etc.; see the top of engine/Sts2Headless/Server.cs)."""
        req: dict = {"op": "restore", "slot": int(slot), **extra}
        if replay:
            req["replay"] = [int(x) for x in replay]
        if reseed is not None:
            req["reseed"] = int(reseed) & 0xFFFFFFFF
            if first is not None:
                req["first"] = int(first)
        self._proc.send(req)
        o = parse(self._proc.recv())
        if first is not None and reseed is None:
            o = self.step(first)
        return o

    def drop(self, slot: int | None = None) -> dict:
        """Drop the snapshot in slot (None for all) to free memory. Returns {"dropped", "slots"}."""
        self._proc.send({"op": "drop"} if slot is None else {"op": "drop", "slot": int(slot)})
        return json.loads(self._proc.recv().decode("utf-8"))

    def close(self) -> None:
        self._proc.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()


class VecEnv:
    """N engine processes. Requests are all sent first, then read in turn, so processes compute in parallel."""

    def __init__(self, n: int, dll: Path = DEFAULT_DLL, labels: bool = False, log: Any = subprocess.DEVNULL,
                 engine: str | None = None):
        self._args = (dll, labels, log, engine or default_engine())
        self.envs = [Sts2Env(*self._args) for _ in range(n)]
        self._pending: set[int] = set()
        self._sel: selectors.BaseSelector | None = None
        # Windows selectors only support sockets, so read the engine pipes on worker threads.
        self._executor = ThreadPoolExecutor(max_workers=n) if os.name == "nt" else None
        self._reads: dict[int, Future[bytes]] = {}
        self._failed: dict[int, EngineError] = {}      # requests that could not be sent (process exited); returned as engine errors by the next recv_ready

    def __len__(self) -> int:
        return len(self.envs)

    def _all(self, reqs: Sequence[dict | None]) -> list[Obs | None]:
        for e, r in zip(self.envs, reqs):
            if r is not None:
                e._proc.send(r)
        return [parse(e._proc.recv()) if r is not None else None for e, r in zip(self.envs, reqs)]

    def reset(self, reqs: Sequence[dict]) -> list[Obs]:
        """reqs[i] is {"mode": "run", "character": ..., ...} or {"mode": "combat", "spec": {...}}."""
        return self._all([dict(r, op="reset", labels=self.envs[i].labels) for i, r in enumerate(reqs)])

    def reset_some(self, reqs: dict[int, dict]) -> dict[int, Obs]:
        """Reset only some processes: reqs is {process index: request}."""
        full: list[dict | None] = [None] * len(self.envs)
        for i, r in reqs.items():
            full[i] = dict(r, op="reset", labels=self.envs[i].labels)
        out = self._all(full)
        return {i: out[i] for i in reqs}

    def step(self, actions: Sequence[int | None]) -> list[Obs | None]:
        """Processes whose actions[i] is None do not move this round."""
        return self._all([None if a is None else {"op": "step", "action": int(a)} for a in actions])

    # ---- Async interface: each process advances independently and is handled as soon as it finishes, instead of waiting for the slowest

    def send(self, i: int, req: dict) -> None:
        """Send a request to process i ({"op": "step", "action": a} or a reset request) without waiting for the result."""
        if req.get("op") == "reset":
            req = dict(req, labels=self.envs[i].labels)
        try:
            self.envs[i]._proc.send(req)
            if self._executor is not None:
                self._reads[i] = self._executor.submit(self.envs[i]._proc.recv)
        except OSError as e:
            # The engine process exited between requests (e.g. killed externally): writing the pipe raises BrokenPipeError.
            # Replace it with a new process and return this game as an engine error from the next recv_ready, so the caller just starts a new game.
            if self._sel is not None:
                self._respawn(i)
            else:
                self.envs[i] = Sts2Env(*self._args)
            self._failed[i] = EngineError(f"engine process exited, request could not be sent ({type(e).__name__})")
        self._pending.add(i)

    def send_step(self, i: int, action: int) -> None:
        self.send(i, {"op": "step", "action": int(action)})

    def recv_ready(self, timeout: float | None = None) -> list[tuple[int, Obs | EngineError]]:
        """Wait until at least one process has a result; return all ready (process index, observation) pairs.
        On engine errors the observation is an EngineError (caller ends the game and starts a new one); exited processes are replaced first."""
        if not self._pending:
            return []
        if self._failed:
            out = [(i, self._failed.pop(i)) for i in list(self._failed) if i in self._pending]
            self._failed.clear()
            for i, _ in out:
                self._pending.discard(i)
            if out:
                return out
        if self._executor is not None:
            completed, _ = wait(self._reads.values(), timeout=timeout, return_when=FIRST_COMPLETED)
            out = []
            for i, read in list(self._reads.items()):
                if read not in completed:
                    continue
                del self._reads[i]
                self._pending.discard(i)
                try:
                    out.append((i, parse(read.result())))
                except EngineError as e:
                    if self.envs[i]._proc.p.poll() is not None:
                        self._respawn(i)
                    out.append((i, e))
            return out
        if self._sel is None:
            self._sel = selectors.DefaultSelector()
            for i, e in enumerate(self.envs):
                self._sel.register(e._proc.p.stdout, selectors.EVENT_READ, i)
        out = []
        for key, _ in self._sel.select(timeout):
            i = key.data
            if i in self._pending:
                self._pending.discard(i)
                try:
                    out.append((i, parse(self.envs[i]._proc.recv())))
                except EngineError as e:
                    if self.envs[i]._proc.p.poll() is not None:
                        self._respawn(i)
                    out.append((i, e))
        return out

    def _respawn(self, i: int) -> None:
        if self._sel is not None:
            self._sel.unregister(self.envs[i]._proc.p.stdout)
        self.envs[i] = Sts2Env(*self._args)
        if self._sel is not None:
            self._sel.register(self.envs[i]._proc.p.stdout, selectors.EVENT_READ, i)

    @property
    def pending(self) -> set[int]:
        return self._pending

    def close(self) -> None:
        if self._sel is not None:
            self._sel.close()
        for e in self.envs:
            e.close()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
