"""Asynchronous access to the engine processes of a VecEnv.

Windows cannot `select` on pipes, so one daemon thread per process blocks on
its replies and puts `(slot, frame bytes or exception)` on a shared queue.
Frames are parsed in the caller's thread. A reader stops after its first
exception: the caller raises it, which ends the run.
"""

from __future__ import annotations

import queue
import threading

from sts2env.protocol import parse


class Lanes:
    def __init__(self, vec):
        self.vec = vec
        self.replies = queue.SimpleQueue()
        self.pending = set()
        self.threads = [
            threading.Thread(target=self._read, args=(slot, e._proc), daemon=True)
            for slot, e in enumerate(vec.envs)
        ]
        for t in self.threads:
            t.start()

    def _read(self, slot, proc):
        while True:
            try:
                frame = proc.recv()
            except BaseException as exc:
                self.replies.put((slot, exc))
                return
            self.replies.put((slot, frame))

    def send(self, slot, req):
        self.pending.add(slot)
        self.vec.envs[slot]._proc.send(req)

    def reset(self, slot, req):
        # Built as VecEnv.reset_some builds it.
        self.send(slot, dict(req, op="reset", labels=self.vec.envs[slot].labels))

    def step(self, slot, action):
        self.send(slot, {"op": "step", "action": int(action)})

    def collect(self):
        """Wait for at least one reply, then return every reply already queued as (slot, Obs)."""
        if not self.pending:
            raise RuntimeError("No request is pending")
        items = []
        while not items:
            try:
                # A timeout keeps Ctrl+C responsive on Windows.
                items.append(self.replies.get(timeout=1.0))
            except queue.Empty:
                pass
        while True:
            try:
                items.append(self.replies.get_nowait())
            except queue.Empty:
                break
        out = []
        for slot, reply in items:
            self.pending.discard(slot)
            if isinstance(reply, BaseException):
                raise reply
            out.append((slot, parse(reply)))
        return out

    def close(self):
        # Closing the processes ends their pipes, which ends the readers.
        self.vec.close()
        for t in self.threads:
            t.join(timeout=1.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
