"""Tests for the asynchronous lane helper, with fake engine processes."""

from pathlib import Path
import queue
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import lanes as lanes_module
from lanes import Lanes
from sts2env.env import EngineError


class FakeProcess:
    """Replies to each request with a frame, an error, or an exit, as the test scripts it."""

    def __init__(self):
        self.sent = []
        self.replies = queue.Queue()
        self.closed = False

    def send(self, req):
        if self.closed:
            raise BrokenPipeError("closed")
        self.sent.append(req)

    def recv(self):
        reply = self.replies.get()
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def close(self):
        self.closed = True
        self.replies.put(EngineError("engine process exited"))


class FakeEnv:
    def __init__(self, labels=False):
        self._proc = FakeProcess()
        self.labels = labels


class FakeVec:
    def __init__(self, n, labels=False):
        self.envs = [FakeEnv(labels) for _ in range(n)]

    def close(self):
        for e in self.envs:
            e._proc.close()


def answer(vec, slot, reply):
    vec.envs[slot]._proc.replies.put(reply)


class LaneTests(unittest.TestCase):
    def setUp(self):
        # Frames are opaque bytes here; parsing is the protocol's business.
        patcher = mock.patch.object(lanes_module, "parse", lambda frame: frame.decode())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_replies_arrive_in_any_order(self):
        vec = FakeVec(3)
        with Lanes(vec) as lanes:
            for slot in range(3):
                lanes.step(slot, slot)
            answer(vec, 2, b"two")
            got = dict(lanes.collect())
            answer(vec, 0, b"zero")
            answer(vec, 1, b"one")
            deadline = time.monotonic() + 5
            while len(got) < 3 and time.monotonic() < deadline:
                got.update(lanes.collect())
            self.assertEqual(got, {0: "zero", 1: "one", 2: "two"})
            self.assertEqual(lanes.pending, set())
            self.assertEqual(vec.envs[1]._proc.sent, [{"op": "step", "action": 1}])

    def test_reset_carries_the_lane_labels_flag(self):
        vec = FakeVec(1, labels=True)
        with Lanes(vec) as lanes:
            lanes.reset(0, {"mode": "run", "seed": "S"})
            self.assertEqual(vec.envs[0]._proc.sent, [{"mode": "run", "seed": "S", "op": "reset", "labels": True}])

    def test_engine_error_raises_in_main_thread(self):
        vec = FakeVec(2)
        with Lanes(vec) as lanes:
            lanes.step(0, 0)
            lanes.step(1, 0)
            answer(vec, 1, EngineError("illegal action"))
            with self.assertRaisesRegex(EngineError, "illegal action"):
                lanes.collect()

    def test_process_exit_raises_in_main_thread(self):
        vec = FakeVec(1)
        with Lanes(vec) as lanes:
            lanes.step(0, 0)
            # What _Process.recv raises when the pipe reaches end of file.
            answer(vec, 0, EngineError("engine process exited (return code 1)"))
            with self.assertRaises(EngineError):
                lanes.collect()

    def test_collect_without_requests_does_not_block(self):
        with Lanes(FakeVec(1)) as lanes:
            with self.assertRaises(RuntimeError):
                lanes.collect()

    def test_shutdown_ends_readers_even_after_an_exception(self):
        vec = FakeVec(4)
        with self.assertRaises(ZeroDivisionError):
            with Lanes(vec) as lanes:
                lanes.step(0, 0)
                1 / 0
        self.assertTrue(all(e._proc.closed for e in vec.envs))
        self.assertFalse(any(t.is_alive() for t in lanes.threads))

    def test_shutdown_returns_when_a_reader_stays_blocked(self):
        class Stuck(FakeVec):
            def close(self):
                pass

        lanes = Lanes(Stuck(2))
        started = time.monotonic()
        lanes.close()
        self.assertLess(time.monotonic() - started, 5)
        # Daemon threads cannot keep the interpreter alive.
        self.assertTrue(all(t.daemon for t in lanes.threads))


if __name__ == "__main__":
    unittest.main()
