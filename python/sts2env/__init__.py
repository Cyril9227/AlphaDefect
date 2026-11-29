"""Python interface to the headless Slay the Spire 2 engine.

Sts2Env: one engine process; VecEnv: several processes in parallel. Observation format: 观测格式.md at the repo root.
"""
from .protocol import Obs, DecisionKind, ActionKind, TokenKind, Zone
from .env import Sts2Env, VecEnv, EngineError

__all__ = ["Obs", "DecisionKind", "ActionKind", "TokenKind", "Zone", "Sts2Env", "VecEnv", "EngineError"]
