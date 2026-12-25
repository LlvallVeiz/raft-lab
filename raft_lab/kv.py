"""Key-value state machine applied from the committed log prefix.

Every node applies committed entries in log order (paper section 5.3),
so two nodes that have applied up to the same index hold identical
state -- that is the State Machine Safety property checked in
``invariants.py``.
"""

from __future__ import annotations

from typing import Any

from .log import LogEntry


class KVStateMachine:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}
        # index -> (term, command) actually applied, for safety checks.
        self.applied: dict[int, tuple[int, dict[str, Any]]] = {}
        self.last_applied: int = 0
        self.results: dict[int, Any] = {}

    def apply(self, index: int, entry: LogEntry) -> Any:
        """Apply the entry at ``index``.  Indices must increase by one."""
        if index != self.last_applied + 1:
            raise ValueError(
                f"entries must be applied in order: expected "
                f"{self.last_applied + 1}, got {index}"
            )
        cmd = entry.command
        op = cmd.get("op")
        result: Any = None
        if op == "noop":
            result = None
        elif op == "set":
            self.data[cmd["key"]] = cmd.get("value")
            result = cmd.get("value")
        elif op == "del":
            result = self.data.pop(cmd["key"], None)
        elif op == "incr":
            new_value = int(self.data.get(cmd["key"], 0)) + int(cmd.get("delta", 1))
            self.data[cmd["key"]] = new_value
            result = new_value
        else:
            raise ValueError(f"unknown command op: {op!r}")
        self.applied[index] = (entry.term, dict(cmd))
        self.results[index] = result
        self.last_applied = index
        return result

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def snapshot(self) -> dict[str, Any]:
        return dict(self.data)
