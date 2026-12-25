"""Replicated log for Raft (paper section 5.3).

Log indices are 1-based, exactly as in the Raft paper: index 0 means
"no entry", ``last_log_index`` is ``len(log)``, and the entry at index
``i`` lives at ``entries[i - 1]``.  Keeping the paper's numbering makes
the AppendEntries consistency check (prevLogIndex / prevLogTerm) read
the same way it is written in Figure 2 of Ongaro & Ousterhout (2014).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class LogEntry:
    """One log entry: the term that created it and a client command.

    Commands are plain JSON-shaped dicts, e.g.
    ``{"op": "set", "key": "x", "value": 1}`` or ``{"op": "noop"}``.
    """

    term: int
    command: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"term": self.term, "command": dict(self.command)}


def noop() -> dict[str, Any]:
    """The no-op command a leader appends on election (section 8)."""
    return {"op": "noop"}


def set_cmd(key: str, value: Any) -> dict[str, Any]:
    return {"op": "set", "key": key, "value": value}


def del_cmd(key: str) -> dict[str, Any]:
    return {"op": "del", "key": key}


def incr_cmd(key: str, delta: int = 1) -> dict[str, Any]:
    return {"op": "incr", "key": key, "delta": delta}


@dataclass
class RaftLog:
    """An append-only log with conflict truncation."""

    entries: list[LogEntry] = field(default_factory=list)

    @property
    def last_index(self) -> int:
        return len(self.entries)

    @property
    def last_term(self) -> int:
        return self.entries[-1].term if self.entries else 0

    def term_at(self, index: int) -> Optional[int]:
        """Term of the entry at 1-based ``index``; 0 for index 0.

        Returns ``None`` when the index is past the end of the log.
        """
        if index == 0:
            return 0
        if 1 <= index <= len(self.entries):
            return self.entries[index - 1].term
        return None

    def entry_at(self, index: int) -> Optional[LogEntry]:
        if 1 <= index <= len(self.entries):
            return self.entries[index - 1]
        return None

    def append(self, entry: LogEntry) -> int:
        """Append one entry; returns its 1-based index."""
        self.entries.append(entry)
        return len(self.entries)

    def slice_from(self, index: int) -> list[LogEntry]:
        """Entries from 1-based ``index`` to the end (may be empty)."""
        if index > len(self.entries):
            return []
        return list(self.entries[max(index, 1) - 1:])

    def truncate_from(self, index: int) -> int:
        """Delete the entry at ``index`` and everything after it.

        Returns how many entries were removed.  This is the follower-side
        conflict resolution of section 5.3: an existing entry that
        conflicts with a new one (same index, different term) is deleted
        together with all entries that follow it.
        """
        if index < 1:
            raise ValueError("log indices are 1-based")
        if index > len(self.entries):
            return 0
        removed = len(self.entries) - (index - 1)
        del self.entries[index - 1:]
        return removed

    def merge(self, prev_log_index: int, new_entries: Iterable[LogEntry]) -> int:
        """Merge entries sent by a leader after ``prev_log_index``.

        Entries that already exist with the same term are kept (so a
        retried AppendEntries is idempotent); the first conflicting entry
        truncates the log and the rest are appended.  Returns the index
        of the last entry covered by this merge.
        """
        index = prev_log_index
        for entry in new_entries:
            index += 1
            existing = self.entry_at(index)
            if existing is None:
                self.entries.append(entry)
            elif existing.term != entry.term:
                self.truncate_from(index)
                self.entries.append(entry)
            # else: same index and term => same entry (Log Matching
            # Property), keep it as-is.
        return index

    def first_index_of_term(self, term: int) -> Optional[int]:
        for i, entry in enumerate(self.entries, start=1):
            if entry.term == term:
                return i
        return None

    def copy(self) -> "RaftLog":
        return RaftLog(list(self.entries))

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        body = ", ".join(f"{i}:{e.term}" for i, e in enumerate(self.entries, 1))
        return f"RaftLog([{body}])"
