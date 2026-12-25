"""A single Raft server: persistent + volatile state and RPC handlers.

The RPC handlers here are (almost) pure functions of the node's state:
they mutate the node and return a response dict, but they never send
messages themselves.  The simulator in ``network.py`` owns time, message
delivery, partitions and crashes, and drives elections/heartbeats.

State split follows Figure 2 of the paper:

* Persistent (survives crash/restart): ``current_term``, ``voted_for``,
  ``log``.
* Volatile on all servers: ``commit_index``, ``last_applied`` (inside
  the KV state machine), ``role``, ``leader_id``.
* Volatile on leaders: ``next_index``, ``match_index``.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from .kv import KVStateMachine
from .log import LogEntry, RaftLog


class Role(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class Node:
    def __init__(self, node_id: int, peers: list[int]) -> None:
        self.id = node_id
        self.peers = list(peers)  # every other node id

        # --- persistent state (section 5.1, Figure 2) ---
        self.current_term: int = 0
        self.voted_for: Optional[int] = None
        self.log = RaftLog()

        # --- volatile state ---
        self.role = Role.FOLLOWER
        self.commit_index: int = 0
        self.leader_id: Optional[int] = None
        self.kv = KVStateMachine()

        # --- candidate state ---
        self.votes_received: set[int] = set()

        # --- leader state (reinitialized on election) ---
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}

        # Set by the simulator when this node must reset its election
        # timer (granted a vote / heard from a current leader).
        self.election_timer_reset_requested = False

    # -- helpers -----------------------------------------------------

    @property
    def is_leader(self) -> bool:
        return self.role is Role.LEADER

    @property
    def last_applied(self) -> int:
        return self.kv.last_applied

    def _step_down(self, term: int) -> None:
        """Discover a higher term: become follower (section 5.1)."""
        self.current_term = term
        self.voted_for = None
        self.role = Role.FOLLOWER
        self.votes_received = set()

    def apply_committed(self) -> list[int]:
        """Apply every committed-but-unapplied entry, in log order."""
        applied_now: list[int] = []
        while self.kv.last_applied < self.commit_index:
            index = self.kv.last_applied + 1
            entry = self.log.entry_at(index)
            if entry is None:  # pragma: no cover - defensive
                break
            self.kv.apply(index, entry)
            applied_now.append(index)
        return applied_now

    # -- RequestVote RPC (section 5.2, 5.4.1) ------------------------

    def handle_request_vote(
        self,
        term: int,
        candidate_id: int,
        last_log_index: int,
        last_log_term: int,
    ) -> dict[str, Any]:
        """Reply to RequestVote.

        Vote is granted only if (a) we have not voted for someone else
        in this term and (b) the candidate's log is at least as
        up-to-date as ours: compare last log term first, then length
        (the Election Restriction, section 5.4.1).
        """
        if term < self.current_term:
            return {"term": self.current_term, "vote_granted": False}
        if term > self.current_term:
            self._step_down(term)

        log_up_to_date = (
            last_log_term > self.log.last_term
            or (
                last_log_term == self.log.last_term
                and last_log_index >= self.log.last_index
            )
        )
        can_vote = self.voted_for is None or self.voted_for == candidate_id
        granted = bool(can_vote and log_up_to_date)
        if granted:
            self.voted_for = candidate_id
            # Granting a vote resets the election timer (section 5.2).
            self.election_timer_reset_requested = True
        return {"term": self.current_term, "vote_granted": granted}

    # -- AppendEntries RPC (section 5.3) -----------------------------

    def handle_append_entries(
        self,
        term: int,
        leader_id: int,
        prev_log_index: int,
        prev_log_term: int,
        entries: list[LogEntry],
        leader_commit: int,
    ) -> dict[str, Any]:
        """Reply to AppendEntries (also used as heartbeat when empty).

        Consistency check: our log must contain an entry at
        ``prev_log_index`` whose term equals ``prev_log_term``.
        On mismatch we return a conflict hint (section 5.3, end) so the
        leader can back ``next_index`` up by a whole term at a time
        instead of one entry at a time.
        """
        if term < self.current_term:
            return {
                "term": self.current_term,
                "success": False,
                "match_index": 0,
                "conflict_index": None,
                "conflict_term": None,
            }
        if term > self.current_term:
            self._step_down(term)

        # A current-term leader exists: recognize it and do not start
        # an election while it keeps sending heartbeats (section 5.2).
        self.role = Role.FOLLOWER
        self.leader_id = leader_id
        self.votes_received = set()
        self.election_timer_reset_requested = True

        # Consistency check on the entry just before the new ones.
        if prev_log_index > 0:
            if self.log.last_index < prev_log_index:
                return {
                    "term": self.current_term,
                    "success": False,
                    "match_index": 0,
                    "conflict_index": self.log.last_index + 1,
                    "conflict_term": None,
                }
            actual_term = self.log.term_at(prev_log_index)
            if actual_term != prev_log_term:
                return {
                    "term": self.current_term,
                    "success": False,
                    "match_index": 0,
                    "conflict_index": self.log.first_index_of_term(actual_term),
                    "conflict_term": actual_term,
                }

        last_new_index = self.log.merge(prev_log_index, entries)

        # Advance commit index, never past what we actually hold.
        if leader_commit > self.commit_index:
            self.commit_index = min(leader_commit, max(last_new_index, 0)
                                    if entries else self.log.last_index)
            self.apply_committed()

        return {
            "term": self.current_term,
            "success": True,
            "match_index": prev_log_index + len(entries),
            "conflict_index": None,
            "conflict_term": None,
        }

    # -- leader-side commit rule (sections 5.3, 5.4.2) ---------------

    def advance_commit_index(self) -> bool:
        """Leader only: advance commit_index if a majority replicated.

        The candidate commit index is the median of matchIndex over the
        whole cluster (leader counts its own last index).  Crucially,
        only an entry from the leader's *current* term may be committed
        by counting replicas; older-term entries commit only indirectly
        once a current-term entry above them commits (Figure 8 rule,
        section 5.4.2).
        """
        if not self.is_leader:
            return False
        match_values = sorted(
            [self.log.last_index]
            + [self.match_index.get(peer, 0) for peer in self.peers]
        )
        # Median: for n servers the (n//2)-th smallest (0-based) is the
        # largest index stored on a majority.
        candidate = match_values[len(match_values) // 2]
        if candidate > self.commit_index:
            entry = self.log.entry_at(candidate)
            if entry is not None and entry.term == self.current_term:
                self.commit_index = candidate
                self.apply_committed()
                return True
        return False

    # -- crash / restart ---------------------------------------------

    def restart(self) -> None:
        """Restart after a crash.

        Persistent state (current_term, voted_for, log) survives, as
        does the applied KV state in this simulator.  Volatile leader /
        candidate state is discarded and the node comes back as a
        follower with no known leader (section 5.1).
        """
        self.role = Role.FOLLOWER
        self.leader_id = None
        self.votes_received = set()
        self.next_index = {}
        self.match_index = {}

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role.value,
            "term": self.current_term,
            "voted_for": self.voted_for,
            "log_len": self.log.last_index,
            "commit_index": self.commit_index,
            "last_applied": self.last_applied,
            "kv": self.kv.snapshot(),
        }
