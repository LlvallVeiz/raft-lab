"""Discrete-event simulator: virtual time, message delivery, faults.

One seeded ``random.Random`` drives election timeouts and message
delays, so a scenario with a given seed replays bit-for-bit.  Events
(election timeouts, heartbeat ticks, message deliveries) sit in a heap
ordered by (virtual time, sequence number).

Fault model:
* ``partition(groups)`` -- messages between different groups are
  dropped; messages inside a group flow.  ``heal()`` removes it.
* ``crash(id)`` / ``restart(id)`` -- a crashed node sends/receives
  nothing and its timers do not fire; persistent state survives.
* Message delay is uniform in [min_delay_ms, max_delay_ms]; there is
  no reordering guarantee beyond what the delays produce, and no
  message duplication (Raft tolerates both, but delay + partition +
  crash already exercise the interesting paths).
"""

from __future__ import annotations

import heapq
import itertools
import random
from typing import Any, Callable, Optional

from .log import LogEntry, noop
from .node import Node, Role

ELECTION_TIMEOUT_MIN_MS = 150
ELECTION_TIMEOUT_MAX_MS = 300
HEARTBEAT_INTERVAL_MS = 50


class Simulator:
    def __init__(
        self,
        num_nodes: int = 5,
        seed: int = 0,
        min_delay_ms: int = 1,
        max_delay_ms: int = 5,
        election_timeout_ms: tuple[int, int] = (
            ELECTION_TIMEOUT_MIN_MS,
            ELECTION_TIMEOUT_MAX_MS,
        ),
        heartbeat_interval_ms: int = HEARTBEAT_INTERVAL_MS,
    ) -> None:
        if num_nodes < 1:
            raise ValueError("need at least one node")
        self.rng = random.Random(seed)
        self.seed = seed
        self.now: int = 0  # virtual time, milliseconds
        self.min_delay_ms = min_delay_ms
        self.max_delay_ms = max_delay_ms
        self.election_timeout_ms = election_timeout_ms
        self.heartbeat_interval_ms = heartbeat_interval_ms

        ids = list(range(num_nodes))
        self.nodes: dict[int, Node] = {
            i: Node(i, [p for p in ids if p != i]) for i in ids
        }
        self.majority = num_nodes // 2 + 1

        self._queue: list[tuple[int, int, str, dict[str, Any]]] = []
        self._seq = itertools.count()
        self.events_processed = 0
        self.messages_sent = 0
        self.messages_dropped = 0

        self.crashed: set[int] = set()
        self._blocked: set[frozenset[int]] = set()  # partition cuts

        # Per-node election timer generation: bumping it invalidates
        # any timeout event already queued for that node.
        self._timer_gen: dict[int, int] = {i: 0 for i in ids}
        # Leader heartbeat generation (per leadership term).
        self._heartbeat_gen: dict[int, int] = {i: 0 for i in ids}

        # Bookkeeping for the invariant checker.
        self.leaders_by_term: dict[int, set[int]] = {}
        self.leader_history: list[dict[str, Any]] = []  # term/id/log copy
        self.committed_entries: dict[int, tuple[LogEntry, int]] = {}
        # index -> (entry, term in which a leader committed it)

        # Read-index bookkeeping: read_id -> set of acking node ids.
        self._read_acks: dict[int, set[int]] = {}
        self._next_read_id = itertools.count(1)

        for node_id in ids:
            self._reset_election_timer(node_id)

    # -- event plumbing ----------------------------------------------

    def _schedule(self, delay_ms: int, kind: str, payload: dict[str, Any]) -> None:
        heapq.heappush(
            self._queue, (self.now + delay_ms, next(self._seq), kind, payload)
        )

    def _reset_election_timer(self, node_id: int) -> None:
        self._timer_gen[node_id] += 1
        gen = self._timer_gen[node_id]
        lo, hi = self.election_timeout_ms
        timeout = self.rng.randint(lo, hi)
        self._schedule(timeout, "election_timeout",
                       {"node": node_id, "gen": gen})

    def _send(self, src: int, dst: int, message: dict[str, Any]) -> None:
        self.messages_sent += 1
        if src in self.crashed or dst in self.crashed:
            self.messages_dropped += 1
            return
        if frozenset((src, dst)) in self._blocked:
            self.messages_dropped += 1
            return
        delay = self.rng.randint(self.min_delay_ms, self.max_delay_ms)
        self._schedule(delay, "deliver",
                       {"src": src, "dst": dst, "message": message})

    def run(self, duration_ms: int) -> None:
        """Advance virtual time by ``duration_ms``."""
        self.run_until_time(self.now + duration_ms)

    def run_until_time(self, end_ms: int) -> None:
        while self._queue and self._queue[0][0] <= end_ms:
            when, _seq, kind, payload = heapq.heappop(self._queue)
            self.now = max(self.now, when)
            self.events_processed += 1
            if kind == "election_timeout":
                self._on_election_timeout(payload["node"], payload["gen"])
            elif kind == "heartbeat":
                self._on_heartbeat(payload["node"], payload["gen"])
            elif kind == "deliver":
                self._deliver(payload["src"], payload["dst"], payload["message"])
        self.now = max(self.now, end_ms)

    def run_until(self, predicate: Callable[["Simulator"], bool],
                  timeout_ms: int = 5000) -> bool:
        """Run event-by-event until ``predicate`` holds or time runs out."""
        deadline = self.now + timeout_ms
        while not predicate(self):
            if not self._queue or self._queue[0][0] > deadline:
                self.now = max(self.now, deadline)
                return predicate(self)
            when, _seq, kind, payload = heapq.heappop(self._queue)
            self.now = max(self.now, when)
            self.events_processed += 1
            if kind == "election_timeout":
                self._on_election_timeout(payload["node"], payload["gen"])
            elif kind == "heartbeat":
                self._on_heartbeat(payload["node"], payload["gen"])
            elif kind == "deliver":
                self._deliver(payload["src"], payload["dst"], payload["message"])
        return True

    # -- elections (section 5.2) --------------------------------------

    def _on_election_timeout(self, node_id: int, gen: int) -> None:
        if gen != self._timer_gen[node_id] or node_id in self.crashed:
            return
        node = self.nodes[node_id]
        if node.is_leader:
            return  # leaders do not time out; heartbeats keep them leader
        self._start_election(node)

    def _start_election(self, node: Node) -> None:
        node.current_term += 1
        node.role = Role.CANDIDATE
        node.voted_for = node.id
        node.votes_received = {node.id}
        node.leader_id = None
        self._reset_election_timer(node.id)
        if len(node.votes_received) >= self.majority:
            self._become_leader(node)
            return
        for peer in node.peers:
            self._send(node.id, peer, {
                "type": "request_vote",
                "term": node.current_term,
                "candidate_id": node.id,
                "last_log_index": node.log.last_index,
                "last_log_term": node.log.last_term,
            })

    def _become_leader(self, node: Node) -> None:
        node.role = Role.LEADER
        node.leader_id = node.id
        node.next_index = {p: node.log.last_index + 1 for p in node.peers}
        node.match_index = {p: 0 for p in node.peers}
        self.leaders_by_term.setdefault(node.current_term, set()).add(node.id)
        # Append a no-op in the new term so entries from earlier terms
        # can be committed indirectly (sections 5.4.2 and 8).
        node.log.append(LogEntry(node.current_term, noop()))
        self.leader_history.append({
            "term": node.current_term,
            "leader_id": node.id,
            "log": node.log.copy(),
            "time_ms": self.now,
        })
        if node.advance_commit_index():
            self._record_committed(node)
        self._heartbeat_gen[node.id] += 1
        self._broadcast_append(node)
        self._schedule(self.heartbeat_interval_ms, "heartbeat",
                       {"node": node.id, "gen": self._heartbeat_gen[node.id]})

    def _on_heartbeat(self, node_id: int, gen: int) -> None:
        if gen != self._heartbeat_gen[node_id] or node_id in self.crashed:
            return
        node = self.nodes[node_id]
        if not node.is_leader:
            return
        self._broadcast_append(node)
        self._schedule(self.heartbeat_interval_ms, "heartbeat",
                       {"node": node_id, "gen": gen})

    # -- replication (section 5.3) ------------------------------------

    def _broadcast_append(self, leader: Node, read_id: Optional[int] = None) -> None:
        for peer in leader.peers:
            self._send_append(leader, peer, read_id=read_id)

    def _send_append(self, leader: Node, peer: int,
                     read_id: Optional[int] = None) -> None:
        next_idx = leader.next_index.get(peer, leader.log.last_index + 1)
        prev_index = next_idx - 1
        prev_term = leader.log.term_at(prev_index) or 0
        entries = leader.log.slice_from(next_idx)
        self._send(leader.id, peer, {
            "type": "append_entries",
            "term": leader.current_term,
            "leader_id": leader.id,
            "prev_log_index": prev_index,
            "prev_log_term": prev_term,
            "entries": entries,
            "leader_commit": leader.commit_index,
            "read_id": read_id,
        })

    def _record_committed(self, leader: Node) -> None:
        for index in range(1, leader.commit_index + 1):
            if index not in self.committed_entries:
                entry = leader.log.entry_at(index)
                if entry is not None:
                    self.committed_entries[index] = (entry, leader.current_term)

    # -- message delivery ---------------------------------------------

    def _deliver(self, src: int, dst: int, message: dict[str, Any]) -> None:
        if dst in self.crashed or src in self.crashed:
            self.messages_dropped += 1
            return
        if frozenset((src, dst)) in self._blocked:
            self.messages_dropped += 1
            return
        node = self.nodes[dst]
        mtype = message["type"]

        if mtype == "request_vote":
            resp = node.handle_request_vote(
                message["term"], message["candidate_id"],
                message["last_log_index"], message["last_log_term"],
            )
            if node.election_timer_reset_requested:
                node.election_timer_reset_requested = False
                self._reset_election_timer(dst)
            self._send(dst, src, {
                "type": "request_vote_response",
                "term": resp["term"],
                "vote_granted": resp["vote_granted"],
                "voter_id": dst,
            })

        elif mtype == "request_vote_response":
            if message["term"] > node.current_term:
                node._step_down(message["term"])
                self._reset_election_timer(dst)
                return
            if node.role is Role.CANDIDATE and message["vote_granted"]:
                node.votes_received.add(message["voter_id"])
                if len(node.votes_received) >= self.majority:
                    self._become_leader(node)

        elif mtype == "append_entries":
            resp = node.handle_append_entries(
                message["term"], message["leader_id"],
                message["prev_log_index"], message["prev_log_term"],
                list(message["entries"]), message["leader_commit"],
            )
            if node.election_timer_reset_requested:
                node.election_timer_reset_requested = False
                self._reset_election_timer(dst)
            self._send(dst, src, {
                "type": "append_entries_response",
                "term": resp["term"],
                "success": resp["success"],
                "match_index": resp["match_index"],
                "conflict_index": resp["conflict_index"],
                "conflict_term": resp["conflict_term"],
                "follower_id": dst,
                "read_id": message.get("read_id"),
            })

        elif mtype == "append_entries_response":
            if message["term"] > node.current_term:
                node._step_down(message["term"])
                self._reset_election_timer(dst)
                return
            if not node.is_leader:
                return
            follower = message["follower_id"]
            if message.get("read_id") is not None and message["success"]:
                self._read_acks.setdefault(message["read_id"], set()).add(follower)
            if message["success"]:
                match = message["match_index"]
                if match > node.match_index.get(follower, 0):
                    node.match_index[follower] = match
                node.next_index[follower] = max(
                    node.match_index[follower] + 1, 1)
                if node.advance_commit_index():
                    self._record_committed(node)
                    # Propagate the new commit index promptly.
                    self._broadcast_append(node)
            else:
                # Back next_index up, using the conflict hint when given
                # (skip a whole term at once, section 5.3).
                hint = message.get("conflict_index")
                if hint is not None:
                    # If we have entries of the conflicting term, jump to
                    # just after our last such entry.
                    conflict_term = message.get("conflict_term")
                    if conflict_term is not None:
                        ours = [i for i, e in enumerate(node.log.entries, 1)
                                if e.term == conflict_term]
                        if ours:
                            hint = ours[-1] + 1
                    node.next_index[follower] = max(1, min(
                        node.next_index.get(follower, 1), hint))
                else:
                    node.next_index[follower] = max(
                        1, node.next_index.get(follower, 1) - 1)
                self._send_append(node, follower)

    # -- client interface ----------------------------------------------

    def leader(self) -> Optional[Node]:
        """The leader with the highest term among live nodes, if any."""
        leaders = [n for n in self.nodes.values()
                   if n.is_leader and n.id not in self.crashed]
        if not leaders:
            return None
        return max(leaders, key=lambda n: (n.current_term, n.id))

    def leaders(self) -> list[Node]:
        return [n for n in self.nodes.values()
                if n.is_leader and n.id not in self.crashed]

    def elect_leader(self, timeout_ms: int = 5000) -> Optional[Node]:
        self.run_until(lambda s: s.leader() is not None, timeout_ms)
        return self.leader()

    def submit(self, command: dict[str, Any],
               leader_id: Optional[int] = None) -> Optional[tuple[int, int]]:
        """Append a client command on a leader; returns (leader, index).

        Returns ``None`` when no (specified) leader exists.  The entry
        is only *appended* here -- use :meth:`submit_and_wait` or run
        the simulation and check ``commit_index`` for durability.
        """
        node = self.nodes[leader_id] if leader_id is not None else self.leader()
        if node is None or not node.is_leader or node.id in self.crashed:
            return None
        index = node.log.append(LogEntry(node.current_term, dict(command)))
        if node.advance_commit_index():  # single-node cluster
            self._record_committed(node)
        self._broadcast_append(node)
        return node.id, index

    def submit_and_wait(self, command: dict[str, Any],
                        timeout_ms: int = 5000,
                        leader_id: Optional[int] = None) -> bool:
        """Submit and run until the entry commits on that leader."""
        submitted = self.submit(command, leader_id=leader_id)
        if submitted is None:
            return False
        lid, index = submitted
        return self.run_until(
            lambda s: s.nodes[lid].commit_index >= index, timeout_ms)

    def linearizable_read(self, key: str, timeout_ms: int = 2000,
                          leader_id: Optional[int] = None) -> Any:
        """Read-index style linearizable read (section 8, simplified).

        The leader records its commit index as the read index, then
        confirms it is still leader of its term by collecting
        AppendEntries acknowledgements from a majority, waits until
        its state machine has applied up to the read index, and only
        then reads.  A partitioned ex-leader cannot collect a majority
        of acks, so the read fails instead of returning stale data.

        Simplification vs. the paper: acks are tied to a read id sent
        on one heartbeat round rather than batched, and no lease clock
        is used.
        """
        leader = (self.nodes[leader_id] if leader_id is not None
                  else self.leader())
        if leader is None or not leader.is_leader:
            raise RuntimeError("no leader available for read")
        if len(self.nodes) == 1:
            return leader.kv.get(key)
        read_index = leader.commit_index
        read_id = next(self._next_read_id)
        self._read_acks[read_id] = {leader.id}
        term = leader.current_term
        self._broadcast_append(leader, read_id=read_id)
        confirmed = self.run_until(
            lambda s: len(s._read_acks.get(read_id, set())) >= s.majority
            and leader.is_leader and leader.current_term == term,
            timeout_ms,
        )
        acks = self._read_acks.pop(read_id, set())
        if not confirmed or len(acks) < self.majority:
            raise RuntimeError(
                "leader could not confirm leadership with a majority; "
                "refusing possibly-stale read"
            )
        self.run_until(lambda s: leader.last_applied >= read_index, timeout_ms)
        return leader.kv.get(key)

    # -- fault injection ------------------------------------------------

    def partition(self, groups: list[list[int]]) -> None:
        """Cut all message flow between different groups."""
        self._blocked = set()
        for i, group_a in enumerate(groups):
            for group_b in groups[i + 1:]:
                for a in group_a:
                    for b in group_b:
                        self._blocked.add(frozenset((a, b)))

    def heal(self) -> None:
        self._blocked = set()

    def crash(self, node_id: int) -> None:
        self.crashed.add(node_id)
        self._timer_gen[node_id] += 1  # timers stop firing
        self._heartbeat_gen[node_id] += 1

    def restart(self, node_id: int) -> None:
        self.crashed.discard(node_id)
        self.nodes[node_id].restart()
        self._reset_election_timer(node_id)

    # -- reporting -------------------------------------------------------

    def summaries(self) -> list[dict[str, Any]]:
        out = []
        for node in self.nodes.values():
            summary = node.summary()
            summary["crashed"] = node.id in self.crashed
            out.append(summary)
        return out
