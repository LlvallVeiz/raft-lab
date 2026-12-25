"""Safety invariant checks (paper section 5.4, Figure 3).

Checked properties:

* **Election Safety** -- at most one leader per term.
* **Log Matching** -- if two logs contain an entry with the same index
  and term, the logs are identical in all entries up to that index.
* **State Machine Safety** -- if a server has applied the entry at an
  index, no other server applies a different entry at that index.
* **Leader Completeness** -- if an entry is committed in a term, that
  entry is present in the log of every leader of every higher term
  (checked against the log snapshot taken when each leader was
  elected, plus every currently-live leader).
* **Commit monotonicity / applied prefix** -- commit_index never
  exceeds the log, last_applied never exceeds commit_index, and every
  applied index is a contiguous prefix starting at 1.
"""

from __future__ import annotations

from typing import Any

from .network import Simulator


def check_invariants(sim: Simulator) -> list[str]:
    """Return a list of violation descriptions; empty means safe."""
    violations: list[str] = []
    nodes = list(sim.nodes.values())

    # Election Safety.
    for term, leaders in sorted(sim.leaders_by_term.items()):
        if len(leaders) > 1:
            violations.append(
                f"Election Safety: term {term} had leaders {sorted(leaders)}"
            )

    # Log Matching.
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            shared = min(a.log.last_index, b.log.last_index)
            for index in range(1, shared + 1):
                ea, eb = a.log.entry_at(index), b.log.entry_at(index)
                if ea is not None and eb is not None and ea.term == eb.term:
                    prefix_a = [(e.term, e.command)
                                for e in a.log.entries[:index]]
                    prefix_b = [(e.term, e.command)
                                for e in b.log.entries[:index]]
                    if prefix_a != prefix_b:
                        violations.append(
                            f"Log Matching: nodes {a.id} and {b.id} share "
                            f"index {index} term {ea.term} but prefixes differ"
                        )
                        break

    # State Machine Safety.
    applied_by_index: dict[int, tuple[int, Any, int]] = {}
    for node in nodes:
        for index, (term, command) in sorted(node.kv.applied.items()):
            previous = applied_by_index.get(index)
            if previous is None:
                applied_by_index[index] = (term, command, node.id)
            elif previous[0] != term or previous[1] != command:
                violations.append(
                    f"State Machine Safety: index {index} applied as "
                    f"(term {previous[0]}, {previous[1]}) by node "
                    f"{previous[2]} but (term {term}, {command}) by "
                    f"node {node.id}"
                )

    # Leader Completeness, against election-time snapshots.
    for index, (entry, commit_term) in sorted(sim.committed_entries.items()):
        for record in sim.leader_history:
            if record["term"] > commit_term:
                held = record["log"].entry_at(index)
                if held is None or held.term != entry.term \
                        or held.command != entry.command:
                    violations.append(
                        f"Leader Completeness: entry {index} committed in "
                        f"term {commit_term} missing from leader "
                        f"{record['leader_id']} of term {record['term']}"
                    )
        for leader in sim.leaders():
            if leader.current_term > commit_term:
                held = leader.log.entry_at(index)
                if held is None or held.term != entry.term \
                        or held.command != entry.command:
                    violations.append(
                        f"Leader Completeness: committed entry {index} "
                        f"missing from live leader {leader.id}"
                    )

    # Per-node commit/apply sanity.
    for node in nodes:
        if node.commit_index > node.log.last_index:
            violations.append(
                f"node {node.id}: commit_index {node.commit_index} past "
                f"log end {node.log.last_index}"
            )
        if node.last_applied > node.commit_index:
            violations.append(
                f"node {node.id}: last_applied {node.last_applied} past "
                f"commit_index {node.commit_index}"
            )
        applied_indices = sorted(node.kv.applied)
        if applied_indices != list(range(1, node.last_applied + 1)):
            violations.append(
                f"node {node.id}: applied indices {applied_indices} are "
                f"not a contiguous prefix"
            )

    return violations


def assert_invariants(sim: Simulator) -> None:
    violations = check_invariants(sim)
    if violations:
        raise AssertionError("Raft safety violations:\n" + "\n".join(violations))
