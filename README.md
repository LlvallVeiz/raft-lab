# raft-lab

A discrete-event simulator of the **Raft consensus algorithm**, written
from scratch in pure Python (standard library only). It implements the
protocol from Ongaro & Ousterhout, *"In Search of an Understandable
Consensus Algorithm"* (USENIX ATC 2014) closely enough to experiment
with elections, log replication, network partitions, and crash/restart
— and to check Raft's safety properties mechanically after every run.

This is a teaching/research simulator, **not** a production Raft
implementation: there is no real networking, no disk persistence, and
no membership changes (see [Limitations](#limitations)).

## Quick start

Requires Python 3.10+. No dependencies.

```bash
# Seeded end-to-end scenario: elect, replicate 10 commands,
# partition the leader into a minority, heal, converge.
python3 -m raft_lab simulate --seed 7 --nodes 5 --commands 10

# Just elect a leader.
python3 -m raft_lab elect --seed 7 --nodes 5

# Minority/majority partition demo.
python3 -m raft_lab partition --seed 7

# Randomized run with a crash/restart, then check safety invariants.
python3 -m raft_lab invariants --seed 3 --nodes 5 --commands 20

# Run the test suite (51 tests).
python3 -m unittest discover -s tests -v
```

Example output (`simulate`, abridged):

```
seed=7 nodes=5
elected leader: node 3 (term 1)
replicated 10/10 commands; counter=10
partition: minority [3, 0] (old leader 3) vs majority [1, 2, 4]
  minority write committed: False (expected False)
  majority leader: node 1 (term 4), write committed: True
heal partition
  post-heal write committed: True
INVARIANTS: OK (election safety, log matching, state machine safety, leader completeness)
```

## Using it as a library

```python
from raft_lab import Simulator, set_cmd, incr_cmd, check_invariants

sim = Simulator(num_nodes=5, seed=42)   # seeded => fully deterministic
leader = sim.elect_leader()
sim.submit_and_wait(set_cmd("x", 1))    # replicate + commit
sim.submit_and_wait(incr_cmd("x", 41))
print(sim.linearizable_read("x"))       # 42, via read-index confirmation

# Fault injection:
others = [i for i in sim.nodes if i != leader.id]
sim.partition([[leader.id, others[0]], others[1:]])  # leader in minority
sim.run(1000)                                 # majority elects a new leader
sim.heal()
sim.crash(0); sim.run(500); sim.restart(0)    # persistent state survives

assert check_invariants(sim) == []
```

Virtual time only advances when you call `sim.run(ms)` /
`sim.run_until(predicate, timeout_ms)`, and one seeded RNG drives
election timeouts and message delays, so the same seed always replays
the exact same run (there is a test for this).

## What is implemented

| Mechanism | Raft paper | Where |
|---|---|---|
| Follower / candidate / leader states, terms as a logical clock | §5.1 | `raft_lab/node.py` |
| Randomized election timeouts (150–300 ms), 50 ms heartbeats | §5.2 | `raft_lab/network.py` |
| RequestVote with one-vote-per-term | §5.2 | `Node.handle_request_vote` |
| Election restriction: vote only for a log at least as up-to-date (last term, then length) | §5.4.1 | `Node.handle_request_vote` |
| AppendEntries consistency check (`prevLogIndex`/`prevLogTerm`) | §5.3 | `Node.handle_append_entries` |
| Conflict truncation of a follower's divergent suffix | §5.3 | `RaftLog.merge` / `truncate_from` |
| Conflict hints so the leader backs `nextIndex` up by a term at a time | §5.3 | AppendEntries response |
| Commit index = median of `matchIndex` (majority replication) | §5.3 | `Node.advance_commit_index` |
| Only current-term entries commit by counting replicas; older entries commit indirectly (Figure 8 rule) | §5.4.2 | `Node.advance_commit_index` |
| Leader appends a no-op on election | §5.4.2, §8 | `Simulator._become_leader` |
| Client commands applied in log order to a KV state machine (`set`/`del`/`incr`/`noop`) | §5.3 | `raft_lab/kv.py` |
| Linearizable reads, read-index style (leader confirms with a majority heartbeat round before reading) | §8 | `Simulator.linearizable_read` |
| Network partitions (drop between groups), heal | — (fault model) | `Simulator.partition` / `heal` |
| Crash/restart with persistent `currentTerm`/`votedFor`/log | §5.1, Fig. 2 | `Simulator.crash` / `restart`, `Node.restart` |
| Safety invariant checker: Election Safety, Log Matching, State Machine Safety, Leader Completeness | §5.4, Fig. 3 | `raft_lab/invariants.py` |

Log indices are 1-based exactly as in the paper, so the code reads the
same way Figure 2 is written.

### Design notes

- **Discrete events, not threads.** Election timeouts, heartbeat ticks
  and message deliveries are events in a heap ordered by
  `(virtual_time, sequence)`. Runs are fast (a multi-second scenario
  takes milliseconds) and perfectly reproducible per seed.
- **RPC handlers are pure-ish.** `Node.handle_request_vote` and
  `Node.handle_append_entries` mutate only the node and return a
  response dict; the simulator owns time, delivery, partitions and
  crashes. That makes the protocol rules unit-testable without the
  simulator (see `tests/test_node.py`).
- **Message model.** Delay is uniform in 1–5 ms (configurable). No
  duplication; partitions and crashes drop messages. Raft tolerates
  reordering/duplication too, but delay + partition + crash already
  exercise the safety-critical paths.
- **Read-index, simplified.** The leader records its commit index,
  sends one heartbeat round tagged with a read id, waits for majority
  acknowledgements in its term, then reads after applying up to the
  read index. A partitioned ex-leader cannot collect a majority, so
  the read raises instead of returning stale data (tested). No lease
  clock is used, and reads are not batched.
- **Invariant checker is observational.** It inspects the final state
  plus bookkeeping recorded during the run (leaders per term,
  election-time log snapshots, committed entries and the term that
  committed them). Leader Completeness is checked against those
  snapshots, which is stronger than only looking at the final leader.

## Project layout

```
raft_lab/
  __init__.py     public API re-exports
  __main__.py     python3 -m raft_lab
  log.py          LogEntry, RaftLog (merge/truncate), command helpers
  kv.py           KV state machine, applied-entry record
  node.py         Node state + RequestVote/AppendEntries handlers,
                  leader commit rule, restart
  network.py      Simulator: event queue, elections, replication,
                  partitions, crash/restart, client API, reads
  invariants.py   safety property checker
  cli.py          simulate / elect / partition / invariants commands
tests/
  test_node.py        unit tests: log, KV, vote restriction,
                      consistency check, truncation, commit rule
  test_simulator.py   integration: elections, replication, partitions,
                      crash/restart, reads, determinism, randomized
                      invariant runs over several seeds
```

## Limitations

- **Simulation only.** No sockets, no serialization, no fsync. In a
  real deployment the persistent state (`currentTerm`, `votedFor`,
  log) must reach stable storage before replying to RPCs; here it
  simply survives the simulated crash in memory. The applied KV state
  also survives restart (a real system would rebuild it by replaying
  the committed log or from a snapshot).
- **No membership changes** (§6), **no log compaction / snapshots**
  (§7), no Pre-Vote (§9.6) — a rejoined stale node with an inflated
  term will disrupt the leader once before a fresh election settles;
  safety is preserved (tested), liveness takes one extra election.
- **No client session/dedup logic** (§8): a retried client command
  would be appended twice. Commands here are submitted once.
- Batching is naive: AppendEntries sends the whole suffix from
  `nextIndex`. Fine at simulator scale, not a throughput model.

## References

- Ongaro, D. & Ousterhout, J. (2014). *In Search of an Understandable
  Consensus Algorithm.* USENIX ATC '14. — protocol, Figure 2 (state /
  RPC summary), Figure 3 (safety properties), Figure 8 (why leaders
  cannot commit previous-term entries by counting).
- Ongaro, D. (2014). *Consensus: Bridging Theory and Practice.*
  PhD dissertation, Stanford. — read-index/lease reads, Pre-Vote,
  membership changes in depth.
- <https://raft.github.io> — paper, visualizations, implementations.
