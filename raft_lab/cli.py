"""Command line interface.

Subcommands:
  simulate    seeded end-to-end scenario: elect, replicate N commands,
              partition the leader into a minority, heal, converge.
  elect       elect a leader and print the cluster state.
  partition   minority/majority partition demo.
  invariants  randomized run (commands + a partition + a crash) and
              check every safety invariant.
"""

from __future__ import annotations

import argparse
import sys

from .invariants import check_invariants
from .log import incr_cmd, set_cmd
from .network import Simulator


def _print_state(sim: Simulator) -> None:
    for s in sim.summaries():
        state = "CRASHED" if s["crashed"] else s["role"]
        print(
            f"  node {s['id']}: {state:<9} term={s['term']} "
            f"log_len={s['log_len']} commit={s['commit_index']} "
            f"applied={s['last_applied']} kv={s['kv']}"
        )


def _report_invariants(sim: Simulator) -> int:
    violations = check_invariants(sim)
    if violations:
        print("INVARIANTS: VIOLATED")
        for violation in violations:
            print(f"  - {violation}")
        return 1
    print("INVARIANTS: OK (election safety, log matching, state machine "
          "safety, leader completeness)")
    return 0


def cmd_elect(args: argparse.Namespace) -> int:
    sim = Simulator(num_nodes=args.nodes, seed=args.seed)
    leader = sim.elect_leader()
    sim.run(300)  # let heartbeats settle followers
    print(f"seed={args.seed} nodes={args.nodes} virtual_time={sim.now}ms")
    if leader is None:
        print("no leader elected")
        return 1
    print(f"leader: node {leader.id} (term {leader.current_term})")
    _print_state(sim)
    return _report_invariants(sim)


def _partition_scenario(sim: Simulator, commands: int) -> None:
    """Shared body for simulate/partition: assumes a leader exists and
    ``commands`` entries are already committed."""
    leader = sim.leader()
    assert leader is not None
    others = [n.id for n in sim.nodes.values() if n.id != leader.id]
    minority = [leader.id, others[0]]
    majority = others[1:]
    print(f"partition: minority {minority} (old leader {leader.id}) "
          f"vs majority {majority}")
    sim.partition([minority, majority])

    submitted = sim.submit(set_cmd("minority_write", "lost"),
                           leader_id=leader.id)
    sim.run(800)  # majority side elects a new leader meanwhile
    new_leader = sim.leader()
    minority_committed = (
        submitted is not None
        and sim.nodes[leader.id].commit_index >= submitted[1]
    )
    print(f"  minority write committed: {minority_committed} "
          f"(expected False)")
    if new_leader is not None and new_leader.id in majority:
        ok = sim.submit_and_wait(set_cmd("majority_write", "kept"),
                                 leader_id=new_leader.id)
        print(f"  majority leader: node {new_leader.id} "
              f"(term {new_leader.current_term}), write committed: {ok}")
    _print_state(sim)

    print("heal partition")
    sim.heal()
    sim.run(1000)
    ok = sim.submit_and_wait(set_cmd("after_heal", "converged"))
    sim.run(500)
    print(f"  post-heal write committed: {ok}")
    _print_state(sim)


def cmd_simulate(args: argparse.Namespace) -> int:
    sim = Simulator(num_nodes=args.nodes, seed=args.seed)
    leader = sim.elect_leader()
    if leader is None:
        print("no leader elected")
        return 1
    print(f"seed={args.seed} nodes={args.nodes}")
    print(f"elected leader: node {leader.id} (term {leader.current_term})")
    committed = 0
    for i in range(args.commands):
        if sim.submit_and_wait(incr_cmd("counter")):
            committed += 1
    sim.run(300)
    print(f"replicated {committed}/{args.commands} commands; "
          f"counter={sim.leader().kv.get('counter')}")
    _print_state(sim)
    if args.nodes >= 5:
        _partition_scenario(sim, args.commands)
    else:
        print("(partition demo needs >= 5 nodes; skipping)")
    print(f"virtual_time={sim.now}ms events={sim.events_processed} "
          f"messages_sent={sim.messages_sent} "
          f"dropped={sim.messages_dropped}")
    return _report_invariants(sim)


def cmd_partition(args: argparse.Namespace) -> int:
    sim = Simulator(num_nodes=max(args.nodes, 5), seed=args.seed)
    leader = sim.elect_leader()
    if leader is None:
        print("no leader elected")
        return 1
    print(f"seed={args.seed} nodes={len(sim.nodes)}")
    print(f"elected leader: node {leader.id} (term {leader.current_term})")
    for i in range(3):
        sim.submit_and_wait(set_cmd(f"k{i}", i))
    sim.run(200)
    _partition_scenario(sim, 3)
    return _report_invariants(sim)


def cmd_invariants(args: argparse.Namespace) -> int:
    sim = Simulator(num_nodes=args.nodes, seed=args.seed)
    leader = sim.elect_leader()
    if leader is None:
        print("no leader elected")
        return 1
    for i in range(args.commands):
        sim.submit_and_wait(set_cmd(f"key{i % 5}", i))
        if i == args.commands // 2 and args.nodes >= 3:
            victim = next(n.id for n in sim.nodes.values()
                          if n.id != sim.leader().id)
            print(f"crashing node {victim} mid-run")
            sim.crash(victim)
            sim.run(400)
            print(f"restarting node {victim}")
            sim.restart(victim)
    sim.run(800)
    print(f"seed={args.seed} nodes={args.nodes} commands={args.commands} "
          f"virtual_time={sim.now}ms events={sim.events_processed}")
    _print_state(sim)
    return _report_invariants(sim)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="raft-lab",
        description="Raft consensus simulator (Ongaro & Ousterhout, 2014)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func, help_text in [
        ("simulate", cmd_simulate, "elect, replicate, partition, heal"),
        ("elect", cmd_elect, "elect a leader"),
        ("partition", cmd_partition, "minority/majority partition demo"),
        ("invariants", cmd_invariants, "randomized run + invariant check"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--nodes", type=int, default=5)
        if name in ("simulate", "invariants"):
            p.add_argument("--commands", type=int, default=10)
        p.set_defaults(func=func)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
