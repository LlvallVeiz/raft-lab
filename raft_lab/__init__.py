"""raft-lab: a discrete-event Raft consensus simulator.

Implements the protocol from Ongaro & Ousterhout, "In Search of an
Understandable Consensus Algorithm" (USENIX ATC 2014): leader election
with randomized timeouts and the election restriction, log replication
with the AppendEntries consistency check, the current-term commit rule,
partitions, crash/restart, a KV state machine, read-index style reads,
and a safety invariant checker.
"""

from .invariants import assert_invariants, check_invariants
from .kv import KVStateMachine
from .log import LogEntry, RaftLog, del_cmd, incr_cmd, noop, set_cmd
from .network import Simulator
from .node import Node, Role

__all__ = [
    "KVStateMachine",
    "LogEntry",
    "Node",
    "RaftLog",
    "Role",
    "Simulator",
    "assert_invariants",
    "check_invariants",
    "del_cmd",
    "incr_cmd",
    "noop",
    "set_cmd",
]

__version__ = "0.1.0"
