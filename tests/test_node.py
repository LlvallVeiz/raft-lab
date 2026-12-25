"""Unit tests for Node RPC handlers, the log, and the KV machine."""

import unittest

from raft_lab.kv import KVStateMachine
from raft_lab.log import LogEntry, RaftLog, del_cmd, incr_cmd, noop, set_cmd
from raft_lab.node import Node, Role


def entries(*terms):
    return [LogEntry(t, set_cmd(f"k{i}", i)) for i, t in enumerate(terms, 1)]


def node_with_log(node_id=0, peers=(1, 2), terms=(), term=0):
    node = Node(node_id, list(peers))
    node.current_term = term
    for entry in entries(*terms):
        node.log.append(entry)
    return node


class TestLog(unittest.TestCase):
    def test_one_based_indices(self):
        log = RaftLog()
        self.assertEqual(log.last_index, 0)
        self.assertEqual(log.last_term, 0)
        self.assertEqual(log.append(LogEntry(1, noop())), 1)
        self.assertEqual(log.term_at(0), 0)
        self.assertEqual(log.term_at(1), 1)
        self.assertIsNone(log.term_at(2))

    def test_truncate_from_removes_suffix(self):
        log = RaftLog(entries(1, 1, 2, 2))
        self.assertEqual(log.truncate_from(3), 2)
        self.assertEqual([e.term for e in log], [1, 1])

    def test_merge_truncates_conflicting_suffix(self):
        log = RaftLog(entries(1, 1, 2))
        log.merge(2, [LogEntry(3, set_cmd("x", 1)), LogEntry(3, set_cmd("y", 2))])
        self.assertEqual([e.term for e in log], [1, 1, 3, 3])
        self.assertEqual(log.entry_at(3).command["key"], "x")

    def test_merge_is_idempotent(self):
        log = RaftLog(entries(1, 2))
        batch = [LogEntry(2, set_cmd("k2", 2)), LogEntry(2, set_cmd("k3", 3))]
        log.merge(1, batch)
        log.merge(1, batch)  # retried AppendEntries
        self.assertEqual(len(log), 3)


class TestKV(unittest.TestCase):
    def test_apply_in_order_set_incr_del(self):
        kv = KVStateMachine()
        kv.apply(1, LogEntry(1, set_cmd("a", 5)))
        kv.apply(2, LogEntry(1, incr_cmd("a", 3)))
        kv.apply(3, LogEntry(1, set_cmd("b", "x")))
        kv.apply(4, LogEntry(1, del_cmd("b")))
        self.assertEqual(kv.snapshot(), {"a": 8})
        self.assertEqual(kv.last_applied, 4)

    def test_noop_changes_nothing(self):
        kv = KVStateMachine()
        kv.apply(1, LogEntry(1, noop()))
        self.assertEqual(kv.snapshot(), {})

    def test_out_of_order_apply_rejected(self):
        kv = KVStateMachine()
        with self.assertRaises(ValueError):
            kv.apply(2, LogEntry(1, set_cmd("a", 1)))

    def test_unknown_op_rejected(self):
        kv = KVStateMachine()
        with self.assertRaises(ValueError):
            kv.apply(1, LogEntry(1, {"op": "explode"}))


class TestRequestVote(unittest.TestCase):
    def test_grants_vote_to_up_to_date_candidate(self):
        node = node_with_log(terms=(1, 1), term=1)
        resp = node.handle_request_vote(2, 1, last_log_index=2, last_log_term=1)
        self.assertTrue(resp["vote_granted"])
        self.assertEqual(node.voted_for, 1)
        self.assertEqual(node.current_term, 2)

    def test_rejects_stale_term(self):
        node = node_with_log(term=3)
        resp = node.handle_request_vote(2, 1, 0, 0)
        self.assertFalse(resp["vote_granted"])
        self.assertEqual(resp["term"], 3)

    def test_rejects_candidate_with_older_last_term(self):
        # Our log ends in term 3; candidate's ends in term 2 even though
        # it is longer.  Last term is compared first (5.4.1).
        node = node_with_log(terms=(1, 3), term=3)
        resp = node.handle_request_vote(4, 1, last_log_index=10, last_log_term=2)
        self.assertFalse(resp["vote_granted"])

    def test_rejects_candidate_with_shorter_log_same_term(self):
        node = node_with_log(terms=(1, 2, 2), term=2)
        resp = node.handle_request_vote(3, 1, last_log_index=2, last_log_term=2)
        self.assertFalse(resp["vote_granted"])

    def test_grants_candidate_with_newer_last_term_even_if_shorter(self):
        node = node_with_log(terms=(1, 1, 1), term=1)
        resp = node.handle_request_vote(2, 1, last_log_index=1, last_log_term=2)
        self.assertTrue(resp["vote_granted"])

    def test_one_vote_per_term(self):
        node = node_with_log(term=1)
        self.assertTrue(node.handle_request_vote(2, 1, 0, 0)["vote_granted"])
        self.assertFalse(node.handle_request_vote(2, 2, 0, 0)["vote_granted"])
        # ...but the same candidate asking again is fine (retry).
        self.assertTrue(node.handle_request_vote(2, 1, 0, 0)["vote_granted"])

    def test_higher_term_steps_down_leader(self):
        node = node_with_log(term=1)
        node.role = Role.LEADER
        node.handle_request_vote(5, 1, 0, 0)
        self.assertEqual(node.role, Role.FOLLOWER)
        self.assertEqual(node.current_term, 5)
        self.assertIsNone(node.voted_for if node.voted_for != 1 else None)


class TestAppendEntries(unittest.TestCase):
    def test_rejects_stale_leader_term(self):
        node = node_with_log(term=3)
        resp = node.handle_append_entries(2, 1, 0, 0, entries(2), 0)
        self.assertFalse(resp["success"])
        self.assertEqual(len(node.log), 0)

    def test_heartbeat_recognizes_leader(self):
        node = node_with_log(term=1)
        node.role = Role.CANDIDATE
        resp = node.handle_append_entries(2, 1, 0, 0, [], 0)
        self.assertTrue(resp["success"])
        self.assertEqual(node.role, Role.FOLLOWER)
        self.assertEqual(node.leader_id, 1)
        self.assertTrue(node.election_timer_reset_requested)

    def test_consistency_check_log_too_short(self):
        node = node_with_log(terms=(1,), term=1)
        resp = node.handle_append_entries(1, 1, 5, 1, entries(1), 0)
        self.assertFalse(resp["success"])
        self.assertEqual(resp["conflict_index"], 2)  # last_index + 1
        self.assertIsNone(resp["conflict_term"])

    def test_consistency_check_term_mismatch_gives_hint(self):
        node = node_with_log(terms=(1, 2, 2), term=2)
        resp = node.handle_append_entries(3, 1, 3, 1, [], 0)
        self.assertFalse(resp["success"])
        self.assertEqual(resp["conflict_term"], 2)
        self.assertEqual(resp["conflict_index"], 2)  # first index of term 2

    def test_append_and_truncate_conflict(self):
        node = node_with_log(terms=(1, 1, 2), term=2)
        new = [LogEntry(3, set_cmd("x", 9))]
        resp = node.handle_append_entries(3, 1, 2, 1, new, 0)
        self.assertTrue(resp["success"])
        self.assertEqual(resp["match_index"], 3)
        self.assertEqual([e.term for e in node.log], [1, 1, 3])

    def test_leader_commit_advances_and_applies(self):
        node = node_with_log(term=1)
        batch = [LogEntry(1, set_cmd("a", 1)), LogEntry(1, incr_cmd("a", 4))]
        node.handle_append_entries(1, 1, 0, 0, batch, leader_commit=0)
        self.assertEqual(node.commit_index, 0)
        self.assertEqual(node.kv.snapshot(), {})
        node.handle_append_entries(1, 1, 2, 1, [], leader_commit=2)
        self.assertEqual(node.commit_index, 2)
        self.assertEqual(node.kv.snapshot(), {"a": 5})

    def test_commit_never_past_log_end(self):
        node = node_with_log(terms=(1,), term=1)
        node.handle_append_entries(1, 1, 1, 1, [], leader_commit=99)
        self.assertEqual(node.commit_index, 1)


class TestCommitRule(unittest.TestCase):
    def make_leader(self, terms, term, peers=(1, 2)):
        node = node_with_log(terms=terms, term=term, peers=peers)
        node.role = Role.LEADER
        node.match_index = {p: 0 for p in peers}
        return node

    def test_majority_replication_commits_current_term(self):
        leader = self.make_leader((1, 1), term=1)
        leader.match_index = {1: 2, 2: 0}
        self.assertTrue(leader.advance_commit_index())
        self.assertEqual(leader.commit_index, 2)

    def test_minority_replication_does_not_commit(self):
        leader = self.make_leader((1, 1), term=1, peers=(1, 2, 3, 4))
        leader.match_index = {1: 2, 2: 0, 3: 0, 4: 0}
        self.assertFalse(leader.advance_commit_index())
        self.assertEqual(leader.commit_index, 0)

    def test_median_match_index_is_commit_candidate(self):
        leader = self.make_leader((1, 1, 1, 1), term=1, peers=(1, 2, 3, 4))
        leader.match_index = {1: 4, 2: 3, 3: 1, 4: 0}
        # match values [4(leader),4,3,1,0] -> median 3
        leader.advance_commit_index()
        self.assertEqual(leader.commit_index, 3)

    def test_previous_term_entry_not_committed_by_counting(self):
        # Figure 8 rule: a term-2 leader must not commit a term-1 entry
        # just because a majority holds it.
        leader = self.make_leader((1, 1), term=2)
        leader.match_index = {1: 2, 2: 2}
        self.assertFalse(leader.advance_commit_index())
        self.assertEqual(leader.commit_index, 0)

    def test_previous_term_commits_indirectly_via_current_term(self):
        leader = self.make_leader((1, 1), term=2)
        leader.match_index = {1: 2, 2: 2}
        leader.advance_commit_index()
        leader.log.append(LogEntry(2, noop()))
        leader.match_index = {1: 3, 2: 0}
        self.assertTrue(leader.advance_commit_index())
        self.assertEqual(leader.commit_index, 3)  # term-1 entries ride along

    def test_follower_never_advances_commit_by_counting(self):
        node = node_with_log(terms=(1,), term=1)
        node.match_index = {1: 1, 2: 1}
        self.assertFalse(node.advance_commit_index())


if __name__ == "__main__":
    unittest.main()
