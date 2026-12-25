"""Integration tests: elections, replication, partitions, crashes."""

import unittest

from raft_lab.invariants import check_invariants
from raft_lab.log import incr_cmd, set_cmd
from raft_lab.network import Simulator
from raft_lab.node import Role


def elected(nodes=5, seed=7):
    sim = Simulator(num_nodes=nodes, seed=seed)
    leader = sim.elect_leader()
    assert leader is not None
    sim.run(300)
    return sim, sim.leader()


def committed_kv(sim):
    return sim.leader().kv.snapshot()


class TestElection(unittest.TestCase):
    def test_single_leader_elected(self):
        sim, leader = elected()
        self.assertEqual(len(sim.leaders()), 1)
        self.assertEqual(sim.leaders()[0].id, leader.id)

    def test_leader_stable_under_heartbeats(self):
        sim, leader = elected()
        term = leader.current_term
        sim.run(3000)
        self.assertEqual(len(sim.leaders()), 1)
        self.assertEqual(sim.leader().id, leader.id)
        self.assertEqual(sim.leader().current_term, term)

    def test_at_most_one_leader_per_term_many_seeds(self):
        for seed in range(10):
            sim = Simulator(num_nodes=5, seed=seed)
            sim.run(2000)
            for term, leaders in sim.leaders_by_term.items():
                self.assertLessEqual(len(leaders), 1, f"seed {seed} term {term}")
            self.assertEqual(check_invariants(sim), [])

    def test_single_node_cluster_elects_itself_and_commits(self):
        sim = Simulator(num_nodes=1, seed=1)
        leader = sim.elect_leader()
        self.assertIsNotNone(leader)
        self.assertTrue(sim.submit_and_wait(set_cmd("solo", 1)))
        self.assertEqual(sim.nodes[0].kv.get("solo"), 1)

    def test_two_node_cluster(self):
        sim, _ = elected(nodes=2, seed=3)
        self.assertTrue(sim.submit_and_wait(set_cmd("a", 1)))
        sim.run(300)
        self.assertEqual(sim.nodes[0].kv.snapshot(), sim.nodes[1].kv.snapshot())


class TestReplication(unittest.TestCase):
    def test_commands_replicate_to_all_nodes(self):
        sim, leader = elected()
        for i in range(10):
            self.assertTrue(sim.submit_and_wait(set_cmd(f"k{i}", i)))
        sim.run(500)
        for node in sim.nodes.values():
            self.assertEqual(node.commit_index, leader.commit_index)
            self.assertEqual(node.kv.snapshot(), leader.kv.snapshot())

    def test_kv_apply_order_preserved(self):
        sim, leader = elected()
        sim.submit_and_wait(set_cmd("x", 1))
        sim.submit_and_wait(incr_cmd("x", 10))
        sim.submit_and_wait(incr_cmd("x", 100))
        sim.run(300)
        for node in sim.nodes.values():
            self.assertEqual(node.kv.get("x"), 111)

    def test_submit_without_leader_returns_none(self):
        sim = Simulator(num_nodes=3, seed=5)  # no time has passed
        self.assertIsNone(sim.submit(set_cmd("a", 1)))

    def test_lagging_follower_catches_up(self):
        sim, leader = elected()
        lagging = next(n.id for n in sim.nodes.values() if n.id != leader.id)
        sim.crash(lagging)
        for i in range(5):
            self.assertTrue(sim.submit_and_wait(set_cmd(f"k{i}", i)))
        sim.restart(lagging)
        sim.run(1000)
        self.assertEqual(sim.nodes[lagging].kv.snapshot(),
                         sim.leader().kv.snapshot())
        self.assertEqual(sim.nodes[lagging].log.last_index,
                         sim.leader().log.last_index)


class TestPartition(unittest.TestCase):
    def partition_leader_minority(self, sim):
        leader = sim.leader()
        others = [n.id for n in sim.nodes.values() if n.id != leader.id]
        minority = [leader.id, others[0]]
        majority = others[1:]
        sim.partition([minority, majority])
        return leader, minority, majority

    def test_minority_cannot_commit(self):
        sim, _ = elected()
        sim.submit_and_wait(set_cmd("before", 1))
        old_leader, minority, _majority = self.partition_leader_minority(sim)
        submitted = sim.submit(set_cmd("minority_write", "lost"),
                               leader_id=old_leader.id)
        sim.run(1500)
        self.assertLess(old_leader.commit_index, submitted[1])

    def test_majority_side_elects_and_commits(self):
        sim, _ = elected()
        sim.submit_and_wait(set_cmd("before", 1))
        _old, _minority, majority = self.partition_leader_minority(sim)
        sim.run(1000)
        new_leader = sim.leader()
        self.assertIn(new_leader.id, majority)
        self.assertTrue(sim.submit_and_wait(
            set_cmd("majority_write", "kept"), leader_id=new_leader.id))
        self.assertEqual(new_leader.kv.get("majority_write"), "kept")
        self.assertEqual(new_leader.kv.get("before"), 1)

    def test_heal_converges_logs_and_discards_minority_write(self):
        sim, _ = elected()
        sim.submit_and_wait(set_cmd("before", 1))
        old_leader, _minority, _majority = self.partition_leader_minority(sim)
        sim.submit(set_cmd("minority_write", "lost"), leader_id=old_leader.id)
        sim.run(1000)
        sim.submit_and_wait(set_cmd("majority_write", "kept"),
                            leader_id=sim.leader().id)
        sim.heal()
        sim.run(1000)
        self.assertTrue(sim.submit_and_wait(set_cmd("after_heal", True)))
        sim.run(500)
        leader = sim.leader()
        for node in sim.nodes.values():
            self.assertEqual(
                [(e.term, e.command) for e in node.log.entries],
                [(e.term, e.command) for e in leader.log.entries],
            )
            self.assertEqual(node.kv.snapshot(), leader.kv.snapshot())
            self.assertNotIn("minority_write", node.kv.snapshot())
        self.assertEqual(len(sim.leaders()), 1)
        self.assertEqual(check_invariants(sim), [])

    def test_old_leader_steps_down_after_heal(self):
        sim, _ = elected()
        old_leader, _m, _maj = self.partition_leader_minority(sim)
        sim.run(1000)
        sim.heal()
        sim.run(1000)
        self.assertNotEqual(old_leader.role, Role.LEADER)


class TestCrashRestart(unittest.TestCase):
    def test_persistent_state_survives_restart(self):
        sim, leader = elected()
        sim.submit_and_wait(set_cmd("a", 1))
        sim.run(300)
        follower = next(n for n in sim.nodes.values() if n.id != leader.id)
        term_before = follower.current_term
        voted_before = follower.voted_for
        log_before = [(e.term, e.command) for e in follower.log.entries]
        sim.crash(follower.id)
        sim.run(500)
        sim.restart(follower.id)
        self.assertEqual(follower.current_term, term_before)
        self.assertEqual(follower.voted_for, voted_before)
        self.assertEqual([(e.term, e.command) for e in follower.log.entries],
                         log_before)
        self.assertEqual(follower.role, Role.FOLLOWER)

    def test_leader_crash_new_leader_elected_data_kept(self):
        sim, leader = elected()
        for i in range(3):
            sim.submit_and_wait(set_cmd(f"k{i}", i))
        sim.run(300)
        sim.crash(leader.id)
        sim.run(1500)
        new_leader = sim.leader()
        self.assertIsNotNone(new_leader)
        self.assertNotEqual(new_leader.id, leader.id)
        self.assertEqual(new_leader.kv.snapshot(), {"k0": 0, "k1": 1, "k2": 2})
        self.assertTrue(sim.submit_and_wait(set_cmd("after", 99)))

    def test_restarted_old_leader_rejoins_as_follower(self):
        sim, leader = elected()
        sim.submit_and_wait(set_cmd("a", 1))
        sim.crash(leader.id)
        sim.run(1500)
        sim.submit_and_wait(set_cmd("b", 2))
        sim.restart(leader.id)
        sim.run(1000)
        self.assertNotEqual(sim.nodes[leader.id].role, Role.LEADER)
        self.assertEqual(sim.nodes[leader.id].kv.snapshot(),
                         sim.leader().kv.snapshot())

    def test_majority_crash_halts_progress_but_keeps_data(self):
        sim, leader = elected()
        sim.submit_and_wait(set_cmd("a", 1))
        sim.run(300)
        victims = [n.id for n in sim.nodes.values() if n.id != leader.id][:3]
        for victim in victims:
            sim.crash(victim)
        submitted = sim.submit(set_cmd("b", 2), leader_id=leader.id)
        sim.run(1000)
        self.assertLess(leader.commit_index, submitted[1])
        for victim in victims:
            sim.restart(victim)
        sim.run(1500)
        self.assertTrue(sim.submit_and_wait(set_cmd("c", 3)))
        self.assertEqual(check_invariants(sim), [])


class TestReads(unittest.TestCase):
    def test_linearizable_read_returns_latest_committed(self):
        sim, _ = elected()
        sim.submit_and_wait(set_cmd("x", "v1"))
        self.assertEqual(sim.linearizable_read("x"), "v1")
        sim.submit_and_wait(set_cmd("x", "v2"))
        self.assertEqual(sim.linearizable_read("x"), "v2")

    def test_partitioned_ex_leader_refuses_stale_read(self):
        sim, leader = elected()
        sim.submit_and_wait(set_cmd("x", "old"))
        others = [n.id for n in sim.nodes.values() if n.id != leader.id]
        sim.partition([[leader.id, others[0]], others[1:]])
        sim.run(1000)
        sim.submit_and_wait(set_cmd("x", "new"), leader_id=sim.leader().id)
        with self.assertRaises(RuntimeError):
            sim.linearizable_read("x", timeout_ms=600, leader_id=leader.id)
        self.assertEqual(sim.linearizable_read("x"), "new")


class TestDeterminismAndInvariants(unittest.TestCase):
    def scenario(self, seed):
        sim = Simulator(num_nodes=5, seed=seed)
        sim.elect_leader()
        for i in range(6):
            sim.submit_and_wait(incr_cmd("counter"))
        leader = sim.leader()
        others = [n.id for n in sim.nodes.values() if n.id != leader.id]
        sim.partition([[leader.id, others[0]], others[1:]])
        sim.submit(set_cmd("minority", 1), leader_id=leader.id)
        sim.run(1000)
        sim.submit_and_wait(set_cmd("majority", 1), leader_id=sim.leader().id)
        sim.heal()
        sim.run(800)
        sim.submit_and_wait(set_cmd("final", True))
        sim.run(400)
        return sim

    def test_same_seed_same_outcome(self):
        a, b = self.scenario(42), self.scenario(42)
        self.assertEqual(a.summaries(), b.summaries())
        self.assertEqual(a.leaders_by_term, b.leaders_by_term)
        self.assertEqual(a.events_processed, b.events_processed)
        self.assertEqual(a.now, b.now)

    def test_invariants_hold_across_seeds(self):
        for seed in range(8):
            sim = self.scenario(seed)
            self.assertEqual(check_invariants(sim), [], f"seed {seed}")
            self.assertEqual(sim.leader().kv.get("counter"), 6)

    def test_invariants_hold_with_crashes_across_seeds(self):
        for seed in range(5):
            sim = Simulator(num_nodes=5, seed=100 + seed)
            sim.elect_leader()
            for i in range(8):
                sim.submit_and_wait(set_cmd(f"k{i}", i))
                if i == 3:
                    victim = next(n.id for n in sim.nodes.values()
                                  if n.id != sim.leader().id)
                    sim.crash(victim)
                if i == 5:
                    sim.restart(victim)
            sim.run(800)
            self.assertEqual(check_invariants(sim), [], f"seed {seed}")

    def test_stale_node_cannot_win_election_after_heal(self):
        # Node isolated while entries commit, then rejoins with a much
        # higher term but a stale log: the election restriction must
        # keep committed data safe (Leader Completeness).
        sim, leader = elected(nodes=3, seed=11)
        stale = next(n.id for n in sim.nodes.values() if n.id != leader.id)
        sim.crash(stale)
        for i in range(4):
            sim.submit_and_wait(set_cmd(f"k{i}", i))
        sim.restart(stale)
        sim.partition([[stale], [n.id for n in sim.nodes.values()
                                  if n.id != stale]])
        sim.run(2000)  # stale node keeps timing out, term climbs
        self.assertGreater(sim.nodes[stale].current_term,
                           sim.leader().current_term)
        sim.heal()
        sim.run(2000)
        self.assertTrue(sim.submit_and_wait(set_cmd("final", 1)))
        sim.run(500)
        self.assertEqual(sim.leader().kv.get("k3"), 3)
        self.assertEqual(sim.nodes[stale].kv.snapshot(),
                         sim.leader().kv.snapshot())
        self.assertEqual(check_invariants(sim), [])


if __name__ == "__main__":
    unittest.main()
