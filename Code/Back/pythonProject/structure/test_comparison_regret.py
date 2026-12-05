"""Regret evaluation stays outside the inference random stream."""
import asyncio
import json
import os
import random
import unittest
from pathlib import Path

import numpy as np
import torch

from structure.comparison_experiment import (
    MAX_REGRET_RANDOM_SAMPLES,
    actual_regret_ratio,
    estimated_maximum_regret_history,
    evaluate_recorded_arm,
    make_choice_provider,
    theoretical_guarantee,
)
from structure.hyperplane import Hyperplane
from structure.hyperplane_set import HyperplaneSet
from structure.point import Point
from structure.point_set import PointSet


ROOT = Path(__file__).resolve().parent.parent
INPUT_NAME = "_regret_probe_org.txt"
INPUT_PATH = ROOT / "input" / INPUT_NAME


def _points():
    coords = [
        [0.95, 0.05],
        [0.05, 0.95],
        [0.40, 0.45],
        [0.70, 0.20],
    ]
    return [Point(2, id=i, coord=np.array(c, dtype=float)) for i, c in enumerate(coords)]


def _pset():
    pset = PointSet(P=_points(), org_filename=INPUT_NAME)
    pset.attributes = ["year", "price"]
    return pset


def _utility():
    u = Point(2)
    u.coord = np.array([0.6, 0.4], dtype=float)
    return u


def _write_org():
    INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = ["4 2"]
    for point in _points():
        lines.append(" ".join(str(float(v)) for v in point.coord))
    INPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _norms_of(utility_range):
    return [plane.norm.tolist() for plane in utility_range.hyperplanes]


def _fresh_range():
    return HyperplaneSet(2)


def _cut_range():
    utility_range = HyperplaneSet(2)
    utility_range.hyperplanes.append(Hyperplane(p1=_points()[0], p2=_points()[1]))
    utility_range.set_ext_pts()
    return utility_range


def _rng_snapshot():
    torch_state = torch.get_rng_state().clone()
    return np.random.get_state(), random.getstate(), torch_state


def _rng_equal(before, after):
    np_before, py_before, torch_before = before
    np_after, py_after, torch_after = after
    return (
        np_before[0] == np_after[0]
        and np.array_equal(np_before[1], np_after[1])
        and np_before[2:] == np_after[2:]
        and py_before == py_after
        and torch.equal(torch_before, torch_after)
    )


class GuaranteeTests(unittest.TestCase):
    def test_three_display_states_stay_distinct(self):
        self.assertEqual(
            theoretical_guarantee("EA", "lemma6_terminal")["guarantee_code"],
            "epsilon_regret",
        )
        self.assertEqual(
            theoretical_guarantee("AA", "epsilon_met")["guarantee_code"],
            "lemma9_approximation",
        )
        for algorithm, code in (
            ("AA", "max_questions"),
            ("AA", "no_candidates"),
            ("AA", "all_pairs_asked"),
            ("EA", "max_questions"),
            ("EA", "all_pairs_asked"),
            ("EA", "epsilon_met"),
            ("AA", "lemma6_terminal"),
        ):
            self.assertEqual(
                theoretical_guarantee(algorithm, code)["guarantee_code"],
                "forced",
            )


class RegretMetricTests(unittest.TestCase):
    def test_actual_ratio_uses_returned_id_and_rejects_nonpositive_denominator(self):
        pset = _pset()
        u = _utility()
        best_id = max(pset.points, key=lambda p: float(u.dot_prod(p))).id
        other_id = next(p.id for p in pset.points if p.id != best_id)
        scored = actual_regret_ratio(u, pset, other_id)
        best_utility = float(u.dot_prod(next(p for p in pset.points if p.id == best_id)))
        other_utility = float(u.dot_prod(next(p for p in pset.points if p.id == other_id)))
        self.assertAlmostEqual(
            scored["actual_regret_ratio"],
            (best_utility - other_utility) / best_utility,
        )
        self.assertEqual(scored["best_id"], best_id)

        zeros = PointSet(P=[Point(2, id=0, coord=np.zeros(2)), Point(2, id=1, coord=np.zeros(2))])
        self.assertIsNone(actual_regret_ratio(u, zeros, 0)["actual_regret_ratio"])

    def test_each_round_uses_its_own_hyperplanes_and_not_the_global_rng(self):
        pset = _pset()
        early = _fresh_range()
        later = _cut_range()
        rounds = [
            {"phase": "before_answer", "round": 1, "hyperplanes": _norms_of(later)},
            {"phase": "after_update", "round": 1, "hyperplanes": _norms_of(early)},
            {"phase": "after_update", "round": 2, "hyperplanes": _norms_of(later)},
        ]
        final = {"phase": "final", "round": 2, "hyperplanes": [], "result_id": 0}
        np.random.seed(5)
        random.seed(5)
        torch.manual_seed(5)
        np.random.rand()
        before = _rng_snapshot()
        history = estimated_maximum_regret_history(rounds, final, pset)
        self.assertTrue(_rng_equal(before, _rng_snapshot()))
        self.assertEqual([row["round"] for row in history], [1, 2])
        self.assertEqual(MAX_REGRET_RANDOM_SAMPLES, 9999)
        alone = estimated_maximum_regret_history(
            [{"phase": "after_update", "round": 1, "hyperplanes": _norms_of(early)}],
            None,
            pset,
        )
        self.assertAlmostEqual(
            history[0]["estimated_maximum_regret_ratio"],
            alone[0]["estimated_maximum_regret_ratio"],
        )
        self.assertNotAlmostEqual(
            history[0]["estimated_maximum_regret_ratio"],
            history[1]["estimated_maximum_regret_ratio"],
        )

    def test_evaluation_reads_result_id_and_does_not_write_regret_file(self):
        pset = _pset()
        u = _utility()
        final = {
            "result_id": 0,
            "hyperplanes": _norms_of(_fresh_range()),
            "tree": {"p1": [9, 9], "left": None, "right": None},
        }
        opened = []
        real_open = open

        def guard(file, *args, **kwargs):
            opened.append(str(file))
            if "regret_result" in str(file):
                raise AssertionError(file)
            return real_open(file, *args, **kwargs)

        import builtins
        builtins.open = guard
        try:
            scored = evaluate_recorded_arm(u, pset, final, [])
        finally:
            builtins.open = real_open
        direct = actual_regret_ratio(u, pset, 0)
        self.assertEqual(scored["actual_regret_ratio"], direct["actual_regret_ratio"])
        self.assertTrue(scored["maximum_regret_history"])
        self.assertFalse(any("regret_result" in name for name in opened))


class _HumanSocket:
    """Returns the same left-preferring choice the auto provider would return."""

    def __init__(self, u, pset):
        self.u = u
        self.pset = pset
        self.org = PointSet(pset.org_filename)
        self.choice = None

    def _id_for(self, coord):
        target = np.asarray(coord, dtype=float)
        for point in self.org.points:
            if np.allclose(point.coord, target):
                return int(point.id)
        raise AssertionError(f"asked car is not in the pool: {coord}")

    async def send(self, payload):
        data = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(data, dict) or data.get("message") != "Please select the car you prefer.":
            return
        left = next(point for point in self.pset.points if int(point.id) == self._id_for(data["data_group_1"]))
        right = next(point for point in self.pset.points if int(point.id) == self._id_for(data["data_group_2"]))
        choice, _meta = make_choice_provider(self.u)(left, right)
        self.choice = int(choice)

    async def recv(self):
        if self.choice is None:
            raise AssertionError("human socket received a read before the question")
        payload = json.dumps({"choice": self.choice})
        self.choice = None
        return payload


def _same_numbers(left, right):
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_same_numbers(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return np.allclose(left, right)
    return left == right


def _trajectory(recorder):
    frames = [frame for frame in recorder.snapshots["rounds"] if frame.get("phase") == "after_update"]
    rounds = []
    for decision, frame in zip(recorder.decisions, frames):
        rounds.append({
            "candidate_pair_ids": decision.get("candidate_pair_ids"),
            "choice": frame.get("automated_choice"),
            "hyperplanes": frame.get("hyperplanes"),
            "vertices": frame.get("vertices"),
        })
    final = recorder.snapshots.get("final") or {}
    return {
        "rounds": rounds,
        "result_id": final.get("result_id"),
        "stop_reason_code": final.get("stop_reason_code"),
    }


def _fingerprint(recorder):
    final = recorder.snapshots.get("final") or {}
    return {
        "questions": [
            {
                "round": decision.get("round"),
                "action_index": decision.get("action_index"),
                "candidate_pair_ids": decision.get("candidate_pair_ids"),
                "choice": decision.get("choice"),
                "left_id": decision.get("left_id"),
                "right_id": decision.get("right_id"),
            }
            for decision in recorder.decisions
        ],
        "result_id": final.get("result_id"),
        "stop_reason_code": final.get("stop_reason_code"),
    }


class InferenceUnchangedTests(unittest.TestCase):
    def test_aa_and_ea_match_with_evaluation_between_runs(self):
        import highRL
        import lowRL
        from structure.comparison_experiment import ArmRecorder

        _write_org()
        previous = os.getcwd()
        os.chdir(ROOT)
        aa_donor = highRL.Agent(
            gamma=0.80, epsilon=0.0, alpha=0.003, maxMemorySize=5000, batch_size=64,
            action_space_size=2, dim=2, is_gpu=False,
        )
        ea_donor = lowRL.AgentLow(
            gamma=0.80, epsilon=0.0, alpha=0.003, maxMemorySize=5000, batch_size=64,
            action_space_size=2, input_size=2 * (2 + 1 + 2 * 2) + 2 * 2, is_gpu=False,
        )
        weights = {
            "AA": aa_donor.Q_eval.state_dict(),
            "EA": ea_donor.Q_eval.state_dict(),
        }
        real_load = torch.load
        real_high = highRL._resolve_high_mdl_path
        real_low = lowRL._resolve_low_mdl_path

        def fake_load(path, map_location=None):
            name = "EA" if "low" in str(path) else "AA"
            return weights[name]

        torch.load = fake_load
        highRL._resolve_high_mdl_path = lambda *args, **kwargs: "probe_high.mdl"
        lowRL._resolve_low_mdl_path = lambda *args, **kwargs: "probe_low.mdl"
        result_dir = ROOT.parent / "result"
        try:
            first = {
                "AA": self._run("AA", highRL.highRL, "probe-aa-1"),
                "EA": self._run("EA", lowRL.lowRL, "probe-ea-1"),
            }
            for algorithm, recorder in first.items():
                before = _rng_snapshot()
                evaluate_recorded_arm(
                    _utility(),
                    _pset(),
                    recorder.snapshots["final"],
                    recorder.snapshots["rounds"],
                )
                self.assertTrue(_rng_equal(before, _rng_snapshot()))
            second = {
                "AA": self._run("AA", highRL.highRL, "probe-aa-2"),
                "EA": self._run("EA", lowRL.lowRL, "probe-ea-2"),
            }
            for algorithm in ("AA", "EA"):
                self.assertEqual(_fingerprint(first[algorithm]), _fingerprint(second[algorithm]))
                self.assertIsNotNone(_fingerprint(first[algorithm])["result_id"])
                self.assertTrue(_fingerprint(first[algorithm])["questions"])
            self._assert_aa_preview_is_schematic(first["AA"])
            human = {
                "AA": self._run("AA", highRL.highRL, "probe-aa-human", human=True),
                "EA": self._run("EA", lowRL.lowRL, "probe-ea-human", human=True),
            }
            for algorithm in ("AA", "EA"):
                auto_trace = _trajectory(first[algorithm])
                human_trace = _trajectory(human[algorithm])
                self.assertEqual(len(auto_trace["rounds"]), len(human_trace["rounds"]))
                for auto_round, human_round in zip(auto_trace["rounds"], human_trace["rounds"]):
                    self.assertEqual(auto_round["candidate_pair_ids"], human_round["candidate_pair_ids"])
                    self.assertEqual(auto_round["choice"], human_round["choice"])
                    self.assertTrue(_same_numbers(auto_round["hyperplanes"], human_round["hyperplanes"]))
                    self.assertTrue(_same_numbers(auto_round["vertices"], human_round["vertices"]))
                self.assertEqual(auto_trace["result_id"], human_trace["result_id"])
                self.assertEqual(auto_trace["stop_reason_code"], human_trace["stop_reason_code"])
        finally:
            torch.load = real_load
            highRL._resolve_high_mdl_path = real_high
            lowRL._resolve_low_mdl_path = real_low
            os.chdir(previous)
            INPUT_PATH.unlink(missing_ok=True)
            for name in (
                "probe-aa-1.txt", "probe-aa-2.txt", "probe-ea-1.txt", "probe-ea-2.txt",
                "probe-aa-human.txt", "probe-ea-human.txt",
            ):
                (result_dir / name).unlink(missing_ok=True)

    def _assert_aa_preview_is_schematic(self, recorder):
        tree = recorder.snapshots.get("initial_tree")
        self.assertIsNotNone(tree)
        differed = False
        compared = 0
        question_mismatches = 0
        bound_mismatches = 0
        for frame in recorder.snapshots["rounds"]:
            if frame.get("phase") != "before_answer":
                continue
            node = tree
            for step in frame.get("path") or []:
                node = node.get(step) if isinstance(node, dict) else None
            self.assertIsNotNone(node)
            compared += 1
            live_vertices = np.asarray(frame["vertices"], dtype=float)
            preview_upper = np.asarray(node["upper_point"], dtype=float)
            preview_lower = np.asarray(node["lower_point"], dtype=float)
            bounds_match = (
                np.allclose(live_vertices.max(axis=0), preview_upper)
                and np.allclose(live_vertices.min(axis=0), preview_lower)
            )
            asked = np.asarray([frame.get("data_group_1"), frame.get("data_group_2")], dtype=float)
            preview = np.asarray([node.get("p1"), node.get("p2")], dtype=float)
            question_match = asked.shape == preview.shape and np.allclose(asked, preview)
            if not bounds_match:
                bound_mismatches += 1
                differed = True
            if not question_match:
                question_mismatches += 1
                differed = True
        final = recorder.snapshots["final"]
        node = tree
        for step in final.get("path") or []:
            node = node.get(step) if isinstance(node, dict) else None
        leaf_matches_result = False
        if isinstance(node, dict) and node.get("p1") is not None and final.get("data_group_1") is not None:
            leaf_matches_result = np.allclose(node["p1"], final["data_group_1"])
        print(
            "AA preview check:",
            f"rounds={compared}",
            f"question_mismatches={question_mismatches}",
            f"bound_mismatches={bound_mismatches}",
            f"leaf_matches_result={leaf_matches_result}",
        )
        self.assertGreater(compared, 0)
        self.assertTrue(
            differed or not leaf_matches_result,
            "AA preview tree matched the live questions, bounds, and final car on this probe "
            f"(rounds={compared}, question_mismatches={question_mismatches}, "
            f"bound_mismatches={bound_mismatches}, leaf_matches_result={leaf_matches_result})",
        )

    def _run(self, algorithm, fn, session_id, human=False):
        import highRL
        import lowRL
        from structure.comparison_experiment import ArmRecorder
        import structure.point_set as point_set

        random.seed(0)
        recorder = ArmRecorder()
        pset = _pset()
        socket = _HumanSocket(_utility(), pset) if human else None
        provider = None if human else make_choice_provider(_utility())
        patches = []
        if human:
            async def silent_response(messages):
                yield ""

            for module in (highRL, lowRL, point_set):
                patches.append((module, module.get_response))
                module.get_response = silent_response
        try:
            asyncio.run(
                fn(
                    pset, _utility(), 0.2, "probe", False, 1, 2,
                    socket, session_id, provider, recorder,
                )
            )
        finally:
            for module, original in patches:
                module.get_response = original
        return recorder


if __name__ == "__main__":
    unittest.main()
