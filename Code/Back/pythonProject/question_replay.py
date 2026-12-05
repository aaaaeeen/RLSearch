"""Re-evaluate saved policies with the training evaluator, without training or writing models."""
import contextlib
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import highRL_Train as aa
import lowRL_Train as ea
from structure.point import Point
from structure.point_set import PointSet

ROOT = Path(__file__).resolve().parent
RUNS = (30, 31, 32, 33, 34, 35, 36, 37, 63, 64)
SEED = 42


class DecisionTrace:
    """Identical greedy decisions visit identical states when both RNGs are reset."""
    def __init__(self, agent, cache):
        self.agent = agent
        self.cache = cache
        self.path = ()

    def chooseAction(self, state):
        saved = self.cache.setdefault(self.path, state.copy())
        if saved is None or not np.array_equal(saved, state):
            raise RuntimeError("Seeded evaluation diverged on a previously visited path")
        choice = self.agent.chooseAction(state)
        self.path += (choice,)
        return choice


def evaluate(number):
    run_id = f"train_r{number:03}"
    data = Path("input/newInput")
    meta = json.loads((data / "training_runs" / run_id / "meta.json").read_text(encoding="utf8"))
    attrs = meta["attributes"]
    dim = len(attrs)
    k = meta["action_space"]
    relative = Path("newInput") / meta["algorithm_input_path"]
    points = PointSet(str(relative / "norm.txt"), org_filename=str(relative / "org.txt"))
    points.attributes = attrs
    u = Point(dim)
    u.coord = [1 / dim] * dim
    is_ea = meta["algorithm"] == "EA"
    common = dict(gamma=.8, epsilon=0, alpha=.003, maxMemorySize=5000, batch_size=64, action_space_size=k, is_gpu=False)
    agent = ea.AgentLow(input_size=dim*(dim+1+dim*dim)+k*dim, **common) if is_ea else aa.Agent(dim=dim, **common)
    final = Path(meta["checkpoint_path"])
    prefix, suffix = final.name.rsplit(f'_{meta["epochs"]}_', 1)
    created = datetime.fromisoformat(meta["created_at"]).timestamp()
    finished = datetime.fromisoformat(meta["completed_at"]).timestamp()
    cache = {}
    results = []
    for epoch in range(10, meta["epochs"]+1, 10):
        file = final.with_name(f"{prefix}_{epoch}_{suffix}")
        if not created-2 <= file.stat().st_mtime <= finished+2:
            raise RuntimeError(f"Checkpoint outside run time interval: {file}")
        agent.Q_eval.load_state_dict(torch.load(file, map_location="cpu"))
        path = ()
        while path in cache and cache[path] is not None:
            path += (agent.chooseAction(cache[path]),)
        if path not in cache:
            random.seed(SEED)
            np.random.seed(SEED)
            trace = DecisionTrace(agent, cache)
            args = trace, points, u, meta["epsilon"], k, epoch
            count = ea.evaluate_question_count(*args) if is_ea else sum(1 for _ in aa.checkpoint_question_steps(*args))
            if count != len(trace.path):
                raise RuntimeError("Question count and decision trace disagree")
            cache[trace.path] = None
            path = trace.path
        results.append(len(path))
    return dict(run=run_id, algorithm=meta["algorithm"], config=meta["config_id"], attributes=attrs, questions=results)


def main():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    runs = []
    for number in RUNS:
        print(f"Evaluating train_r{number:03}", flush=True)
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), torch.no_grad():
            runs.append(evaluate(number))
        print("Last point:", runs[-1]["questions"][-1], flush=True)
    destination = ROOT.parents[2] / "output/question-replay/data.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(seed=SEED, epochs=list(range(10,1001,10)), runs=runs)), encoding="utf8")


if __name__ == "__main__":
    main()
