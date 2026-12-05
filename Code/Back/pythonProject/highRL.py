import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as f
import torch.multiprocessing as mp
import torch.optim as optim
from torch.autograd import Variable
from collections import deque
import hashlib
import json
import copy
import random
from random import randint
import math
import argparse
import pickle
from collections import namedtuple
from itertools import count
import os
import time
import asyncio
from datetime import datetime
import numpy as np
from structure.agent import get_response

from structure.point import Point
from structure.point_set import PointSet
from structure.constant import EQN2
from structure import constant
from structure.hyperplane import Hyperplane
from structure.hyperplane_set import HyperplaneSet
from structure import others
import time
import random

from ea_shared import model_basename_high


# one_layer_nn and Agent are for insertion
class one_layer_nn(nn.Module):

    def __init__(self, ALPHA, input_size, hidden_size1, output_size, is_gpu=True):
        super(one_layer_nn, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size1, bias=False)
        self.layer2 = nn.Linear(hidden_size1, output_size, bias=False)

        self.optimizer = optim.RMSprop(self.parameters(), lr=ALPHA) # learning rate
        self.loss = nn.MSELoss()
        if is_gpu:
            self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        else:
            self.device = torch.device('cpu')
        # self.device = torch.device('mps' if torch.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        # sm = nn.Softmax(dim=0)
        sm = nn.SELU() # SELU activation function

        # Variable is used for older torch
        x = Variable(state, requires_grad=False)
        y = self.layer1(x)
        y_hat = sm(y)
        z = self.layer2(y_hat)
        scores = z
        return scores


class Agent():
    def __init__(self, gamma, epsilon, alpha, maxMemorySize, batch_size, action_space_size, dim, is_gpu, epsEnd=0.1, replace=20):
        # epsEnd was set to be 0.05 initially
        self.GAMMA = gamma  # discount factor
        self.EPSILON = epsilon  # epsilon greedy to choose action
        self.EPS_END = epsEnd  # minimum epsilon
        self.memSize = maxMemorySize  # memory size
        self.batch_size = batch_size
        self.steps = 0
        self.learn_step_counter = 0
        self.memory = []
        self.memCntr = 0
        self.replace_target_cnt = replace
        self.action_space_size = action_space_size
        self.Q_eval = one_layer_nn(alpha, (action_space_size + 3) * dim + 1, 64, action_space_size, is_gpu)
        self.Q_target = one_layer_nn(alpha, (action_space_size + 3) * dim + 1, 64, action_space_size, is_gpu)
        self.state_action_pairs = []

    def storeTransition(self, state, action, reward, state_):
        if self.memCntr < self.memSize:
            self.memory.append([state, action, reward, state_])
        else:
            self.memory[self.memCntr % self.memSize] = [state, action, reward, state_]
        self.memCntr = self.memCntr + 1

    def sample(self):
        if len(self.memory) < self.batch_size:
            return self.memory
        else:
            return random.sample(self.memory, self.batch_size)

    def chooseAction(self, observation):
        observation = torch.FloatTensor(observation).to(self.Q_eval.device)
        rand = np.random.random()
        actions = self.Q_eval.forward(observation)
        if rand < 1 - self.EPSILON:
            # action = torch.argmax(actions).item()
            useless_value, action = torch.max(actions[:self.action_space_size], 0)
        else:
            # action = np.random.choice(self.actionSpace)
            action = randint(0, self.action_space_size - 1)
        self.steps = self.steps + 1
        return int(action)

    def learn(self):
        if len(self.memory) <= 0:
            return

        self.Q_eval.optimizer.zero_grad()
        if self.replace_target_cnt is not None and self.learn_step_counter % self.replace_target_cnt == 0:
            self.Q_target.load_state_dict(self.Q_eval.state_dict())

        state = []
        action = []
        reward = []
        next_state = []
        for transition in self.sample():
            state.append(list(transition[0]))
            action.append(transition[1])
            reward.append(transition[2])
            next_state.append(list(transition[3]))
        state_action_values = self.Q_eval.forward(torch.FloatTensor(state).to(self.Q_eval.device))
        next_state_action_values = self.Q_target.forward(torch.FloatTensor(next_state).to(self.Q_eval.device))

        # maxA = torch.argmax(Qnext, dim=0)
        max_value, maxA = torch.max(next_state_action_values, 1)  # 1 represents max based on each column
        actions = torch.tensor(action, dtype=torch.int64)
        actions = Variable(actions, requires_grad=False)
        rewards = torch.FloatTensor(reward)
        rewards = Variable(rewards, requires_grad=False)
        state_action_values_target = state_action_values.clone()

        for i in range(len(maxA)):
            temp = rewards[i] + self.GAMMA * (max_value[i])
            state_action_values_target[i, actions[i]] = temp

        if self.steps > 400000:
            if self.EPSILON > self.EPS_END:
                self.EPSILON = self.EPSILON * 0.99
            else:
                self.EPSILON = self.EPS_END

        loss = self.Q_eval.loss(state_action_values, state_action_values_target.detach()).to(self.Q_eval.device)
        loss.backward()
        self.Q_eval.optimizer.step()
        self.learn_step_counter = self.learn_step_counter + 1

        # be careful of the input format
        # loss = self.Q_eval.loss(Qpred, Qtarget.detach()).to(self.Q_eval.device)


Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state'))


def _resolve_high_mdl_path(dataset_name, epsilon, trainning_epoch, action_space_size):
    name = model_basename_high(dataset_name, epsilon, trainning_epoch, action_space_size)
    for p in (name, os.path.join("models", "high_model", name)):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"AA model not found. Train AA first or place weights at ./{name} or ./models/high_model/{os.path.basename(name)}"
    )


class TreeNode:
    def __init__(self, utility_range):
        self.utilityR = copy.deepcopy(utility_range)
        self.left = None
        self.right = None
        self.p1 = None
        self.p2 = None

    def _mark_leaf(self, pset, dim, pset_org):
        cor_center = Point(dim)
        cor_center.coord = (self.utilityR.upper_point.coord + self.utilityR.lower_point.coord) / 2
        self.p1 = pset_org.points[pset.find_top_k(cor_center, 1)[0].id]
        self.p2 = None

    # p1, p2 are the results in the last node presented to the user
    def generate_tree(self, p1, p2, pivot_pt, pset, brain, action_space_size, epsilon, depth=0, max_depth=8, pset_org=None):
        # Full precompute (not lazy). max_depth caps exponential blow-up when bbox
        # stays just above the ε stop (house Core often sits at dist≈1.03 vs 1.0).
        if pset_org is None:
            pset_org = PointSet(getattr(pset, "org_filename", "carOrg.txt"))
        dim = pivot_pt.dim
        if p1 is not None and p2 is not None:
            h = Hyperplane(p1=p1, p2=p2)
            self.utilityR.hyperplanes.append(h)
        state = self.utilityR.get_state_high()  # part of state
        dist = np.linalg.norm(self.utilityR.upper_point.coord - self.utilityR.lower_point.coord)
        if depth == 0:
            print("dist: ", dist)
        if dist < epsilon * np.sqrt(dim) * 2 or depth >= max_depth:
            self._mark_leaf(pset, dim, pset_org)
            return
        h_cand = self.utilityR.find_candidate_hyperplanes(pset, action_space_size, pivot_pt, epsilon)
        if len(h_cand) <= 0:
            self._mark_leaf(pset, dim, pset_org)
            return
        while len(h_cand) < action_space_size:
            h_cand.append(h_cand[0])
        for i in range(action_space_size):
            state = np.concatenate((state, h_cand[i].norm))
        action = brain.chooseAction(state)
        self.p1 = pset_org.points[h_cand[action].p1.id]
        self.p2 = pset_org.points[h_cand[action].p2.id]

        self.left = TreeNode(self.utilityR)
        self.right = TreeNode(self.utilityR)
        self.left.generate_tree(
            h_cand[action].p2, h_cand[action].p1, h_cand[action].p1,
            pset, brain, action_space_size, epsilon, depth + 1, max_depth, pset_org,
        )
        self.right.generate_tree(
            h_cand[action].p1, h_cand[action].p2, h_cand[action].p2,
            pset, brain, action_space_size, epsilon, depth + 1, max_depth, pset_org,
        )

def _aa_make_leaf_dict(utility_range, p_org):
    """Mark a precomputed AA I-Tree node as the final recommendation leaf (UI only)."""
    return {
        "inner_center": utility_range.in_center.coord.tolist()
        if utility_range.in_center is not None
        else None,
        "inner_radius": utility_range.in_radius,
        "upper_point": utility_range.upper_point.coord.tolist()
        if utility_range.upper_point is not None
        else None,
        "lower_point": utility_range.lower_point.coord.tolist()
        if utility_range.lower_point is not None
        else None,
        "p1": p_org.coord.tolist() if p_org is not None else None,
        "p2": None,
        "left": None,
        "right": None,
    }


def _aa_overwrite_as_leaf(tree, path, leaf_node):
    if tree is None:
        return leaf_node
    node = tree
    for step in path:
        node = node[step]
    for key in ("inner_center", "inner_radius", "upper_point", "lower_point", "p1", "p2"):
        node[key] = leaf_node[key]
    node["left"] = None
    node["right"] = None
    return tree


# 将二叉树转为字典，便于序列化
def tree_to_dict(node):
    # Check if the node is actually an instance of the expected class
    if node is None:
        return None
    if not isinstance(node, TreeNode):
        return node  # This will avoid the recursive call on a dictionary

    util = node.utilityR
    return {
        'inner_center': util.in_center.coord.tolist() if util.in_center is not None else None,
        'inner_radius': util.in_radius,
        'upper_point': util.upper_point.coord.tolist() if util.upper_point is not None else None,
        'lower_point': util.lower_point.coord.tolist() if util.lower_point is not None else None,
        'p1': node.p1.coord.tolist() if node.p1 else None,
        'p2': node.p2.coord.tolist() if node.p2 else None,
        'left': tree_to_dict(node.left) if node.left else None,
        'right': tree_to_dict(node.right) if node.right else None
    }

# 存储二叉树
def store_tree(tree, filename='binary_tree.json'):
    open(filename, 'w', encoding='utf-8').close()

    with open(filename, 'w', encoding='utf-8') as file:
        json.dump(tree_to_dict(tree), file)

# 读取二叉树
def load_tree(filename='binary_tree.json'):
    with open(filename, 'r', encoding='utf-8') as file:
        return json.load(file)




single_round = (
            "We want to learn the user's weight vector u on attributes. Now we show two points p1 and p2 to the user, "
            "and ask him which one he prefers. Based on the user's choice, we can learn that u.dot_prod(p1) > u.dot_prod(p2) "
            "or u.dot_prod(p1) < u.dot_prod(p2). In this way, we can narrow the domain of the user's weight vector u. Now "
            "the two points are p1 = {p1_coord} and p2 = {p2_coord}. Please analyze what information "
            "of the user's weight vector u we may have a chance to learn.")

async def _ws(websocket, payload):
    if websocket is None:
        return
    if not isinstance(payload, str):
        payload = json.dumps(payload)
    await websocket.send(payload)


async def highRL(pset: PointSet, u: Point, epsilon, dataset_name, train=False, trainning_epoch=10000, action_space_size=5, websocket=None, session_id=None, choice_provider=None, recorder=None):
    start_time = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    dim = pset.points[0].dim
    # action_space_size = 5

    # use the trained model to interact
    brain = Agent(gamma=0.80, epsilon=0.0, alpha=0.003, maxMemorySize=5000, batch_size=64, action_space_size=action_space_size, dim=dim, is_gpu=False)
    mdl_path = _resolve_high_mdl_path(dataset_name, epsilon, trainning_epoch, action_space_size)
    brain.Q_eval.load_state_dict(torch.load(mdl_path, map_location=brain.Q_eval.device))
    pset_org = PointSet(getattr(pset, "org_filename", "carOrg.txt"))
    pset_org.attributes = getattr(pset, "attributes", None)
    for i in range(len(pset_org.points)):
        pset_org.points[i].id = i
    utility_range = HyperplaneSet(dim)
    state = utility_range.get_state_high()  # part of state
    dist = np.linalg.norm(utility_range.upper_point.coord - utility_range.lower_point.coord)
    print("dist: ", dist)
    pivot_pt = pset.find_top_k(utility_range.in_center, 1)[0]

    await _ws(websocket, json.dumps({
        "algorithm": "AA",
        "attributes": list(getattr(pset, "attributes", None) or []),
    }))
    if recorder is not None:
        recorder.note("building_tree")
    root = TreeNode(utility_range)
    # CPU-bound full precompute; run off the event loop so WS pings / EA sessions are not blocked.
    await asyncio.get_running_loop().run_in_executor(
        None,
        lambda: root.generate_tree(
            None, None, pivot_pt, pset, brain, action_space_size, epsilon, pset_org=pset_org
        ),
    )
    tree_dict = tree_to_dict(root)
    print("[AA] I-Tree precompute finished")
    if recorder is None:
        store_tree(root)
        tree = load_tree()
    else:
        tree = tree_dict
        recorder.set_initial_tree(tree, list(getattr(pset, "attributes", None) or []))
        recorder.note("interacting")
    await _ws(websocket, json.dumps({"tree": tree, "algorithm": "AA", "attributes": list(getattr(pset, "attributes", None) or [])}))

    ########################################Interaction############################################
    num_question = 0
    current_path = []
    dist_history = []
    message = json.dumps({"path": current_path})
    await _ws(websocket, message)
    utility_range = HyperplaneSet(dim)
    state = utility_range.get_state_high()  # part of state
    dist = np.linalg.norm(utility_range.upper_point.coord - utility_range.lower_point.coord)
    dist_history.append(dist)
    vertices = []
    for e in utility_range.ext_pts:
        vertices.append(e.coord.tolist())
    hyperplanes = []
    for hyp in utility_range.hyperplanes:
        hyperplanes.append(hyp.norm.tolist())
    message = {"dist_history": dist_history,
               "vertices": vertices,
               "hyperplanes": hyperplanes}
    await _ws(websocket, json.dumps(message))
    pivot_pt = pset.find_top_k(utility_range.sample_vector(), 1)[0]
    asked_pairs = set()
    MAX_QUESTIONS_INFER = 30
    stop_reason_code = "epsilon_met"
    while dist > epsilon * np.sqrt(dim) * 2:  # stopping condition
        if num_question >= MAX_QUESTIONS_INFER:
            print(f"[AA][infer] max_questions={MAX_QUESTIONS_INFER} reached; stop")
            stop_reason_code = "max_questions"
            break
        print(epsilon * np.sqrt(dim) * 2)
        h_cand = utility_range.find_candidate_hyperplanes(pset, action_space_size, pivot_pt, epsilon)
        if len(h_cand) <= 0:
            stop_reason_code = "no_candidates"
            break
        # Prefer unasked pairs this session
        fresh = [h for h in h_cand if frozenset((h.p1.id, h.p2.id)) not in asked_pairs]
        if not fresh and asked_pairs:
            print("[AA][infer] all candidate pairs already asked; stop")
            stop_reason_code = "all_pairs_asked"
            break
        use_cand = fresh if fresh else h_cand
        while len(use_cand) < action_space_size:
            use_cand.append(use_cand[0])
        h_cand = use_cand[:action_space_size]
        state = utility_range.get_state_high()
        for i in range(action_space_size):
            state = np.concatenate((state, h_cand[i].norm))
        action = brain.chooseAction(state)
        if frozenset((h_cand[action].p1.id, h_cand[action].p2.id)) in asked_pairs:
            for i, h in enumerate(h_cand):
                if frozenset((h.p1.id, h.p2.id)) not in asked_pairs:
                    action = i
                    break

        from structure.explainability import (
            build_candidate_questions,
            build_preference_portrait,
            portrait_analysis_prompt,
            q_values_from_brain,
        )
        from ea_shared import attr_prompt_phrase, format_attr_labels, u_index_phrase
        attr_names = list(getattr(pset, "attributes", None) or [])
        attr_labels = format_attr_labels(attr_names)
        pset_org_q = PointSet(getattr(pset, "org_filename", "carOrg.txt"))
        q_vals = q_values_from_brain(brain, state)
        cand_q = build_candidate_questions(
            h_cand, q_vals, action, attr_names, attr_labels, pset_org=pset_org_q, top_k=3
        )

        # interaction
        round_t0 = time.perf_counter()
        num_question += 1
        asked_pairs.add(frozenset((h_cand[action].p1.id, h_cand[action].p2.id)))
        value1 = u.dot_prod(h_cand[action].p1)
        value2 = u.dot_prod(h_cand[action].p2)
        auto_choice = None
        choice_meta = None
        if choice_provider is not None:
            auto_choice, choice_meta = choice_provider(h_cand[action].p1, h_cand[action].p2)
        dist_before = float(dist)
        path_before = list(current_path)

        choice = await pset.question_for_interaction(
            websocket, h_cand[action].p1, h_cand[action].p2, num_question,
            candidate_questions=cand_q,
            auto_choice=auto_choice,
        )
        if recorder is not None:
            view = getattr(pset, "last_interaction_view", {}) or {}
            recorder.before_answer({
                "round": num_question,
                "algorithm": "AA",
                "use_initial_tree": True,
                "path": path_before,
                "dist_history": list(dist_history),
                "vertices": [e.coord.tolist() for e in utility_range.ext_pts],
                "hyperplanes": [hyp.norm.tolist() for hyp in utility_range.hyperplanes],
                "data_group_1": view.get("data_group_1"),
                "data_group_2": view.get("data_group_2"),
                "pair_explanation": view.get("pair_explanation"),
                "candidate_questions": cand_q,
                "attributes": attr_names,
                "attribute_labels": attr_labels,
                "integer_value": num_question,
            })
        if choice == 1:
            h = Hyperplane(p1=h_cand[action].p2, p2=h_cand[action].p1)
            utility_range.hyperplanes.append(h)
            pivot_pt = h_cand[action].p1
            pset.printMiddleSelection(num_question, "AA", h_cand[action].p1, h_cand[action].p2, 1, session_id)
            current_path.append("left")
        else:
            h = Hyperplane(p1=h_cand[action].p1, p2=h_cand[action].p2)
            utility_range.hyperplanes.append(h)
            pivot_pt = h_cand[action].p2
            pset.printMiddleSelection(num_question, "AA", h_cand[action].p1, h_cand[action].p2, 2, session_id)
            current_path.append("right")

        utility_range.set_ext_pts()
        state = utility_range.get_state_high()  # part of state
        dist = np.linalg.norm(utility_range.upper_point.coord - utility_range.lower_point.coord)
        dist_history.append(dist)
        vertices = []
        for e in utility_range.ext_pts:
            vertices.append(e.coord.tolist())
        hyperplanes = []
        for hyp in utility_range.hyperplanes:
            hyperplanes.append(hyp.norm.tolist())

        portrait = build_preference_portrait(
            utility_range.upper_point.coord,
            utility_range.lower_point.coord,
            attr_names,
            attr_labels,
        )
        portrait["num_rounds_hint"] = num_question
        if recorder is not None:
            recorder.after_update({
                "round": num_question,
                "algorithm": "AA",
                "use_initial_tree": False,
                "tree": tree,
                "path": list(current_path),
                "dist_history": list(dist_history),
                "vertices": vertices,
                "hyperplanes": hyperplanes,
                "preference_portrait": portrait,
                "data_group_1": (getattr(pset, "last_interaction_view", {}) or {}).get("data_group_1"),
                "data_group_2": (getattr(pset, "last_interaction_view", {}) or {}).get("data_group_2"),
                "pair_explanation": (getattr(pset, "last_interaction_view", {}) or {}).get("pair_explanation"),
                "candidate_questions": cand_q,
                "attributes": attr_names,
                "attribute_labels": attr_labels,
                "integer_value": num_question,
                "automated_choice": int(choice) if choice in (1, 2) else choice,
                "decision": {
                    "round": num_question,
                    "action_index": int(action),
                    "candidate_pair_ids": [[int(h.p1.id), int(h.p2.id)] for h in h_cand],
                    "distance_before": dist_before,
                    "distance_after": float(dist),
                    "elapsed_sec": time.perf_counter() - round_t0,
                    **(choice_meta or {}),
                },
            })
        message = {
            "dist_history": dist_history,
            "vertices": vertices,
            "hyperplanes": hyperplanes,
            "preference_portrait": portrait,
            "tree": tree,
            "algorithm": "AA",
            "attributes": attr_names,
        }
        await _ws(websocket, json.dumps(message))

        if choice_provider is not None:
            continue

        ####################### Analysis ############################
        attr_phrase = attr_prompt_phrase(attr_names)
        vertices_str = "; ".join(
            [f"Vertex {i + 1}: {vertex.coord}" for i, vertex in enumerate(utility_range.ext_pts)])
        multi_round = portrait_analysis_prompt(
            portrait, attr_phrase, u_index_phrase(dim), vertices_str
        )

        message = {"analysis_clear": "Clear"}
        await _ws(websocket, json.dumps(message))
        messages = [
            {
                "role": "user",
                "content": multi_round
            }
        ]
        async for description_partial in get_response(messages):
            try:
                print(description_partial)
            except UnicodeEncodeError:
                print(description_partial.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))
            await _ws(websocket, json.dumps({"analysis_update": description_partial}))
        message = {"analysis_finish": "Finish"}
        await _ws(websocket, json.dumps(message))
        message = json.dumps({"path": current_path})
        await _ws(websocket, message)

    if stop_reason_code == "epsilon_met" and dist <= epsilon * np.sqrt(dim) * 2:
        stop_reason_code = "epsilon_met"

    # print results
    from structure.explainability import build_final_credibility, format_entity_llm_prompt
    from ea_shared import format_attr_labels
    cor_center = Point(dim)
    cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2
    top3 = pset.find_top_k(cor_center, min(3, len(pset.points)))
    result = top3[0]
    if tree is not None:
        tree = _aa_overwrite_as_leaf(
            tree,
            current_path,
            _aa_make_leaf_dict(utility_range, pset_org.points[result.id]),
        )
        await _ws(websocket, json.dumps({"tree": tree, "algorithm": "AA", "path": current_path}))
    attr_names = list(getattr(pset, "attributes", None) or [])
    attr_labels = format_attr_labels(attr_names)
    final_cred = build_final_credibility(
        result_point=result,
        competitors=top3,
        attr_names=attr_names,
        attr_labels=attr_labels,
        epsilon=float(epsilon),
        num_questions=num_question,
        candidate_pool_n=len(pset.points),
        stop_reason_code=stop_reason_code,
        upper_coord=utility_range.upper_point.coord,
        lower_coord=utility_range.lower_point.coord,
        pset_org=pset_org,
        higher_better=getattr(pset, "higher_better", None),
    )
    message = {
        "message": "final result",
        "data_group_1": pset_org.points[result.id].coord.tolist(),
        "attributes": attr_names,
        "attribute_labels": attr_labels,
        "final_credibility": final_cred,
    }
    if recorder is not None:
        recorder.set_final({
            "algorithm": "AA",
            "use_initial_tree": False,
            "message": "final result",
            "data_group_1": message["data_group_1"],
            "data_group_2": [],
            "attributes": attr_names,
            "attribute_labels": attr_labels,
            "final_credibility": final_cred,
            "stop_reason_code": stop_reason_code,
            "result_id": int(result.id),
            "distance_history": list(dist_history),
            # Same series under dist_history for dual-replay Middle Results.
            "dist_history": list(dist_history),
            "path": list(current_path),
            "vertices": [e.coord.tolist() for e in utility_range.ext_pts],
            "hyperplanes": [hyp.norm.tolist() for hyp in utility_range.hyperplanes],
            "interaction_rounds": num_question,
        })
    await _ws(websocket, json.dumps(message))
    if choice_provider is not None:
        return
    ####################### Description ############################
    messages = [
        {
            "role": "user",
            "content": format_entity_llm_prompt(
                pset_org.points[result.id].coord,
                attr_names,
                attr_labels,
                stop_reason=final_cred.get("stop_reason"),
                win_reason=final_cred.get("win_reason"),
            ),
        }
    ]

    async for assistant_output in get_response(messages):
        try:
            print(assistant_output)
        except UnicodeEncodeError:
            print(assistant_output.encode("utf-8", errors="replace").decode("utf-8", errors="replace"))
        await _ws(websocket, json.dumps({"description_update": assistant_output}))
    # result.printAlgResult("AA", num_question, start_time, 0)


