import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable

from structure.agent import get_response
from structure.hyperplane import Hyperplane
from structure.hyperplane_set import HyperplaneSet
from structure.point import Point
from structure.point_set import PointSet
from ea_shared import (
    build_pairwise_candidates,
    model_basename_low,
    pair_key,
    select_action_avoiding_asked,
)
# from ea_shared import utility_range_bbox_stopped  # AA-only stop; EA uses Lemma 6 (Technical Report Alg. 2)


class one_layer_nn(nn.Module):

    def __init__(self, ALPHA, input_size, hidden_size1, output_size, is_gpu=True):
        super(one_layer_nn, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size1, bias=False)
        self.layer2 = nn.Linear(hidden_size1, output_size, bias=False)

        self.optimizer = optim.RMSprop(self.parameters(), lr=ALPHA)
        self.loss = nn.MSELoss()
        if is_gpu:
            self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        else:
            self.device = torch.device('cpu')
        self.to(self.device)

    def forward(self, state):
        sm = nn.SELU()
        x = Variable(state, requires_grad=False)
        y = self.layer1(x)
        y_hat = sm(y)
        z = self.layer2(y_hat)
        return z


class AgentLow:
    def __init__(self, gamma, epsilon, alpha, maxMemorySize, batch_size, action_space_size, input_size, is_gpu, epsEnd=0.1, replace=20):
        self.GAMMA = gamma
        self.EPSILON = epsilon
        self.EPS_END = epsEnd
        self.memSize = maxMemorySize
        self.batch_size = batch_size
        self.steps = 0
        self.learn_step_counter = 0
        self.memory = []
        self.memCntr = 0
        self.replace_target_cnt = replace
        self.action_space_size = action_space_size
        self.Q_eval = one_layer_nn(alpha, input_size, 64, action_space_size, is_gpu)
        self.Q_target = one_layer_nn(alpha, input_size, 64, action_space_size, is_gpu)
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
        return random.sample(self.memory, self.batch_size)

    def chooseAction(self, observation):
        observation = torch.FloatTensor(observation).to(self.Q_eval.device)
        rand = np.random.random()
        actions = self.Q_eval.forward(observation)
        if rand < 1 - self.EPSILON:
            useless_value, action = torch.max(actions[:self.action_space_size], 0)
        else:
            from random import randint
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

        max_value, maxA = torch.max(next_state_action_values, 1)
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


class EATreeNode:
    """Policy rollout tree for EA (same JSON shape as AA I-tree for the React viewer)."""

    def __init__(self, utility_range):
        self.utilityR = copy.deepcopy(utility_range)
        self.left = None
        self.right = None
        self.p1 = None
        self.p2 = None

    def generate_tree_ea(self, pset, dim, epsilon, me, mp, brain, action_space_size, pset_org):
        # 与 AA 的 generate_tree 一致：先填充 bounding box，否则 upper_point/lower_point 为 None，
        # ea_tree_to_dict 与空候选分支里用中心点会访问 .coord 报错。
        _ = self.utilityR.get_state_high()
        # dist = np.linalg.norm(self.utilityR.upper_point.coord - self.utilityR.lower_point.coord)
        # # Legacy (AA-style bbox stop — not used for EA per Technical Report):
        # if utility_range_bbox_stopped(dist, dim, epsilon):
        #     cor_center = Point(dim)
        #     cor_center.coord = (self.utilityR.upper_point.coord + self.utilityR.lower_point.coord) / 2.0
        #     self.p1 = pset_org.points[pset.find_top_k(cor_center, 1)[0].id]
        #     return
        # p_candidate, state_base = self.utilityR.get_state_low(pset, dim, epsilon, me, mp)
        # if len(p_candidate) <= 1:
        #     if len(p_candidate) == 1:
        #         pt = p_candidate[0]
        #         self.p1 = pset_org.points[pt.id]
        #     else:
        #         cor_center = Point(dim)
        #         cor_center.coord = (self.utilityR.upper_point.coord + self.utilityR.lower_point.coord) / 2.0
        #         self.p1 = pset_org.points[pset.find_top_k(cor_center, 1)[0].id]
        #     return

        is_terminal, p_return = self.utilityR.is_terminal_by_lemma6(pset, dim, epsilon)
        if is_terminal:
            self.p1 = pset_org.points[p_return.id]
            return

        all_p, state_base = self.utilityR.get_pr_and_state(pset, dim, epsilon, me, mp)
        h_cand = build_pairwise_candidates(all_p, action_space_size)
        state = state_base
        for h in h_cand:
            state = np.concatenate((state, h.norm))
        action = brain.chooseAction(state)
        self.p1 = pset_org.points[h_cand[action].p1.id]
        self.p2 = pset_org.points[h_cand[action].p2.id]

        self.left = EATreeNode(self.utilityR)
        self.left.utilityR.hyperplanes.append(Hyperplane(p1=h_cand[action].p2, p2=h_cand[action].p1))
        self.left.utilityR.set_ext_pts()
        self.left.generate_tree_ea(pset, dim, epsilon, me, mp, brain, action_space_size, pset_org)

        self.right = EATreeNode(self.utilityR)
        self.right.utilityR.hyperplanes.append(Hyperplane(p1=h_cand[action].p1, p2=h_cand[action].p2))
        self.right.utilityR.set_ext_pts()
        self.right.generate_tree_ea(pset, dim, epsilon, me, mp, brain, action_space_size, pset_org)


def ea_tree_to_dict(node):
    if node is None:
        return None
    util = node.utilityR
    return {
        "inner_center": util.in_center.coord.tolist() if util.in_center is not None else None,
        "inner_radius": util.in_radius,
        "upper_point": util.upper_point.coord.tolist() if util.upper_point is not None else None,
        "lower_point": util.lower_point.coord.tolist() if util.lower_point is not None else None,
        "p1": node.p1.coord.tolist() if node.p1 else None,
        "p2": node.p2.coord.tolist() if node.p2 else None,
        "left": ea_tree_to_dict(node.left) if node.left else None,
        "right": ea_tree_to_dict(node.right) if node.right else None,
    }


def _ea_util_meta(utility_range):
    util = utility_range
    return {
        "inner_center": util.in_center.coord.tolist() if util.in_center is not None else None,
        "inner_radius": util.in_radius,
        "upper_point": util.upper_point.coord.tolist() if util.upper_point is not None else None,
        "lower_point": util.lower_point.coord.tolist() if util.lower_point is not None else None,
    }


def ea_make_leaf_dict(utility_range, p_org):
    node = _ea_util_meta(utility_range)
    node.update({"p1": p_org.coord.tolist(), "p2": None, "left": None, "right": None})
    return node


def ea_make_question_dict(utility_range, p1_org, p2_org):
    node = _ea_util_meta(utility_range)
    node.update({
        "p1": p1_org.coord.tolist(),
        "p2": p2_org.coord.tolist(),
        "left": None,
        "right": None,
    })
    return node


def ea_preview_node_dict(utility_range, pset, dim, epsilon, me, mp, brain, action_space_size, pset_org):
    """
    One I-Tree node for a utility range: terminal leaf, or next policy question (no children).
    Used when expanding left/right after a user answer (lazy tree, same shape as AA viewer).
    """
    _ = utility_range.get_state_high()
    is_terminal, p_return = utility_range.is_terminal_by_lemma6(pset, dim, epsilon)
    if is_terminal:
        return ea_make_leaf_dict(utility_range, pset_org.points[p_return.id])

    all_p, state_base = utility_range.get_pr_and_state(
        pset, dim, epsilon, me, mp, sample_multipliers=(10,)
    )
    h_cand = build_pairwise_candidates(all_p, action_space_size)
    state = state_base
    for h in h_cand:
        state = np.concatenate((state, h.norm))
    action = brain.chooseAction(state)
    return ea_make_question_dict(
        utility_range,
        pset_org.points[h_cand[action].p1.id],
        pset_org.points[h_cand[action].p2.id],
    )


def tree_get_node(tree, path):
    node = tree
    for step in path:
        node = node[step]
    return node


def tree_set_children(tree, path, left, right):
    node = tree_get_node(tree, path)
    node["left"] = left
    node["right"] = right


def tree_overwrite_as_question(tree, path, question_node):
    """Sync the node at path to the live question; keep existing children if already expanded."""
    if tree is None:
        return question_node
    node = tree_get_node(tree, path)
    for key in ("inner_center", "inner_radius", "upper_point", "lower_point", "p1", "p2"):
        node[key] = question_node[key]
    return tree


def tree_overwrite_as_leaf(tree, path, leaf_node):
    if tree is None:
        return leaf_node
    node = tree_get_node(tree, path)
    for key in ("inner_center", "inner_radius", "upper_point", "lower_point", "p1", "p2"):
        node[key] = leaf_node[key]
    node["left"] = None
    node["right"] = None
    return tree


# Legacy single-root stub (kept for reference; lazy expand replaces it in lowRL).
# def build_ea_stub_tree_dict(...): ...


def _resolve_low_mdl_path(dataset_name, epsilon, trainning_epoch, action_space_size):
    name = model_basename_low(dataset_name, epsilon, trainning_epoch, action_space_size)
    for p in (name, os.path.join("models", "low_model", name)):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"EA model not found. Train EA first (Training page, algorithm EA) or place weights at ./{name}"
    )


async def _ws(websocket, payload):
    if websocket is None:
        return
    if not isinstance(payload, str):
        payload = json.dumps(payload)
    await websocket.send(payload)


async def lowRL(
    pset: PointSet, u: Point, epsilon, dataset_name, train=False, trainning_epoch=10000, action_space_size=5,
    websocket=None, session_id=None, choice_provider=None, recorder=None,
):
    torch.manual_seed(0)
    np.random.seed(0)
    dim = pset.points[0].dim
    mp = dim
    me = dim
    input_size = mp * (dim + 1 + dim * me) + action_space_size * dim

    mdl_path = _resolve_low_mdl_path(dataset_name, epsilon, trainning_epoch, action_space_size)
    brain = AgentLow(
        gamma=0.80, epsilon=0.0, alpha=0.003, maxMemorySize=5000, batch_size=64,
        action_space_size=action_space_size, input_size=input_size, is_gpu=False
    )
    brain.Q_eval.load_state_dict(torch.load(mdl_path, map_location=brain.Q_eval.device))

    pset_org = PointSet(getattr(pset, "org_filename", "carOrg.txt"))
    pset_org.attributes = getattr(pset, "attributes", None)
    for i in range(len(pset_org.points)):
        pset_org.points[i].id = i

    # Full policy-tree pre-generation disabled (hangs under Lemma 6). Lazy expand below.
    # root = EATreeNode(HyperplaneSet(dim))
    # root.generate_tree_ea(pset, dim, epsilon, me, mp, brain, action_space_size, pset_org)
    # tree = ea_tree_to_dict(root)
    # await _ws(websocket, json.dumps({"algorithm": "EA", "tree": tree}))

    if recorder is not None:
        recorder.note("interacting")
    utility_range = HyperplaneSet(dim)
    num_question = 0
    current_path = []
    dist_history = []
    tree = None
    asked_pairs = set()
    MAX_QUESTIONS_INFER = 30
    await _ws(websocket, json.dumps({
        "algorithm": "EA",
        "path": current_path,
        "attributes": list(getattr(pset, "attributes", None) or []),
    }))

    result = None
    stop_reason_code = "lemma6_terminal"
    while True:
        _ = utility_range.get_state_high()
        dist = np.linalg.norm(utility_range.upper_point.coord - utility_range.lower_point.coord)
        dist_history.append(dist)
        vertices = [e.coord.tolist() for e in utility_range.ext_pts]
        hyperplanes = [hyp.norm.tolist() for hyp in utility_range.hyperplanes]
        await _ws(websocket, json.dumps({
            "dist_history": dist_history,
            "vertices": vertices,
            "hyperplanes": hyperplanes,
        }))

        # Legacy EA stops (commented — AA bbox + len(p_candidate)<=1 caused 0-round interaction):
        # if utility_range_bbox_stopped(dist, dim, epsilon):
        #     ...
        # p_candidate, state_base = utility_range.get_state_low(...)
        # if len(p_candidate) <= 1:
        #     ...

        is_terminal, p_return = utility_range.is_terminal_by_lemma6(pset, dim, epsilon)
        if is_terminal:
            result = p_return
            stop_reason_code = "lemma6_terminal"
            leaf = ea_make_leaf_dict(utility_range, pset_org.points[result.id])
            tree = tree_overwrite_as_leaf(tree, current_path, leaf)
            await _ws(websocket, json.dumps({"tree": tree, "algorithm": "EA"}))
            await _ws(websocket, json.dumps({"path": current_path}))
            break

        if num_question >= MAX_QUESTIONS_INFER:
            print(f"[EA][infer] max_questions={MAX_QUESTIONS_INFER} reached; force return")
            stop_reason_code = "max_questions"
            _ = utility_range.get_state_high()
            cor_center = Point(dim)
            cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2.0
            result = pset.find_top_k(cor_center, 1)[0]
            leaf = ea_make_leaf_dict(utility_range, pset_org.points[result.id])
            tree = tree_overwrite_as_leaf(tree, current_path, leaf)
            await _ws(websocket, json.dumps({"tree": tree, "algorithm": "EA"}))
            await _ws(websocket, json.dumps({"path": current_path}))
            break

        all_p, state_base = utility_range.get_pr_and_state(pset, dim, epsilon, me, mp)
        h_cand = build_pairwise_candidates(all_p, action_space_size)
        fresh = [h for h in h_cand if pair_key(h.p1, h.p2) not in asked_pairs]
        if not fresh and asked_pairs:
            print("[EA][infer] all PR pairs already asked; force return")
            stop_reason_code = "all_pairs_asked"
            _ = utility_range.get_state_high()
            cor_center = Point(dim)
            cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2.0
            result = pset.find_top_k(cor_center, 1)[0]
            leaf = ea_make_leaf_dict(utility_range, pset_org.points[result.id])
            tree = tree_overwrite_as_leaf(tree, current_path, leaf)
            await _ws(websocket, json.dumps({"tree": tree, "algorithm": "EA"}))
            await _ws(websocket, json.dumps({"path": current_path}))
            break

        action, h_cand = select_action_avoiding_asked(
            brain, state_base, h_cand, asked_pairs, action_space_size
        )

        from structure.explainability import (
            build_candidate_questions,
            build_preference_portrait,
            portrait_analysis_prompt,
            q_values_from_brain,
        )
        from ea_shared import attr_prompt_phrase, format_attr_labels, u_index_phrase
        attr_names = list(getattr(pset, "attributes", None) or [])
        attr_labels = format_attr_labels(attr_names)
        state_q = state_base
        for h in h_cand:
            state_q = np.concatenate((state_q, h.norm))
        q_vals = q_values_from_brain(brain, state_q)
        cand_q = build_candidate_questions(
            h_cand, q_vals, action, attr_names, attr_labels, pset_org=pset_org, top_k=3
        )

        # Sync / create current I-Tree node to the live question before asking.
        q_node = ea_make_question_dict(
            utility_range,
            pset_org.points[h_cand[action].p1.id],
            pset_org.points[h_cand[action].p2.id],
        )
        tree = tree_overwrite_as_question(tree, current_path, q_node)
        await _ws(websocket, json.dumps({"tree": tree, "algorithm": "EA"}))

        round_t0 = time.perf_counter()
        num_question += 1
        asked_pairs.add(pair_key(h_cand[action].p1, h_cand[action].p2))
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
                "algorithm": "EA",
                "use_initial_tree": False,
                "tree": tree,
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

        # Expand both children from the state BEFORE the choice (policy preview on the other branch).
        left_ur = HyperplaneSet(pr=utility_range)
        left_ur.hyperplanes.append(Hyperplane(p1=h_cand[action].p2, p2=h_cand[action].p1))
        left_ok = left_ur.set_ext_pts()
        right_ur = HyperplaneSet(pr=utility_range)
        right_ur.hyperplanes.append(Hyperplane(p1=h_cand[action].p1, p2=h_cand[action].p2))
        right_ok = right_ur.set_ext_pts()

        if left_ok is False:
            cor_center = Point(dim)
            _ = utility_range.get_state_high()
            cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2.0
            left_child = ea_make_leaf_dict(utility_range, pset_org.points[pset.find_top_k(cor_center, 1)[0].id])
        else:
            left_child = ea_preview_node_dict(
                left_ur, pset, dim, epsilon, me, mp, brain, action_space_size, pset_org
            )
        if right_ok is False:
            cor_center = Point(dim)
            _ = utility_range.get_state_high()
            cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2.0
            right_child = ea_make_leaf_dict(utility_range, pset_org.points[pset.find_top_k(cor_center, 1)[0].id])
        else:
            right_child = ea_preview_node_dict(
                right_ur, pset, dim, epsilon, me, mp, brain, action_space_size, pset_org
            )

        tree_set_children(tree, current_path, left_child, right_child)

        if choice == 1:
            if left_ok is False:
                utility_range.hyperplanes.append(Hyperplane(p1=h_cand[action].p2, p2=h_cand[action].p1))
                utility_range.set_ext_pts()
            else:
                utility_range = left_ur
            pset.printMiddleSelection(num_question, "EA", h_cand[action].p1, h_cand[action].p2, 1, session_id)
            current_path.append("left")
        else:
            if right_ok is False:
                utility_range.hyperplanes.append(Hyperplane(p1=h_cand[action].p1, p2=h_cand[action].p2))
                utility_range.set_ext_pts()
            else:
                utility_range = right_ur
            pset.printMiddleSelection(num_question, "EA", h_cand[action].p1, h_cand[action].p2, 2, session_id)
            current_path.append("right")

        await _ws(websocket, json.dumps({
            "tree": tree,
            "algorithm": "EA",
            "attributes": list(getattr(pset, "attributes", None) or []),
        }))
        await _ws(websocket, json.dumps({"path": current_path}))

        portrait = build_preference_portrait(
            utility_range.upper_point.coord,
            utility_range.lower_point.coord,
            attr_names,
            attr_labels,
        )
        portrait["num_rounds_hint"] = num_question
        post_dist = float(np.linalg.norm(
            utility_range.upper_point.coord - utility_range.lower_point.coord
        ))
        if recorder is not None:
            view = getattr(pset, "last_interaction_view", {}) or {}
            # Include post_dist now; the next loop iteration also appends it to dist_history.
            recorder.after_update({
                "round": num_question,
                "algorithm": "EA",
                "use_initial_tree": False,
                "tree": tree,
                "path": list(current_path),
                "dist_history": list(dist_history) + [post_dist],
                "vertices": [e.coord.tolist() for e in utility_range.ext_pts],
                "hyperplanes": [hyp.norm.tolist() for hyp in utility_range.hyperplanes],
                "preference_portrait": portrait,
                "data_group_1": view.get("data_group_1"),
                "data_group_2": view.get("data_group_2"),
                "pair_explanation": view.get("pair_explanation"),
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
                    "distance_after": post_dist,
                    "elapsed_sec": time.perf_counter() - round_t0,
                    **(choice_meta or {}),
                },
            })
        await _ws(websocket, json.dumps({"preference_portrait": portrait}))

        if choice_provider is not None:
            continue

        vertices_str = "; ".join(
            [f"Vertex {i + 1}: {vertex.coord}" for i, vertex in enumerate(utility_range.ext_pts)])
        multi_round = portrait_analysis_prompt(
            portrait, attr_prompt_phrase(attr_names), u_index_phrase(dim), vertices_str
        )

        await _ws(websocket, json.dumps({"analysis_clear": "Clear"}))
        messages = [{"role": "user", "content": multi_round}]
        async for description_partial in get_response(messages):
            await _ws(websocket, json.dumps({"analysis_update": description_partial}))
        await _ws(websocket, json.dumps({"analysis_finish": "Finish"}))

    from ea_shared import format_attr_labels
    from structure.explainability import build_final_credibility, format_entity_llm_prompt
    attr_names = list(getattr(pset, "attributes", None) or [])
    attr_labels = format_attr_labels(attr_names)
    _ = utility_range.get_state_high()
    cor_center = Point(dim)
    cor_center.coord = (utility_range.upper_point.coord + utility_range.lower_point.coord) / 2.0
    top3 = pset.find_top_k(cor_center, min(3, len(pset.points)))
    if result is None:
        result = top3[0]
    # Ensure competitors include top3 even if result from lemma6
    if int(result.id) != int(top3[0].id):
        competitors = [result] + [c for c in top3 if int(c.id) != int(result.id)]
    else:
        competitors = top3
    final_cred = build_final_credibility(
        result_point=result,
        competitors=competitors,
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
            "algorithm": "EA",
            "use_initial_tree": False,
            "tree": tree,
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
        await _ws(websocket, json.dumps({"description_update": assistant_output}))
