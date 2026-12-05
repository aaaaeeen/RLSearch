import json
import os
from structure.checkpoint_mirror import mirror_checkpoint, save_checkpoint

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RESULT_MODELS_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "result", "models"))
import random
import time
from random import randint

import asyncio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable

from ea_shared import build_pairwise_candidates
# from ea_shared import utility_range_bbox_stopped  # AA-only; EA uses Lemma 6
from structure.hyperplane import Hyperplane
from structure.hyperplane_set import HyperplaneSet
from structure.point import Point
from structure.point_set import PointSet

# Soft cap so a single epoch cannot hang forever under Lemma 6 (truncated=True).
MAX_QUESTIONS_PER_EPOCH = 100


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
    def __init__(self, gamma, epsilon, alpha, maxMemorySize, batch_size, action_space_size, input_size, is_gpu, epsEnd=0.0, replace=5):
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
        self.loss_history = []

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

        if self.EPSILON > self.EPS_END:
            self.EPSILON *= 0.99

        loss = self.Q_eval.loss(state_action_values, state_action_values_target.detach()).to(self.Q_eval.device)
        loss.backward()
        self.Q_eval.optimizer.step()
        self.learn_step_counter = self.learn_step_counter + 1

        self.loss_history.append(loss.item())
        if self.learn_step_counter % 100 == 0:
            print(f"[EA Train] Step: {self.learn_step_counter}, Loss: {loss.item()}, Replay Memory Size: {len(self.memory)}")


def evaluate_question_count(brain_test, pset, u, epsilon, action_space_size, epoch_id):
    dim = pset.points[0].dim
    me = mp = dim
    num_question_test = 0
    utility_range_test = HyperplaneSet(dim)

    while True:
        _ = utility_range_test.get_state_high()
        # dist_t = np.linalg.norm(
        #     utility_range_test.upper_point.coord - utility_range_test.lower_point.coord
        # )
        # if utility_range_bbox_stopped(dist_t, dim, epsilon):
        #     break
        # p_candidate, state_base = utility_range_test.get_state_low(pset, dim, epsilon, me, mp)
        # if len(p_candidate) <= 1:
        #     break

        is_terminal, _p_return = utility_range_test.is_terminal_by_lemma6(pset, dim, epsilon)
        if is_terminal:
            break
        if num_question_test >= MAX_QUESTIONS_PER_EPOCH:
            print(
                "[EA][eval]", epoch_id,
                "truncated at max_questions=", MAX_QUESTIONS_PER_EPOCH
            )
            break

        all_p, state_base = utility_range_test.get_pr_and_state(
            pset, dim, epsilon, me, mp, allow_padding=False
        )
        if len(all_p) < 2:
            raise RuntimeError("EA evaluation reached a non-terminal region with fewer than two PR points")
        h_cand = build_pairwise_candidates(all_p, action_space_size)
        state = state_base
        for h in h_cand:
            state = np.concatenate((state, h.norm))
        action_test = brain_test.chooseAction(state)

        num_question_test += 1
        value1_test = u.dot_prod(h_cand[action_test].p1)
        value2_test = u.dot_prod(h_cand[action_test].p2)
        if value1_test > value2_test:
            h = Hyperplane(p1=h_cand[action_test].p2, p2=h_cand[action_test].p1)
            utility_range_test.hyperplanes.append(h)
        else:
            h = Hyperplane(p1=h_cand[action_test].p1, p2=h_cand[action_test].p2)
            utility_range_test.hyperplanes.append(h)

        utility_range_test.set_ext_pts()
    return num_question_test


async def lowRL_Train(
    pset: PointSet, u: Point, epsilon, dataset_name, train=True, trainning_epoch=1000, action_space_size=5,
    gamma=0.8, epsilonTrain=0.5, alpha=0.05, maxMemorySize=5000, batch_size=64, websocket=None, session_id=None
):
    start_time = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    dim = pset.points[0].dim
    mp = dim
    me = dim
    input_size = mp * (dim + 1 + dim * me) + action_space_size * dim

    brain = AgentLow(
        gamma=gamma, epsilon=epsilonTrain, alpha=alpha, maxMemorySize=maxMemorySize, batch_size=batch_size,
        action_space_size=action_space_size, input_size=input_size, is_gpu=True
    )
    # Same naming pattern as highRL_Train: cwd file uses full trainning_epoch; checkpoints use epo+1 every 10 epochs.
    _low_mdl = '_low_model_dim_' + dataset_name + '_' + str(epsilon) + '_' + str(trainning_epoch) + '_' + str(action_space_size) + '_' + '.mdl'
    save_checkpoint(brain.Q_eval.state_dict(), _low_mdl)
    brain.Q_eval.load_state_dict(torch.load(_low_mdl, map_location=brain.Q_eval.device))

    if train:
        num_question_history = []
        time_history = []
        checkpoint_epochs = []
        for epo in range(trainning_epoch):
            epoch_id = epo + 1
            epoch_start = time.time()
            print("[EA][epoch]", epoch_id)
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=0.01)
                data = json.loads(message)
                if data.get("type") == "stop_training":
                    print("Received stop signal, ending EA training.")
                    await websocket.send(json.dumps({"type": "training_stopped"}))
                    return "stopped"
            except asyncio.TimeoutError:
                pass

            try:
                await websocket.send(json.dumps({
                    "type": "training_progress",
                    "epoch": epoch_id,
                    "total": trainning_epoch,
                }))
            except Exception:
                pass

            trainning_question = 0
            utility_range = HyperplaneSet(dim)
            terminal_by_lemma6 = False
            truncated = False
            done_reason = "unknown"

            while True:
                _ = utility_range.get_state_high()
                # dist = np.linalg.norm(utility_range.upper_point.coord - utility_range.lower_point.coord)
                # if utility_range_bbox_stopped(dist, dim, epsilon):
                #     p_candidate, state_base = utility_range.get_state_low(pset, dim, epsilon, me, mp)
                #     state_terminal = np.concatenate((state_base, np.zeros(action_space_size * dim)))
                #     brain.state_action_pairs.append([state_terminal, -1])
                #     break
                # p_candidate, state_base = utility_range.get_state_low(pset, dim, epsilon, me, mp)
                # if len(p_candidate) <= 1:
                #     state_terminal = np.concatenate((state_base, np.zeros(action_space_size * dim)))
                #     brain.state_action_pairs.append([state_terminal, -1])
                #     break

                is_terminal, _p_return = utility_range.is_terminal_by_lemma6(pset, dim, epsilon)
                print("[EA][epoch]", epoch_id, "terminal", bool(is_terminal), "question", trainning_question)
                if is_terminal:
                    _, state_base = utility_range.get_pr_and_state(pset, dim, epsilon, me, mp)
                    state_terminal = np.concatenate((state_base, np.zeros(action_space_size * dim)))
                    brain.state_action_pairs.append([state_terminal, -1])
                    terminal_by_lemma6 = True
                    done_reason = "lemma6"
                    break

                if trainning_question >= MAX_QUESTIONS_PER_EPOCH:
                    _, state_base = utility_range.get_pr_and_state(pset, dim, epsilon, me, mp)
                    state_terminal = np.concatenate((state_base, np.zeros(action_space_size * dim)))
                    brain.state_action_pairs.append([state_terminal, -1])
                    truncated = True
                    done_reason = "truncated"
                    print(
                        "[EA][epoch]", epoch_id,
                        "truncated at max_questions=", MAX_QUESTIONS_PER_EPOCH
                    )
                    break

                all_p, state_base = utility_range.get_pr_and_state(
                    pset, dim, epsilon, me, mp, allow_padding=False
                )
                if len(all_p) < 2:
                    raise RuntimeError("EA reached a non-terminal region with fewer than two PR points")
                h_cand = build_pairwise_candidates(all_p, action_space_size)
                state = state_base
                for h in h_cand:
                    state = np.concatenate((state, h.norm))
                action = brain.chooseAction(state)
                brain.state_action_pairs.append([state, action])

                trainning_question += 1
                print("[EA][epoch]", epoch_id, "question", trainning_question)
                value1 = u.dot_prod(h_cand[action].p1)
                value2 = u.dot_prod(h_cand[action].p2)
                if value1 > value2:
                    h = Hyperplane(p1=h_cand[action].p2, p2=h_cand[action].p1)
                    utility_range.hyperplanes.append(h)
                else:
                    h = Hyperplane(p1=h_cand[action].p1, p2=h_cand[action].p2)
                    utility_range.hyperplanes.append(h)

                utility_range.set_ext_pts()
                # Yield so websocket keepalive / stop signals can be processed.
                if trainning_question % 5 == 0:
                    await asyncio.sleep(0)

            if len(brain.state_action_pairs) < 2:
                brain.state_action_pairs = []
            else:
                ind = 0
                while ind < len(brain.state_action_pairs) - 2:
                    brain.storeTransition(
                        brain.state_action_pairs[ind][0], brain.state_action_pairs[ind][1], 0,
                        brain.state_action_pairs[ind + 1][0]
                    )
                    ind = ind + 1
                brain.storeTransition(
                    brain.state_action_pairs[ind][0], brain.state_action_pairs[ind][1],
                    100 if terminal_by_lemma6 else 0,
                    brain.state_action_pairs[ind + 1][0]
                )
                brain.learn()
                brain.state_action_pairs = []

            save_time = 0.0
            eval_time = 0.0
            if (epo + 1) % 10 == 0 or (epo + 1) == trainning_epoch:
                t_save0 = time.time()
                print("Model saved")
                folder_path = "models/low_model"
                os.makedirs(folder_path, exist_ok=True)
                os.makedirs(_RESULT_MODELS_DIR, exist_ok=True)
                file_path = os.path.join(
                    folder_path,
                    '_low_model_dim_' + dataset_name + '_' + str(epsilon) + '_' + str(epo + 1) + '_' + str(action_space_size) + '_' + '.mdl'
                )
                save_checkpoint(brain.Q_eval.state_dict(), file_path)
                mirror_checkpoint(file_path, os.path.join(_RESULT_MODELS_DIR, os.path.basename(file_path)))
                save_time = time.time() - t_save0

                t_eval0 = time.time()
                brain_test = AgentLow(
                    gamma=0.80, epsilon=0.0, alpha=0.003, maxMemorySize=5000, batch_size=64,
                    action_space_size=action_space_size, input_size=input_size, is_gpu=False
                )
                brain_test.Q_eval.load_state_dict(torch.load(file_path, map_location=brain_test.Q_eval.device))
                num_question_test = evaluate_question_count(brain_test, pset, u, epsilon, action_space_size, epo + 1)
                eval_time = time.time() - t_eval0
                time2 = time.time() - start_time
                time_history.append(time2)
                num_question_history.append(num_question_test)
                checkpoint_epochs.append(epo + 1)
                memory_serializable = [
                    [transition[0].tolist(), transition[1], transition[2], transition[3].tolist()]
                    for transition in brain.memory
                ]
                data = {
                    "type": "training_data",
                    "time_history": time_history,
                    "num_question_history": num_question_history,
                    "checkpoint_epochs": checkpoint_epochs,
                    "memory": memory_serializable,
                    "algorithm": "EA",
                }
                await websocket.send(json.dumps(data))

            epoch_time = time.time() - epoch_start
            print("[EA][epoch]", epoch_id, "question", trainning_question)
            print("[EA][epoch]", epoch_id, "terminal", terminal_by_lemma6)
            print("[EA][epoch]", epoch_id, "time", epoch_time)
            print("[EA][epoch]", epoch_id, "done_reason", done_reason)
            print(
                "[EA][epoch_summary]",
                {
                    "epoch_id": epoch_id,
                    "question_count": trainning_question,
                    "epoch_time": round(epoch_time, 4),
                    "terminal_by_lemma6": terminal_by_lemma6,
                    "truncated": truncated,
                    "eval_time": round(eval_time, 4),
                    "save_time": round(save_time, 4),
                    "done_reason": done_reason,
                },
            )

        _final_mdl = '_low_model_dim_' + dataset_name + '_' + str(epsilon) + '_' + str(trainning_epoch) + '_' + str(action_space_size) + '_' + '.mdl'
        save_checkpoint(brain.Q_eval.state_dict(), _final_mdl)
        os.makedirs(_RESULT_MODELS_DIR, exist_ok=True)
        mirror_checkpoint(_final_mdl, os.path.join(_RESULT_MODELS_DIR, _final_mdl))
        folder_path = "models/low_model"
        os.makedirs(folder_path, exist_ok=True)
        save_checkpoint(brain.Q_eval.state_dict(), os.path.join(folder_path, _final_mdl))
        return "completed"
    return "skipped"
