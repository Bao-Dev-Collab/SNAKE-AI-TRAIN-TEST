"""
DQN Agent cho Snake — chuẩn Deep Q-Learning
- Epsilon decay mượt (exponential)
- Target network (ổn định training)
- Train mỗi 4 bước, replay mỗi game over
- Reward shaping hợp lý
- Auto save/load .pth và memory
- In thống kê rõ ràng
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from collections import deque
import json
import pickle

# ════════════════════════════════════════════
# HYPERPARAMETERS
# ════════════════════════════════════════════
MODEL_PATH      = "snake_dqn.pth"
MEMORY_PATH     = "snake_memory.pkl"
STATS_PATH      = "stats.json"
MEMORY_SIZE     = 200_000  # tăng lên để học tốt hơn
BATCH_SIZE      = 256
GAMMA           = 0.99     # tăng lên để focus long-term
LR              = 0.0005   # giảm để stable hơn
HIDDEN          = 512      # tăng neurons
INPUT_SIZE      = 11
OUTPUT_SIZE     = 3        # thẳng, phải, trái

EPS_START       = 1.0
EPS_END         = 0.01
EPS_DECAY       = 0.995    # nhân sau mỗi game over
TARGET_UPDATE   = 25       # cập nhật target net sớm hơn

TRAIN_EVERY     = 4        # bước
MAX_STEPS       = 300      # tăng max steps

# ════════════════════════════════════════════
# NEURAL NETWORK
# ════════════════════════════════════════════
class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN),
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, HIDDEN),
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, OUTPUT_SIZE),
        )

    def forward(self, x):
        return self.net(x)

    def save(self, path=MODEL_PATH):
        torch.save(self.state_dict(), path)

    def load(self, path=MODEL_PATH):
        if os.path.exists(path):
            try:
                self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                return True
            except Exception as e:
                print(f"[DQN] Failed to load model: {e}. Starting fresh.")
                return False
        return False

# ════════════════════════════════════════════
# DQN AGENT
# ════════════════════════════════════════════
class DQNPlaceholder:
    def __init__(self):
        # Networks
        self.policy_net = QNet()
        self.target_net = QNet()

        # Thử load model cũ
        loaded = self.policy_net.load(MODEL_PATH)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.memory    = deque(maxlen=MEMORY_SIZE)

        # Load memory nếu có
        if os.path.exists(MEMORY_PATH):
            try:
                with open(MEMORY_PATH, "rb") as f:
                    self.memory.extend(pickle.load(f))
                print(f"[DQN] Memory loaded: {len(self.memory)} experiences")
            except Exception as e:
                print(f"[DQN] Failed to load memory: {e}. Starting with empty memory.")

        # Epsilon và stats
        self.epsilon = EPS_START
        self.n_games = 0
        self.best_score = 0
        self.total_score = 0
        self.step_count = 0

        # Load stats
        if os.path.exists(STATS_PATH):
            with open(STATS_PATH, "r") as f:
                data = json.load(f)
                self.n_games = data.get("n_games", 0)
                self.best_score = data.get("best", 0)
                self.total_score = data.get("total_score", 0)
                self.step_count = data.get("step_count", 0)
                self.epsilon = data.get("epsilon", EPS_START)

        # Nếu đã load model, dùng epsilon thấp để exploit (chơi tốt)
        if loaded:
            self.epsilon = EPS_END  # 0.01, để dùng policy đã học

        # Nếu có file play_mode.txt, dùng pure greedy (không explore)
        if os.path.exists("play_mode.txt"):
            self.epsilon = 0.0
            print("[DQN] Play mode: pure greedy (no exploration)")

        # Training mode: mặc định disable nếu loaded, nhưng có thể force train
        self.training = not loaded
        if os.path.exists("train_mode.txt"):
            self.training = True
            if loaded:
                self.epsilon = data.get("epsilon", EPS_START)  # dùng epsilon cũ để tiếp tục train
            print("[DQN] Train mode: continuing training")

        if loaded:
            print(f"[DQN] Model loaded ← {MODEL_PATH}  (epsilon={self.epsilon:.3f}, games={self.n_games})")
        else:
            print(f"[DQN] Bắt đầu train từ đầu  (epsilon={self.epsilon:.3f})")

        # Trạng thái trong episode
        self._reset_episode()

        if loaded:
            print(f"[DQN] Model loaded ← {MODEL_PATH}  (epsilon={self.epsilon:.3f})")
        else:
            print(f"[DQN] Bắt đầu train từ đầu  (epsilon={self.epsilon:.3f})")

    def _reset_episode(self):
        self.last_state  = None
        self.last_action = None
        self.last_head   = None
        self.last_food   = None
        self.last_length = 0
        self.ep_steps    = 0     # bước trong episode này
        self.ep_score    = 0

    # ────────────────────────────────────────
    # STATE (11 features)
    # ────────────────────────────────────────
    def get_state(self, head, goal, body, grid_size):
        body_set = set(body[:-1])   # không tính đuôi (sẽ dịch chuyển)

        neck = body[1] if len(body) > 1 else (head[0]-1, head[1])

        dir_r = head[0] > neck[0]
        dir_l = head[0] < neck[0]
        dir_d = head[1] > neck[1]
        dir_u = head[1] < neck[1]

        def danger(pt):
            x, y = pt
            return x < 0 or y < 0 or x >= grid_size or y >= grid_size or pt in body_set

        pl = (head[0]-1, head[1])
        pr = (head[0]+1, head[1])
        pu = (head[0],   head[1]-1)
        pd = (head[0],   head[1]+1)

        d_straight = (dir_r and danger(pr)) or (dir_l and danger(pl)) or \
                     (dir_u and danger(pu)) or (dir_d and danger(pd))
        d_right    = (dir_u and danger(pr)) or (dir_d and danger(pl)) or \
                     (dir_l and danger(pu)) or (dir_r and danger(pd))
        d_left     = (dir_d and danger(pr)) or (dir_u and danger(pl)) or \
                     (dir_r and danger(pu)) or (dir_l and danger(pd))

        return np.array([
            d_straight, d_right, d_left,
            dir_l, dir_r, dir_u, dir_d,
            goal[0] < head[0],   # food trái
            goal[0] > head[0],   # food phải
            goal[1] < head[1],   # food trên
            goal[1] > head[1],   # food dưới
        ], dtype=np.float32)

    # ────────────────────────────────────────
    # CHỌN HÀNH ĐỘNG
    # ────────────────────────────────────────
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, OUTPUT_SIZE - 1)
        self.policy_net.eval()
        with torch.no_grad():
            q = self.policy_net(torch.tensor(state).unsqueeze(0))
        self.policy_net.train()
        return q.argmax().item()

    # ────────────────────────────────────────
    # TRAIN (mini-batch từ replay buffer)
    # ────────────────────────────────────────
    def _train_batch(self):
        if len(self.memory) < BATCH_SIZE:
            return

        batch = random.sample(self.memory, BATCH_SIZE)
        s, a, r, ns, d = zip(*batch)

        S  = torch.tensor(np.array(s),  dtype=torch.float32)
        NS = torch.tensor(np.array(ns), dtype=torch.float32)
        A  = torch.tensor(a, dtype=torch.long).unsqueeze(1)
        R  = torch.tensor(r, dtype=torch.float32)
        D  = torch.tensor(d, dtype=torch.float32)

        # Q(s,a) hiện tại
        Q_cur = self.policy_net(S).gather(1, A).squeeze(1)

        # Q target = r + γ * max Q_target(s')  (với s' không terminal)
        with torch.no_grad():
            Q_next = self.target_net(NS).max(1).values
        Q_target = R + GAMMA * Q_next * (1 - D)

        loss = F.mse_loss(Q_cur, Q_target)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — ổn định hơn
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

    # ────────────────────────────────────────
    # DIỄN GIẢI ACTION → BƯỚC ĐI
    # ────────────────────────────────────────
    def _action_to_move(self, action, head, body):
        neck = body[1] if len(body) > 1 else (head[0]-1, head[1])

        dir_r = head[0] > neck[0]; dir_d = head[1] > neck[1]
        dir_l = head[0] < neck[0]; dir_u = head[1] < neck[1]

        # UP RIGHT DOWN LEFT
        cw = [(0,-1),(1,0),(0,1),(-1,0)]
        idx = 1 if dir_r else (2 if dir_d else (3 if dir_l else 0))

        if action == 0:   new_dir = cw[idx]          # thẳng
        elif action == 1: new_dir = cw[(idx+1) % 4]  # phải
        else:             new_dir = cw[(idx-1) % 4]  # trái

        return (head[0]+new_dir[0], head[1]+new_dir[1])

    # ────────────────────────────────────────
    # INTERFACE VỚI GAME (gọi mỗi frame)
    # ────────────────────────────────────────
    def get_path(self, start, goal, obstacles, grid_size):
        head  = start
        body  = list(obstacles)
        state = self.get_state(head, goal, body, grid_size)

        # ── Tính reward từ bước trước ──
        if self.last_state is not None:
            grew   = len(body) > self.last_length
            shrunk = len(body) < self.last_length   # detect game over

            if shrunk:
                # GAME OVER
                reward = -10.0
                self.memory.append((self.last_state, self.last_action, reward, state, True))

                # Train ngay sau game over
                if self.training:
                    self._train_batch()

                # Epsilon decay
                if self.training:
                    self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

                # Stats
                self.n_games     += 1
                self.total_score += self.ep_score

                # Save nếu kỷ lục
                if self.ep_score > self.best_score:
                    self.best_score = self.ep_score
                    self.policy_net.save(MODEL_PATH)
                    print(f"[DQN] ★ NEW BEST {self.best_score}  → saved")

                # Save memory và stats mỗi 10 games
                if self.n_games % 10 == 0:
                    with open(MEMORY_PATH, "wb") as f:
                        pickle.dump(list(self.memory), f)
                    with open(STATS_PATH, "w") as f:
                        json.dump({
                            "n_games": self.n_games,
                            "best": self.best_score,
                            "total_score": self.total_score,
                            "step_count": self.step_count,
                            "epsilon": self.epsilon
                        }, f)
                    print(f"[DQN] Saved memory ({len(self.memory)}) and stats")

                # Cập nhật target network
                if self.n_games % TARGET_UPDATE == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())

                mean = self.total_score / self.n_games
                print(
                    f"[DQN] #{self.n_games:>5}  score={self.ep_score:>3}  "
                    f"best={self.best_score:>3}  mean={mean:>5.1f}  "
                    f"ε={self.epsilon:.3f}  mem={len(self.memory)}"
                )
                self._reset_episode()
                return [start], [start]   # dummy → game.py sẽ reset

            else:
                if grew:
                    reward = 20.0  # tăng thưởng ăn food
                    self.ep_score += 1
                else:
                    # Thưởng/phạt theo khoảng cách Manhattan
                    d_now = abs(head[0]-goal[0]) + abs(head[1]-goal[1])
                    d_old = abs(self.last_head[0]-self.last_food[0]) + abs(self.last_head[1]-self.last_food[1])
                    if d_now < d_old:
                        reward = 0.5  # thưởng nhẹ khi gần hơn
                    else:
                        reward = -0.5  # phạt nhẹ khi xa hơn
                    reward += 0.01  # thưởng nhỏ cho sống lâu

                self.memory.append((self.last_state, self.last_action, reward, state, False))

                # Train mỗi TRAIN_EVERY bước
                self.step_count += 1
                if self.step_count % TRAIN_EVERY == 0 and self.training:
                    self._train_batch()

        # ── Quá nhiều bước → force game over (tránh loop) ──
        self.ep_steps += 1
        if self.ep_steps > MAX_STEPS + len(body) * 10:
            # Coi như chết, không lưu vào memory (không phải lỗi AI)
            self._reset_episode()
            return [start], [start]

        # ── Chọn action & tạo bước đi ──
        action    = self.select_action(state)
        next_head = self._action_to_move(action, head, body)

        # Lưu lại
        self.last_state  = state
        self.last_action = action
        self.last_head   = head
        self.last_food   = goal
        self.last_length = len(body)

        return [next_head], [start]
