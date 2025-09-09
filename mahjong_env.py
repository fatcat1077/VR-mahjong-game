# mahjong_env.py
from __future__ import annotations
import random
import math
from typing import Tuple, Dict, List, Optional
import numpy as np

import gymnasium as gym
from gymnasium import spaces
from functools import lru_cache

# --- 牌型定義：0-8 萬, 9-17 筒, 18-26 索, 27-33 字(東南西北白發中) ---
NUM_TYPES = 34
COPIES_PER_TILE = 4
WALL_SIZE = NUM_TYPES * COPIES_PER_TILE  # 136

# 快速工具
def tile_name(tid: int) -> str:
    suits = ["m", "p", "s"]
    if 0 <= tid <= 8:
        return f"{tid+1}m"
    if 9 <= tid <= 17:
        return f"{tid-8}p"
    if 18 <= tid <= 26:
        return f"{tid-17}s"
    winds = ["E", "S", "W", "N", "P", "F", "C"]  # 白P(白), 發F, 中C
    return winds[tid - 27]

#把int list的手牌轉成np array
def counts_from_ids(ids: List[int]) -> np.ndarray:
    c = np.zeros(NUM_TYPES, dtype=np.int8)
    for t in ids:
        c[t] += 1
    return c

# ---- 和了判定（14 張，4 面子 + 1 對子），無七對/國士，僅順刻 ----
# 使用張數向量 DP + 記憶化加速
@lru_cache(maxsize=200000)
def _can_form_sets(key: Tuple[int, ...]) -> bool:
    # 檢查能否整體被面子（順子或刻子）剝完
    c = list(key)
    # 找到第一個有牌的索引
    i = next((i for i, v in enumerate(c) if v > 0), -1)
    if i == -1:
        return True  # 全剝完
    # 試刻子
    if c[i] >= 3:
        c[i] -= 3
        if _can_form_sets(tuple(c)):
            return True
        c[i] += 3
    # 試順子（只能在數牌且 i,i+1,i+2 存在）
    # 數牌區：0~26，且同花色連續
    if i <= 26:
        # 判斷是否與同花色
        base = (i // 9) * 9
        pos = i - base
        if pos <= 6:  # 0..6 起點才有 i+1, i+2
            if c[i] > 0 and c[i+1] > 0 and c[i+2] > 0:
                c[i] -= 1; c[i+1] -= 1; c[i+2] -= 1
                if _can_form_sets(tuple(c)):
                    return True
                c[i] += 1; c[i+1] += 1; c[i+2] += 1
    return False

def is_standard_win(counts: np.ndarray, win_tile_count: int) -> bool:
    """
    標準和牌（僅順/刻；不含七對/國士）
    win_tile_count = 14 → 4 面子 + 對子（一般 13 張制摸牌）
    win_tile_count = 17 → 5 面子 + 對子（台灣 16 張制摸牌）
    """
    if counts.sum() != win_tile_count:
        return False
    # 移除一組對子，看剩下能不能完全被面子剝光
    idxs = np.where(counts >= 2)[0]
    for i in idxs:
        c = counts.copy()
        c[i] -= 2
        if _can_form_sets(tuple(c.astype(int))):  # 這個函式會一直剝到 0 才回 True
            return True
    return False

# ---- 對手策略（先用隨機）----
class RandomPolicy:
    def select_discard(self, hand_counts: np.ndarray, last_draw: int) -> int:
        # 從手牌中隨機挑一種有張數的牌丟
        poss = np.where(hand_counts > 0)[0]
        return int(np.random.choice(poss))

# ---- 簡化 4 人自摸制環境（無吃碰槓）----
class MahjongEnv(gym.Env):
    """
    簡化 4 人麻將環境：
    - 4 玩家，每人起手 13 張（當輪玩家摸成 14 張後必須打出 1 張）
    - 僅自摸，無他家副露/搶槓等
    - 行動：打出 0~33 的某一類牌（若手上沒該牌 => 非法）
    - 観測（對 RL agent）：
        obs = {
          hand_counts(34),
          current_draw_one_hot(34),
          remaining_tiles_norm(1),
          round_step_norm(1),
        } => 向量長度 34 + 34 + 1 + 1 = 70
      （可擴充加入對手打牌歷史/河、風圈等）
    - 獎勵：
        win: +1.0
        illegal: -0.05
        normal step: -0.001
        draw end (流局): 0.0
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, seed: Optional[int] = None, max_round_steps: int = 512):
        super().__init__()
        self.rng = np.random.RandomState(seed)
        self.max_round_steps = max_round_steps

        # 動作：選擇要丟的牌型 0..33
        self.action_space = spaces.Discrete(NUM_TYPES)

        # 觀測空間
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(70,), dtype=np.float32
        )

        # 對手策略
        self.opponents = [RandomPolicy(), RandomPolicy(), RandomPolicy()]

        # 狀態
        self.illegal_in_ep = 0   # 本局的非法動作次數
        self.wall: List[int] = [] #牌堆
        self.wall_pos = 0 #摸牌數
        self.hands: List[np.ndarray] = []  # 每位玩家的 34 維張數
        self.current_player = 0
        self.last_draw: int = -1
        self.round_steps = 0
        self.done = False

    # --- 牌牆 & 發牌 ---
    #就是創好牌堆
    def _make_wall(self) -> List[int]:
        wall = []
        for t in range(NUM_TYPES):
            wall += [t] * COPIES_PER_TILE
        self.rng.shuffle(wall)
        return wall

    def _draw(self) -> Optional[int]:
        if self.wall_pos >= len(self.wall):
            return None
        t = self.wall[self.wall_pos]
        self.wall_pos += 1
        return t

    #重設資料
    def _deal(self):
        self.wall = self._make_wall()
        self.wall_pos = 0
        self.hands = [np.zeros(NUM_TYPES, dtype=np.int8) for _ in range(4)]
        # 每人 16 張（台灣 16 張制）
        for _ in range(16):  # ← 這裡從 13 改成 16
            for p in range(4):
                t = self._draw()
                self.hands[p][t] += 1
        self.current_player = 0
        self.round_steps = 0
        self.done = False
        self.last_draw = -1


    # --- 觀測 ---
    def _make_obs(self) -> np.ndarray:
        me = self.hands[0].astype(np.float32) / 4.0  # 手機制約到 0..1
        draw_oh = np.zeros(NUM_TYPES, dtype=np.float32)
        if self.last_draw >= 0:
            draw_oh[self.last_draw] = 1.0
        rem = np.array([(len(self.wall) - self.wall_pos) / WALL_SIZE], dtype=np.float32)
        step_norm = np.array([min(1.0, self.round_steps / self.max_round_steps)], dtype=np.float32)
        return np.concatenate([me, draw_oh, rem, step_norm])

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        _can_form_sets.cache_clear()
        self._deal()

        # 讓 0 號先摸到 14 張以便決策
        self._ensure_player_drawn(self.current_player)

        obs = self._make_obs()
        info = {}
        self.illegal_in_ep = 0#重置計數
        return obs, info

    def _ensure_player_drawn(self, p: int) -> None:
        # 確保輪到玩家 p 時手牌為 14 張（摸一張）
        # （起手 13 張；摸到 14 後必須打出 1 張）
        draw = self._draw()
        if draw is not None:
            self.hands[p][draw] += 1
            if p == 0:
                self.last_draw = draw

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Episode already done. Call reset().")

        reward = 0.0
        terminated = False
        truncated = False
        info: Dict = {}

        # --- 只有在輪到 0 號玩家時才會用 action（AI 控制），其他玩家用隨機策略 ---
        # 確保已經摸到 14 張
        if self.hands[self.current_player].sum() % 3 != 2:
            # 若不是 14 張狀態，先摸牌
            self._ensure_player_drawn(self.current_player)

        if self.current_player == 0:
            # 檢查自摸（14 張）
            if is_standard_win(self.hands[0].astype(np.int16), 17):  # ← 台灣 16 張（摸後 17）
                reward = 1.0
                terminated = True
            else:
                # 執行丟牌（action: 0..33）
                if self.hands[0][action] <= 0:
                    # 非法動作：手上沒有該牌
                    reward -= 0.05
                    # 不改變手牌，讓他重新選（但仍推進環境一些以免卡死）
                    # 替代作法：強制替換為隨機可丟牌
                    self.illegal_in_ep += 1
                    info["illegal_flag"] = True    # 這一步發生了非法動作
                    legal = np.where(self.hands[0] > 0)[0]
                    a2 = int(np.random.choice(legal))
                    self.hands[0][a2] -= 1
                else:
                    self.hands[0][action] -= 1

                reward -= 0.001  # 每個正常步驟小懲罰，鼓勵更快和牌

                # 轉下家
                self.current_player = (self.current_player + 1) % 4
                self.last_draw = -1

        else:
            # 對手回合：先摸、判定自摸、再丟
            self._ensure_player_drawn(self.current_player)
            if is_standard_win(self.hands[self.current_player].astype(np.int16), 17):
                reward = -1.0
                terminated = True
            else:
                a = self.opponents[self.current_player - 1].select_discard(
                    self.hands[self.current_player], self.last_draw
                )
                self.hands[self.current_player][a] -= 1
                # 輪回下家
                self.current_player = (self.current_player + 1) % 4

        self.round_steps += 1

        # 流局或保護
        if self.wall_pos >= len(self.wall):
            terminated = True  # 流局
        if self.round_steps >= self.max_round_steps:
            truncated = True

        # 若下一位是 0 號，確保已摸 1 張
        if not (terminated or truncated):
            if self.current_player == 0:
                self._ensure_player_drawn(0)

        obs = self._make_obs()
        self.done = terminated or truncated

        if terminated:
            # 推斷結果
            # 這一步若是我方自摸，前面已設定 reward=+1；若對手自摸，reward=-1
            if reward > 0:
                info["result"] = "win"
            elif reward < 0:
                info["result"] = "lose"
            else:
                info["result"] = "draw"
            info["illegal_count"] = int(self.illegal_in_ep)
        elif truncated:
            info["result"] = "truncated"
            info["illegal_count"] = int(self.illegal_in_ep)
            
        return obs, reward, terminated, truncated, info

    # 簡易人類 render（印出我方手牌與最後摸到的牌）
    def render(self):
        me = []
        for i, cnt in enumerate(self.hands[0]):
            me += [tile_name(i)] * int(cnt)
        me_str = " ".join(sorted(me, key=lambda x: (x[-1], x[:-1])))
        ld = tile_name(self.last_draw) if self.last_draw >= 0 else "-"
        print(f"[Step {self.round_steps}] Remain={len(self.wall)-self.wall_pos} | Hand(0)={me_str} | Draw={ld}")

if __name__ == "__main__":
    env = MahjongEnv(seed=42)
    obs, info = env.reset()
    done = False
    total_r = 0.0
    while True:
        # 隨機丟（只為 smoke test）
        hand = obs[:34]
        legal = np.where(hand > 0)[0]
        a = int(np.random.choice(legal))
        obs, r, term, trunc, info = env.step(a)
        total_r += r
        if term or trunc:
            break
    print("Episode return:", total_r)
