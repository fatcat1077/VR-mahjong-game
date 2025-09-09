# pip install gymnasium stable-baselines3 tensorboard matplotlib
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
from collections import deque
import os, time

from mahjong_env import MahjongEnv

# 1) 包上 Monitor（會自動在終局時把整局 reward/length 放到 info["episode"]）
env = Monitor(MahjongEnv(seed=0))

# 2) 自訂 Callback：每逢出現 episode 結束的 info 時，累積指標並寫到 TensorBoard
class TrainMetricsCallback(BaseCallback):
    def __init__(self, window=200, log_every=10_000, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.log_every = log_every
        self.win_buf   = deque(maxlen=window)
        self.lose_buf  = deque(maxlen=window)
        self.draw_buf  = deque(maxlen=window)
        self.trunc_buf = deque(maxlen=window)
        self.rew_buf   = deque(maxlen=window)
        self.ilgl_buf  = deque(maxlen=window)

    def _on_step(self) -> bool:
        # SB3 在 vectorized 環境下會有多個 infos/dones
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        if not isinstance(infos, (list, tuple)):
            infos = [infos]
            dones = [dones]

        for done, info in zip(dones, infos):
            if done:
                # Monitor 會把整局統計塞在 info["episode"]（若用 Monitor 包起來）
                ep = info.get("episode", {})
                ep_rew = ep.get("r", np.nan)
                self.rew_buf.append(ep_rew)

                res = info.get("result", None)
                if res == "win":   self.win_buf.append(1); self.lose_buf.append(0); self.draw_buf.append(0); self.trunc_buf.append(0)
                elif res == "lose":self.win_buf.append(0); self.lose_buf.append(1); self.draw_buf.append(0); self.trunc_buf.append(0)
                elif res == "draw":self.win_buf.append(0); self.lose_buf.append(0); self.draw_buf.append(1); self.trunc_buf.append(0)
                elif res == "truncated":
                    self.win_buf.append(0); self.lose_buf.append(0); self.draw_buf.append(0); self.trunc_buf.append(1)
                else:
                    # 未標記結果時，當作未知一局；這行可改成適合你的需求
                    pass

                self.ilgl_buf.append(info.get("illegal_count", 0))

        # 週期性記錄移動平均到 TensorBoard
        if self.n_calls % self.log_every == 0 and len(self.rew_buf) >= max(10, self.rew_buf.maxlen//4):
            def avg(x): return float(np.mean(x)) if len(x) > 0 else np.nan
            self.logger.record("custom/win_rate",   avg(self.win_buf))
            self.logger.record("custom/lose_rate",  avg(self.lose_buf))
            self.logger.record("custom/draw_rate",  avg(self.draw_buf))
            self.logger.record("custom/trunc_rate", avg(self.trunc_buf))
            self.logger.record("custom/avg_ep_reward", avg(self.rew_buf))
            self.logger.record("custom/avg_illegal_per_ep", avg(self.ilgl_buf))
        return True


log_dir = "./tb_logs/mahjong_ppo"
os.makedirs(log_dir, exist_ok=True)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=log_dir,         # ← 開啟 TensorBoard 紀錄
)

callback = TrainMetricsCallback(window=200, log_every=10_000)
model.learn(total_timesteps=5000, callback=callback)

# TensorBoard 檢視（在終端機執行）
# tensorboard --logdir ./tb_logs/mahjong_ppo
