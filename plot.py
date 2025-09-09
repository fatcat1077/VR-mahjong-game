import matplotlib.pyplot as plt

def evaluate(model, env, n_episodes=200, deterministic=True):
    """回傳整體指標與每局分數，用於離線評估。"""
    wins = losses = draws = truncs = 0
    ep_rewards = []
    ep_illegals = []

    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        total_r = 0.0
        illegal_in_ep = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(int(action))
            total_r += r
            if info.get("illegal_flag", False):
                illegal_in_ep += 1
            done = term or trunc

        # 結局結果
        res = info.get("result", None)
        if res == "win": wins += 1
        elif res == "lose": losses += 1
        elif res == "draw": draws += 1
        elif res == "truncated": truncs += 1

        ep_rewards.append(total_r)
        ep_illegals.append(illegal_in_ep)

    n = float(n_episodes)
    metrics = {
        "win_rate":   wins / n,
        "lose_rate":  losses / n,
        "draw_rate":  draws / n,
        "trunc_rate": truncs / n,
        "avg_ep_reward": float(np.mean(ep_rewards)),
        "avg_illegal_per_ep": float(np.mean(ep_illegals)),
    }
    return metrics, ep_rewards, ep_illegals


# 例：訓練完直接跑 200 局的離線評估
eval_env = MahjongEnv(seed=123)   # 不用 Monitor 也可以
metrics, ep_rewards, ep_illegals = evaluate(model, eval_env, n_episodes=200)
print("=== Evaluation (200 eps) ===")
for k, v in metrics.items():
    print(f"{k:20s}: {v:.4f}")

# 畫圖：每局回報與非法動作數
plt.figure()
plt.plot(ep_rewards)
plt.title("Episode Rewards (evaluation)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.show()

plt.figure()
plt.plot(ep_illegals)
plt.title("Illegal Actions per Episode (evaluation)")
plt.xlabel("Episode")
plt.ylabel("#Illegal")
plt.show()
