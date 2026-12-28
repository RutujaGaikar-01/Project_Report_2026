"""
Chapter 7 — n-Step Control: n-Step Sarsa vs. Tree Backup vs. n-Step Q(sigma)
Sutton & Barto Sections 7.2, 7.5 & 7.6 on 10x7 Windy Gridworld
Outputs: assets/images/ch07_nstep_control.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

# 10x7 Windy Gridworld Environment
ROWS, COLS = 7, 10
N_STATES = ROWS * COLS
WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
START_S = 3 * COLS + 0
GOAL_S = 3 * COLS + 7
ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1)]  # Up, Down, Right, Left

GAMMA = 1.0
ALPHA = 0.3
EPSILON = 0.1
N_HORIZONS = [1, 2, 4, 8]
N_EPISODES = 120
N_RUNS = 20
MAX_STEPS = 400


def build_windy_transitions():
    """Precompute deterministic (next_state, done) table for Windy Gridworld."""
    next_s = np.zeros((N_STATES, 4), dtype=np.int32)
    done = np.zeros((N_STATES, 4), dtype=bool)
    for r in range(ROWS):
        for c in range(COLS):
            s = r * COLS + c
            for a, (dr, dc) in enumerate(ACTIONS):
                nr = max(0, min(ROWS - 1, r + dr - WIND[c]))
                nc = max(0, min(COLS - 1, c + dc))
                ns = nr * COLS + nc
                next_s[s, a] = ns
                done[s, a] = (ns == GOAL_S)
    return next_s, done


def eps_greedy_probs(q_row: np.ndarray, eps: float = EPSILON) -> np.ndarray:
    """Return epsilon-greedy action probability vector pi(. | s)."""
    max_q = float(np.max(q_row))
    best_mask = np.abs(q_row - max_q) < 1e-9
    n_best = int(np.sum(best_mask))
    probs = np.full(4, eps / 4.0, dtype=np.float64)
    probs[best_mask] += (1.0 - eps) / n_best
    return probs


def choose_action(q_row: np.ndarray, rng: random.Random, eps: float = EPSILON) -> int:
    if rng.random() < eps:
        return rng.randrange(4)
    max_q = float(np.max(q_row))
    best = [i for i in range(4) if abs(q_row[i] - max_q) < 1e-9]
    return best[rng.randrange(len(best))]


def run_nstep_q_sigma(
    next_s_tbl: np.ndarray,
    done_tbl: np.ndarray,
    n: int,
    sigma: float,
    n_episodes: int = N_EPISODES,
    alpha: float = ALPHA,
    seed: int = 0,
):
    """
    On-policy n-step Q(sigma) control (Sutton & Barto Sec. 7.6):
      - sigma = 1.0 -> n-step Sarsa
      - sigma = 0.0 -> n-step Tree Backup
      - sigma = 0.5 -> n-step Q(0.5)
    Returns episode_returns and cumulative_steps arrays of length n_episodes.
    """
    rng = random.Random(seed)
    Q = np.zeros((N_STATES, 4), dtype=np.float64)
    ep_returns = np.zeros(n_episodes, dtype=np.float64)
    cum_steps = np.zeros(n_episodes, dtype=np.float64)
    total_steps = 0

    for ep in range(n_episodes):
        s = START_S
        a = choose_action(Q[s], rng)

        states = [s]
        actions = [a]
        rewards = [0.0]  # R_{t+1} stored at index t+1

        T = float("inf")
        t = 0
        ep_ret = 0.0

        while True:
            if t < T:
                ns = int(next_s_tbl[s, a])
                is_done = bool(done_tbl[s, a])
                r = -1.0
                ep_ret += r
                total_steps += 1

                states.append(ns)
                rewards.append(r)

                if is_done or (t + 1) >= MAX_STEPS:
                    T = t + 1
                    actions.append(0)
                else:
                    na = choose_action(Q[ns], rng)
                    actions.append(na)
                    s, a = ns, na

            tau = t - n + 1
            if tau >= 0:
                h = int(min(tau + n, T))
                # Initialize G at horizon h
                G = 0.0 if h == T else float(Q[states[h], actions[h]])

                # Backward recursion from k = h down to tau + 1
                for k in range(h, tau, -1):
                    if k == T:
                        G = rewards[k]
                    else:
                        sk, ak = states[k], actions[k]
                        probs = eps_greedy_probs(Q[sk])
                        v_bar = float(np.dot(probs, Q[sk]))
                        tb_term = v_bar + probs[ak] * (G - Q[sk, ak])
                        G = rewards[k] + GAMMA * (sigma * G + (1.0 - sigma) * tb_term)

                s_tau, a_tau = states[tau], actions[tau]
                Q[s_tau, a_tau] += alpha * (G - Q[s_tau, a_tau])

            if tau == T - 1:
                break
            t += 1

        ep_returns[ep] = ep_ret
        cum_steps[ep] = total_steps

    return ep_returns, cum_steps


def main():
    next_s_tbl, done_tbl = build_windy_transitions()
    algos = [
        ("n-Step Sarsa (σ=1.0)", 1.0, "#2563eb"),
        ("n-Step Q(σ=0.5)",      0.5, "#16a34a"),
        ("n-Step Tree Backup (σ=0.0)", 0.0, "#dc2626"),
    ]

    mean_returns = {name: [] for name, _, _ in algos}
    curves_n4 = {}

    print(f"Running Windy Gridworld n-Step Control ({N_RUNS} runs x {N_EPISODES} episodes)...")
    for name, sigma, _ in algos:
        print(f"\n--- {name} ---")
        for n in N_HORIZONS:
            all_rets = np.zeros((N_RUNS, N_EPISODES), dtype=np.float64)
            all_steps = np.zeros((N_RUNS, N_EPISODES), dtype=np.float64)
            for run in range(N_RUNS):
                rets, steps = run_nstep_q_sigma(next_s_tbl, done_tbl, n=n, sigma=sigma, seed=100 * run + n)
                all_rets[run] = rets
                all_steps[run] = steps

            avg_ret_all = float(np.mean(all_rets))
            avg_ret_last20 = float(np.mean(all_rets[:, -20:]))
            mean_returns[name].append(avg_ret_all)
            print(f"  n = {n} -> Overall Avg Return = {avg_ret_all:6.2f} | Final 20 Eps Avg = {avg_ret_last20:6.2f}")

            if n == 4:
                curves_n4[name] = (np.mean(all_steps, axis=0), np.mean(all_rets, axis=0))

    # 2-Panel Comparison Plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    episodes_axis = np.arange(1, N_EPISODES + 1)

    # Left Panel: Episodes-to-Goal Learning Curve at n = 4
    for name, _, color in algos:
        avg_steps, _ = curves_n4[name]
        axes[0].plot(avg_steps, episodes_axis, label=name, color=color, linewidth=2.2)
    axes[0].set_title(f"Windy Gridworld: Episodes vs. Time Steps (n = 4, {N_RUNS}-Run Avg)")
    axes[0].set_xlabel("Cumulative Time Steps")
    axes[0].set_ylabel("Episodes Completed")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # Right Panel: Average Return across n = 1, 2, 4, 8
    x_pos = np.arange(len(N_HORIZONS))
    width = 0.25
    for idx, (name, _, color) in enumerate(algos):
        axes[1].bar(x_pos + (idx - 1) * width, mean_returns[name], width=width, label=name, color=color, alpha=0.9)
    axes[1].set_title(f"Average Return Across n-Step Horizons ({N_EPISODES} Episodes)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"n = {n}" for n in N_HORIZONS])
    axes[1].set_ylabel("Average Episode Return (Higher is Better)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="lower right")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch07_nstep_control.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
