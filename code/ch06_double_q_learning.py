"""
Chapter 6 — Maximization Bias: Q-Learning vs. Double Q-Learning
Sutton & Barto Example 6.7 (Figure 6.5)
Outputs: assets/images/ch06_maximization_bias.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt

N_RUNS = 10_000
N_EPISODES = 300
N_B_ACTIONS = 10
ALPHA = 0.1
EPSILON = 0.1


def run_maximization_bias(n_runs: int = N_RUNS, n_episodes: int = N_EPISODES, seed: int = 42):
    """
    Vectorized simulation of Example 6.7 across n_runs simultaneously:
      - State A: action 0 = Right (terminal, R=0), action 1 = Left (to State B, R=0)
      - State B: 10 actions, each terminal with R ~ Normal(-0.1, 1.0)
    """
    rng = np.random.default_rng(seed)
    run_idx = np.arange(n_runs)

    # Standard Q-Learning tables
    q_a = np.zeros((n_runs, 2), dtype=np.float64)
    q_b = np.zeros((n_runs, N_B_ACTIONS), dtype=np.float64)

    # Double Q-Learning tables (Q1 and Q2)
    q1_a = np.zeros((n_runs, 2), dtype=np.float64)
    q2_a = np.zeros((n_runs, 2), dtype=np.float64)
    q1_b = np.zeros((n_runs, N_B_ACTIONS), dtype=np.float64)
    q2_b = np.zeros((n_runs, N_B_ACTIONS), dtype=np.float64)

    left_pct_q = np.zeros(n_episodes, dtype=np.float64)
    left_pct_dq = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        # --- 1. Q-Learning step ---
        # Random tie-breaking via tiny jitter
        greedy_a = np.argmax(q_a + rng.uniform(-1e-12, 1e-12, size=q_a.shape), axis=1)
        explore_a = rng.random(n_runs) < EPSILON
        act_a = np.where(explore_a, rng.integers(0, 2, size=n_runs), greedy_a)

        left_mask = (act_a == 1)
        left_pct_q[ep] = 100.0 * np.mean(left_mask)

        # Right action -> terminal R=0
        right_idx = run_idx[~left_mask]
        q_a[right_idx, 0] += ALPHA * (0.0 - q_a[right_idx, 0])

        # Left action -> transition to B, then take eps-greedy action in B
        left_idx = run_idx[left_mask]
        if left_idx.size > 0:
            q_a[left_idx, 1] += ALPHA * (np.max(q_b[left_idx], axis=1) - q_a[left_idx, 1])

            greedy_b = np.argmax(q_b[left_idx] + rng.uniform(-1e-12, 1e-12, size=(left_idx.size, N_B_ACTIONS)), axis=1)
            explore_b = rng.random(left_idx.size) < EPSILON
            act_b = np.where(explore_b, rng.integers(0, N_B_ACTIONS, size=left_idx.size), greedy_b)
            r_b = rng.normal(-0.1, 1.0, size=left_idx.size)
            q_b[left_idx, act_b] += ALPHA * (r_b - q_b[left_idx, act_b])

        # --- 2. Double Q-Learning step ---
        q_sum_a = q1_a + q2_a
        greedy_da = np.argmax(q_sum_a + rng.uniform(-1e-12, 1e-12, size=q_sum_a.shape), axis=1)
        explore_da = rng.random(n_runs) < EPSILON
        act_da = np.where(explore_da, rng.integers(0, 2, size=n_runs), greedy_da)

        d_left_mask = (act_da == 1)
        left_pct_dq[ep] = 100.0 * np.mean(d_left_mask)

        # Update A for Right action
        d_right_idx = run_idx[~d_left_mask]
        upd1_r = rng.random(d_right_idx.size) < 0.5
        r1 = d_right_idx[upd1_r]
        r2 = d_right_idx[~upd1_r]
        q1_a[r1, 0] += ALPHA * (0.0 - q1_a[r1, 0])
        q2_a[r2, 0] += ALPHA * (0.0 - q2_a[r2, 0])

        # Update A and B for Left action
        d_left_idx = run_idx[d_left_mask]
        if d_left_idx.size > 0:
            # 50/50 split updating Q1_A vs Q2_A
            upd1_a = rng.random(d_left_idx.size) < 0.5
            la1 = d_left_idx[upd1_a]
            la2 = d_left_idx[~upd1_a]

            if la1.size > 0:
                best_b1 = np.argmax(q1_b[la1] + rng.uniform(-1e-12, 1e-12, size=(la1.size, N_B_ACTIONS)), axis=1)
                q1_a[la1, 1] += ALPHA * (q2_b[la1, best_b1] - q1_a[la1, 1])
            if la2.size > 0:
                best_b2 = np.argmax(q2_b[la2] + rng.uniform(-1e-12, 1e-12, size=(la2.size, N_B_ACTIONS)), axis=1)
                q2_a[la2, 1] += ALPHA * (q1_b[la2, best_b2] - q2_a[la2, 1])

            # Choose action in B from Q1_B + Q2_B
            q_sum_b = q1_b[d_left_idx] + q2_b[d_left_idx]
            greedy_db = np.argmax(q_sum_b + rng.uniform(-1e-12, 1e-12, size=q_sum_b.shape), axis=1)
            explore_db = rng.random(d_left_idx.size) < EPSILON
            act_db = np.where(explore_db, rng.integers(0, N_B_ACTIONS, size=d_left_idx.size), greedy_db)
            r_db = rng.normal(-0.1, 1.0, size=d_left_idx.size)

            upd1_b = rng.random(d_left_idx.size) < 0.5
            lb1, ab1, rb1 = d_left_idx[upd1_b], act_db[upd1_b], r_db[upd1_b]
            lb2, ab2, rb2 = d_left_idx[~upd1_b], act_db[~upd1_b], r_db[~upd1_b]
            q1_b[lb1, ab1] += ALPHA * (rb1 - q1_b[lb1, ab1])
            q2_b[lb2, ab2] += ALPHA * (rb2 - q2_b[lb2, ab2])

    return left_pct_q, left_pct_dq


def main():
    print(f"Running Maximization Bias Experiment ({N_RUNS:,} runs x {N_EPISODES} episodes)...")
    left_q, left_dq = run_maximization_bias()

    print("\n=== Figure 6.5 Summary (% Left Actions from State A) ===")
    print(f"Peak % Left    — Q-Learning: {np.max(left_q):5.1f}% | Double Q-Learning: {np.max(left_dq):5.1f}%")
    print(f"Ep 100 % Left  — Q-Learning: {left_q[99]:5.1f}% | Double Q-Learning: {left_dq[99]:5.1f}%")
    print(f"Ep 300 % Left  — Q-Learning: {left_q[-1]:5.1f}% | Double Q-Learning: {left_dq[-1]:5.1f}% (Optimal = 5.0%)")

    episodes = np.arange(1, N_EPISODES + 1)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    ax.plot(episodes, left_q, label="Q-Learning", color="#dc2626", linewidth=2.2)
    ax.plot(episodes, left_dq, label="Double Q-Learning", color="#16a34a", linewidth=2.2)
    ax.axhline(5.0, color="#0f172a", linestyle="--", linewidth=1.6, label=r"Optimal ($\varepsilon/2 = 5\%$)")

    ax.set_title(f"Figure 6.5: Maximization Bias — Q-Learning vs. Double Q-Learning ({N_RUNS:,} Runs)")
    ax.set_xlabel("Episodes")
    ax.set_ylabel("% Left Actions from State A")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch06_maximization_bias.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
