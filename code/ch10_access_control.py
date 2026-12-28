"""
Chapter 10 — Access-Control Queuing Task: Differential Semi-Gradient Sarsa
Sutton & Barto Figure 10.5 (Section 10.3)
Outputs: assets/images/ch10_access_control.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

N_SERVERS = 10
PRIORITIES = (1, 2, 4, 8)  # Rewards for accepting each priority class
P_FREE = 0.06              # Probability each busy server becomes free per step

ALPHA = 0.01
BETA = 0.01
EPSILON = 0.1
N_STEPS = 2_000_000


def choose_action(q_row: np.ndarray, free_servers: int, rng: random.Random) -> int:
    """Actions: 0 = Reject, 1 = Accept (only allowed if free_servers > 0)."""
    if free_servers == 0:
        return 0
    if rng.random() < EPSILON:
        return rng.randrange(2)
    if abs(q_row[0] - q_row[1]) < 1e-9:
        return rng.randrange(2)
    return 1 if q_row[1] > q_row[0] else 0


def run_differential_sarsa(n_steps: int = N_STEPS, seed: int = 42):
    """
    Differential Semi-Gradient Sarsa (tabular linear features over (free_servers, priority)).
    Updates Q[free, prio, action] and average reward estimate R_bar.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Q shape: (free_servers: 0..10, priority_idx: 0..3, action: 0=Reject / 1=Accept)
    Q = np.zeros((N_SERVERS + 1, 4, 2), dtype=np.float64)
    r_bar = 0.0

    free = N_SERVERS
    prio = rng.randrange(4)
    action = choose_action(Q[free, prio], free, rng)

    for _ in range(n_steps):
        # 1. Execute action
        if action == 1 and free > 0:
            reward = float(PRIORITIES[prio])
            free_after = free - 1
        else:
            reward = 0.0
            free_after = free

        # 2. Busy servers independently become free with probability P_FREE
        busy = N_SERVERS - free_after
        freed = int(np_rng.binomial(busy, P_FREE)) if busy > 0 else 0
        next_free = free_after + freed
        next_prio = rng.randrange(4)
        next_action = choose_action(Q[next_free, next_prio], next_free, rng)

        # 3. Differential TD error & updates
        delta = reward - r_bar + Q[next_free, next_prio, next_action] - Q[free, prio, action]
        r_bar += BETA * delta
        Q[free, prio, action] += ALPHA * delta

        free, prio, action = next_free, next_prio, next_action

    # Extract greedy policy (for free_servers 1..10) and differential state values
    policy = np.zeros((4, N_SERVERS), dtype=np.int32)
    v_diff = np.zeros((4, N_SERVERS + 1), dtype=np.float64)

    for p in range(4):
        v_diff[p, 0] = Q[0, p, 0]
        for f in range(1, N_SERVERS + 1):
            policy[p, f - 1] = 1 if Q[f, p, 1] >= Q[f, p, 0] else 0
            v_diff[p, f] = max(Q[f, p, 0], Q[f, p, 1])

    return Q, r_bar, policy, v_diff


def main():
    print(f"Running Differential Semi-Gradient Sarsa ({N_STEPS:,} steps)...")
    _, r_bar, policy, v_diff = run_differential_sarsa()

    print("\n=== Figure 10.5: Access-Control Queuing Summary ===")
    print(f"Learned Average Reward Rate (R_bar): {r_bar:.4f} per step\n")
    print("Learned Policy (1=Accept, 0=Reject) for Free Servers 1..10:")
    for p_idx, prio_val in enumerate(PRIORITIES):
        row_str = " ".join(str(x) for x in policy[p_idx])
        print(f"  Priority {prio_val}: [ {row_str} ]")

    # 2-Panel Figure 10.5
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left Panel: Accept / Reject Policy Matrix
    cmap = ListedColormap(["#fca5a5", "#86efac"])  # 0=Reject (red), 1=Accept (green)
    axes[0].imshow(policy, cmap=cmap, aspect="auto", origin="lower", vmin=0, vmax=1)
    for p in range(4):
        for f in range(N_SERVERS):
            lbl = "A" if policy[p, f] == 1 else "R"
            axes[0].text(f, p, lbl, ha="center", va="center", fontweight="bold", fontsize=10, color="#0f172a")
    axes[0].set_title(f"Figure 10.5 (Top): Learned Policy (R̄ = {r_bar:.3f})")
    axes[0].set_xlabel("Number of Free Servers")
    axes[0].set_ylabel("Customer Priority")
    axes[0].set_xticks(range(N_SERVERS))
    axes[0].set_xticklabels(range(1, N_SERVERS + 1))
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels([f"Priority {p}" for p in PRIORITIES])

    # Right Panel: Differential Value Function
    servers_x = np.arange(0, N_SERVERS + 1)
    colors = ["#dc2626", "#f59e0b", "#2563eb", "#16a34a"]
    for p_idx, prio_val in enumerate(PRIORITIES):
        axes[1].plot(servers_x, v_diff[p_idx], "o-", color=colors[p_idx], linewidth=2.2,
                     markersize=5, label=f"Priority {prio_val}")
    axes[1].set_title("Figure 10.5 (Bottom): Differential Value Function")
    axes[1].set_xlabel("Number of Free Servers")
    axes[1].set_ylabel(r"Differential Value $\max_a \hat{q}(s, a, \mathbf{w})$")
    axes[1].set_xticks(servers_x)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch10_access_control.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
