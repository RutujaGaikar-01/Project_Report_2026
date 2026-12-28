"""
Chapter 3 — 5x5 Gridworld MDP (Sutton & Barto, Figures 3.2 & 3.5)
Outputs: assets/images/ch03_gridworld.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt

GRID_SIZE = 5
GAMMA = 0.9
ACTIONS = [
    ("N", "↑", -1,  0),
    ("S", "↓",  1,  0),
    ("E", "→",  0,  1),
    ("W", "←",  0, -1),
]


def gridworld_step(r: int, c: int, dr: int, dc: int):
    """Deterministic transition dynamics p(s', r | s, a)."""
    if (r, c) == (0, 1):  # State A -> A' (+10)
        return 4, 1, 10.0
    if (r, c) == (0, 3):  # State B -> B' (+5)
        return 2, 3, 5.0

    nr, nc = r + dr, c + dc
    if nr < 0 or nr >= GRID_SIZE or nc < 0 or nc >= GRID_SIZE:
        return r, c, -1.0  # Off-grid penalty, stay in place
    return nr, nc, 0.0


def solve_random_policy_linear(gamma: float = GAMMA) -> np.ndarray:
    """Solve (I - gamma * P_pi) v_pi = r_pi directly via np.linalg.solve."""
    n_states = GRID_SIZE * GRID_SIZE
    P = np.zeros((n_states, n_states), dtype=np.float64)
    r_pi = np.zeros(n_states, dtype=np.float64)

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = r * GRID_SIZE + c
            for _, _, dr, dc in ACTIONS:
                nr, nc, reward = gridworld_step(r, c, dr, dc)
                ns = nr * GRID_SIZE + nc
                P[s, ns] += 0.25
                r_pi[s] += 0.25 * reward

    A_mat = np.eye(n_states) - gamma * P
    v_pi = np.linalg.solve(A_mat, r_pi)
    return v_pi.reshape(GRID_SIZE, GRID_SIZE)


def solve_bellman_optimality(gamma: float = GAMMA, theta: float = 1e-9):
    """Solve nonlinear Bellman optimality equations for v_* and pi_*."""
    V = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)

    while True:
        delta = 0.0
        next_V = np.zeros_like(V)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                q_vals = [
                    reward + gamma * V[nr, nc]
                    for _, _, dr, dc in ACTIONS
                    for nr, nc, reward in [gridworld_step(r, c, dr, dc)]
                ]
                next_V[r, c] = max(q_vals)
                delta = max(delta, abs(next_V[r, c] - V[r, c]))
        V = next_V
        if delta < theta:
            break

    # Extract all optimal actions (including ties)
    pi_arrows = [["" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            q_list = []
            for _, arrow, dr, dc in ACTIONS:
                nr, nc, reward = gridworld_step(r, c, dr, dc)
                q_list.append((reward + gamma * V[nr, nc], arrow))
            max_q = max(q for q, _ in q_list)
            pi_arrows[r][c] = "".join(
                arrow for q, arrow in q_list if abs(q - max_q) < 1e-5
            )

    return V, pi_arrows


def main():
    v_pi = solve_random_policy_linear(GAMMA)
    v_star, pi_star = solve_bellman_optimality(GAMMA)

    print("=== Figure 3.2: Random Policy v_pi (Linear Solve) ===")
    print(np.round(v_pi, 1))
    print("\n=== Figure 3.5: Optimal Value v_* ===")
    print(np.round(v_star, 1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Left: Figure 3.2
    axes[0].imshow(v_pi, cmap="RdBu", vmin=-3, vmax=10)
    axes[0].set_title(f"Figure 3.2: Random Policy $v_\\pi$ ($\\gamma={GAMMA}$)")
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            tag = ""
            if (r, c) == (0, 1): tag = "A\n"
            elif (r, c) == (4, 1): tag = "A'\n"
            elif (r, c) == (0, 3): tag = "B\n"
            elif (r, c) == (2, 3): tag = "B'\n"
            axes[0].text(
                c, r, f"{tag}{v_pi[r, c]:.1f}",
                ha="center", va="center", fontsize=10, fontweight="bold",
                color="white" if v_pi[r, c] > 6 else "black",
            )

    # Right: Figure 3.5
    axes[1].imshow(v_star, cmap="Blues", vmin=11, vmax=25)
    axes[1].set_title(f"Figure 3.5: Optimal $v_*$ & $\\pi_*$ ($\\gamma={GAMMA}$)")
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            axes[1].text(
                c, r, f"{v_star[r, c]:.1f}\n{pi_star[r][c]}",
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                color="white" if v_star[r, c] > 21 else "black",
            )

    for ax in axes:
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.grid(which="minor", color="#334155", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch03_gridworld.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()

