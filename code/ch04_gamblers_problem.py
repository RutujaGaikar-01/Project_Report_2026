"""
Chapter 4 — Gambler's Problem: Value Iteration
Sutton & Barto Example 4.3 (Figure 4.3) & Exercise 4.9
Outputs: assets/images/ch04_gamblers_problem.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt

GOAL = 100


def solve_gamblers_problem(p_h: float = 0.4, theta: float = 1e-9):
    """
    Value Iteration for the Gambler's Problem (gamma = 1).
    Returns converged V, optimal stake policy pi_*, sweep count, and snapshots.
    """
    V = np.zeros(GOAL + 1, dtype=np.float64)
    V[GOAL] = 1.0  # Reward +1 upon reaching goal state 100

    snapshots = {}
    sweep = 0

    while True:
        delta = 0.0
        for s in range(1, GOAL):
            old_v = V[s]
            stakes = np.arange(1, min(s, GOAL - s) + 1)
            q_vals = p_h * V[s + stakes] + (1.0 - p_h) * V[s - stakes]
            V[s] = np.max(q_vals)
            delta = max(delta, abs(old_v - V[s]))

        sweep += 1
        if sweep in (1, 2, 3):
            snapshots[sweep] = V[1:GOAL].copy()

        if delta < theta:
            snapshots[sweep] = V[1:GOAL].copy()
            break

    # Extract optimal policy with epsilon-safe tie-breaking (smallest optimal stake)
    policy = np.zeros(GOAL + 1, dtype=np.int32)
    for s in range(1, GOAL):
        stakes = np.arange(1, min(s, GOAL - s) + 1)
        q_vals = p_h * V[s + stakes] + (1.0 - p_h) * V[s - stakes]
        best_q = np.max(q_vals)
        best_idx = np.where(q_vals >= best_q - 1e-9)[0][0]
        policy[s] = stakes[best_idx]

    return V, policy, sweep, snapshots


def main():
    # Primary benchmark: Example 4.3 (p_h = 0.4)
    p_main = 0.4
    V, policy, final_sweep, snaps = solve_gamblers_problem(p_h=p_main)

    print(f"=== Gambler's Problem Value Iteration (p_h = {p_main}) ===")
    print(f"Converged in {final_sweep} sweeps (theta = 1e-9)")
    for s in (10, 25, 50, 75, 90):
        print(f"  Capital ${s:2d}: V(s) = {V[s]:.4f}  |  Optimal Stake pi*(s) = ${policy[s]}")

    # Exercise 4.9 comparison: p_h = 0.25 and p_h = 0.55
    print("\n=== Exercise 4.9 Comparison ===")
    for p_alt in (0.25, 0.55):
        V_alt, pi_alt, sw_alt, _ = solve_gamblers_problem(p_h=p_alt)
        print(
            f"  p_h = {p_alt:.2f} -> converged in {sw_alt:3d} sweeps | "
            f"V($25)={V_alt[25]:.4f} (stake ${pi_alt[25]}), "
            f"V($50)={V_alt[50]:.4f} (stake ${pi_alt[50]})"
        )

    # 2-panel Figure 4.3 plot
    capitals = np.arange(1, GOAL)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Top panel: Value function convergence across sweeps
    axes[0].plot(capitals, snaps[1], label="Sweep 1", linestyle="--", color="#94a3b8", linewidth=1.5)
    axes[0].plot(capitals, snaps[2], label="Sweep 2", linestyle="--", color="#f59e0b", linewidth=1.6)
    axes[0].plot(capitals, snaps[3], label="Sweep 3", color="#16a34a", linewidth=1.8)
    axes[0].plot(capitals, snaps[final_sweep], label=f"Final Sweep ({final_sweep})", color="#2563eb", linewidth=2.3)
    axes[0].set_title(f"Gambler's Problem Value Iteration ($p_h = {p_main}$, Figure 4.3)")
    axes[0].set_ylabel("Value Estimates $V(s)$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper left")

    # Bottom panel: Fractal optimal stake policy
    axes[1].step(capitals, policy[1:GOAL], where="mid", color="#2563eb", linewidth=1.8)
    axes[1].set_xlabel("Capital ($s$)")
    axes[1].set_ylabel("Final Policy (Stake $\\pi_*(s)$)")
    axes[1].set_ylim(0, 55)
    axes[1].grid(True, alpha=0.3)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch04_gamblers_problem.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
