"""
Chapter 3 — Recycling Robot MDP (Sutton & Barto, Examples 3.3 & 3.9)
Solves v*(high), v*(low) and plots optimal policy phase boundaries for
pi*(low) across survival probability beta and discount factor gamma.
Outputs: assets/images/ch03_recycling_robot.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Default MDP parameters
ALPHA = 0.7
R_SEARCH = 4.0
R_WAIT = 1.0
R_RESCUE = -3.0


def solve_recycling_robot(
    alpha: float = ALPHA,
    beta: float = 0.5,
    r_search: float = R_SEARCH,
    r_wait: float = R_WAIT,
    gamma: float = 0.9,
    theta: float = 1e-10,
):
    """Solve Bellman optimality equations for the 2-state Recycling Robot."""
    v_h, v_l = 0.0, 0.0

    while True:
        q_hs = r_search + gamma * (alpha * v_h + (1.0 - alpha) * v_l)
        q_hw = r_wait + gamma * v_h

        q_ls = beta * (r_search + gamma * v_l) + (1.0 - beta) * (R_RESCUE + gamma * v_h)
        q_lw = r_wait + gamma * v_l
        q_lr = 0.0 + gamma * v_h

        next_vh = max(q_hs, q_hw)
        next_vl = max(q_ls, q_lw, q_lr)

        if max(abs(next_vh - v_h), abs(next_vl - v_l)) < theta:
            v_h, v_l = next_vh, next_vl
            break
        v_h, v_l = next_vh, next_vl

    # Action index for low state: 0 = wait, 1 = recharge, 2 = search
    low_q = [q_lw, q_lr, q_ls]
    pi_low_idx = int(np.argmax(low_q))
    pi_high = "search" if q_hs >= q_hw else "wait"
    pi_low = ["wait", "recharge", "search"][pi_low_idx]

    return v_h, v_l, pi_high, pi_low, pi_low_idx


def main():
    # 1. Print baseline Example 3.9 solution
    vh, vl, ph, pl, _ = solve_recycling_robot(alpha=0.7, beta=0.5, gamma=0.9)
    print("=== Recycling Robot Baseline (alpha=0.7, beta=0.5, gamma=0.9) ===")
    print(f"v*(high) = {vh:.4f}  |  pi*(high) = {ph}")
    print(f"v*(low)  = {vl:.4f}  |  pi*(low)  = {pl}")

    # 2. Compute 2D phase diagram over (beta, gamma)
    betas = np.linspace(0.0, 1.0, 120)
    gammas = np.linspace(0.0, 0.95, 120)
    policy_map = np.zeros((len(gammas), len(betas)), dtype=int)

    for i, g in enumerate(gammas):
        for j, b in enumerate(betas):
            _, _, _, _, idx = solve_recycling_robot(alpha=ALPHA, beta=b, gamma=g)
            policy_map[i, j] = idx

    # 3. Compute value curves vs beta at gamma = 0.9
    vh_curve, vl_curve = [], []
    for b in betas:
        vh_b, vl_b, _, _, _ = solve_recycling_robot(alpha=ALPHA, beta=b, gamma=0.9)
        vh_curve.append(vh_b)
        vl_curve.append(vl_b)

    # 4. Plot 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: Policy phase diagram for pi*(low)
    cmap = ListedColormap(["#f59e0b", "#2563eb", "#16a34a"])  # wait, recharge, search
    axes[0].imshow(
        policy_map,
        origin="lower",
        aspect="auto",
        extent=[betas[0], betas[-1], gammas[0], gammas[-1]],
        cmap=cmap,
        vmin=0,
        vmax=2,
    )
    axes[0].set_title(r"Optimal Policy $\pi_*(\mathrm{low})$ Across $(\beta, \gamma)$")
    axes[0].set_xlabel(r"Survival Probability $\beta = P(\mathrm{low}\mid\mathrm{low}, \mathrm{search})$")
    axes[0].set_ylabel(r"Discount Factor $\gamma$")
    legend_handles = [
        Patch(facecolor="#f59e0b", label="wait"),
        Patch(facecolor="#2563eb", label="recharge"),
        Patch(facecolor="#16a34a", label="search"),
    ]
    axes[0].legend(handles=legend_handles, loc="lower right", framealpha=0.92)

    # Right panel: Optimal values vs beta at gamma = 0.9
    axes[1].plot(betas, vh_curve, label=r"$v_*(\mathrm{high})$", color="#2563eb", linewidth=2.2)
    axes[1].plot(betas, vl_curve, label=r"$v_*(\mathrm{low})$", color="#dc2626", linewidth=2.2)
    axes[1].set_title(r"Optimal Values vs. $\beta$ ($\alpha=0.7, \gamma=0.9$)")
    axes[1].set_xlabel(r"Survival Probability $\beta$")
    axes[1].set_ylabel("Optimal State Value")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch03_recycling_robot.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
