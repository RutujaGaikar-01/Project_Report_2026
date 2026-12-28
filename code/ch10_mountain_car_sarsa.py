"""
Chapter 10 — Mountain Car: Tile-Coded Episodic Semi-Gradient n-Step Sarsa
Sutton & Barto Figures 10.1–10.4 (Example 10.1)
Outputs: assets/images/ch10_mountain_car.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

# Mountain Car Physics Constants
POS_MIN, POS_MAX = -1.2, 0.5
VEL_MIN, VEL_MAX = -0.07, 0.07
ACTIONS = (-1, 0, 1)  # Reverse, Neutral, Forward
MAX_STEPS = 1000

# Tile Coding Constants: 8 tilings of 8x8 (9x9 with offset coverage) per action
N_TILINGS = 8
GRID_K = 8
CELLS_AXIS = GRID_K + 1
TILES_PER_TILING = CELLS_AXIS * CELLS_AXIS
TILES_PER_ACTION = N_TILINGS * TILES_PER_TILING
TOTAL_WEIGHTS = 3 * TILES_PER_ACTION

POS_TILE_W = (POS_MAX - POS_MIN) / GRID_K
VEL_TILE_W = (VEL_MAX - VEL_MIN) / GRID_K

# Asymmetric offsets (1, 3) for 8 tilings (Sutton & Barto Sec. 9.5.4)
OFFSETS_X = np.array([-((t * 1) % N_TILINGS) * (POS_TILE_W / N_TILINGS) for t in range(N_TILINGS)])
OFFSETS_Y = np.array([-((t * 3) % N_TILINGS) * (VEL_TILE_W / N_TILINGS) for t in range(N_TILINGS)])
TILING_BASE = np.arange(N_TILINGS, dtype=np.int32) * TILES_PER_TILING


def active_tiles(x: float, v: float, a_idx: int) -> np.ndarray:
    """Return the 8 active weight indices for (x, v, action)."""
    cols = np.clip(((x - POS_MIN - OFFSETS_X) / POS_TILE_W).astype(np.int32), 0, CELLS_AXIS - 1)
    rows = np.clip(((v - VEL_MIN - OFFSETS_Y) / VEL_TILE_W).astype(np.int32), 0, CELLS_AXIS - 1)
    return a_idx * TILES_PER_ACTION + TILING_BASE + rows * CELLS_AXIS + cols


def q_value(W: np.ndarray, x: float, v: float, a_idx: int) -> float:
    return float(np.sum(W[active_tiles(x, v, a_idx)]))


def best_action(W: np.ndarray, x: float, v: float, rng: random.Random) -> int:
    q_vals = [q_value(W, x, v, a) for a in range(3)]
    max_q = max(q_vals)
    best = [a for a, q in enumerate(q_vals) if abs(q - max_q) < 1e-9]
    return best[rng.randrange(len(best))]


def step_mountain_car(x: float, v: float, a_idx: int):
    force = ACTIONS[a_idx]
    nv = v + 0.001 * force - 0.0025 * np.cos(3.0 * x)
    nv = max(VEL_MIN, min(VEL_MAX, nv))
    nx = x + nv
    if nx <= POS_MIN:
        nx, nv = POS_MIN, 0.0
    done = nx >= POS_MAX
    return nx, nv, -1.0, done


def run_nstep_sarsa(n_step: int, alpha: float, n_episodes: int = 200, seed: int = 42):
    """Run Episodic Semi-Gradient n-Step Sarsa with optimistic init W = 0."""
    rng = random.Random(seed)
    W = np.zeros(TOTAL_WEIGHTS, dtype=np.float64)
    step_alpha = alpha / N_TILINGS
    steps_per_ep = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        x = rng.uniform(-0.6, -0.4)
        v = 0.0
        a = best_action(W, x, v, rng)

        s_x, s_v, acts, rews = [x], [v], [a], [0.0]
        T = float("inf")
        t = 0

        while True:
            if t < T:
                nx, nv, r, done = step_mountain_car(x, v, a)
                s_x.append(nx)
                s_v.append(nv)
                rews.append(r)

                if done or (t + 1) >= MAX_STEPS:
                    T = t + 1
                    acts.append(0)
                else:
                    na = best_action(W, nx, nv, rng)
                    acts.append(na)
                    x, v, a = nx, nv, na

            tau = t - n_step + 1
            if tau >= 0:
                upper = int(min(tau + n_step, T))
                G = sum(rews[tau + 1 : upper + 1])
                if tau + n_step < T:
                    G += q_value(W, s_x[tau + n_step], s_v[tau + n_step], acts[tau + n_step])

                tiles = active_tiles(s_x[tau], s_v[tau], acts[tau])
                q_tau = float(np.sum(W[tiles]))
                W[tiles] += step_alpha * (G - q_tau)

            if tau == T - 1:
                break
            t += 1

        steps_per_ep[ep] = T

    return W, steps_per_ep


def main():
    print("Training 3D Cost-to-Go Surface (n=4, alpha=0.5, 500 episodes)...")
    W_surf, surf_steps = run_nstep_sarsa(n_step=4, alpha=0.5, n_episodes=500, seed=42)

    configs = [
        ("n = 1, α = 0.2", 1, 0.2, "#94a3b8", "--"),
        ("n = 1, α = 0.5", 1, 0.5, "#dc2626", "-"),
        ("n = 8, α = 0.3", 8, 0.3, "#2563eb", "-"),
        ("n = 8, α = 0.5", 8, 0.5, "#16a34a", "-"),
    ]
    n_runs = 8
    n_eps = 200
    curves = {}

    print(f"Comparing n=1 vs. n=8 across step sizes ({n_runs} runs x {n_eps} episodes)...")
    for label, n_s, a_val, _, _ in configs:
        all_runs = np.zeros((n_runs, n_eps), dtype=np.float64)
        for r in range(n_runs):
            _, ep_steps = run_nstep_sarsa(n_step=n_s, alpha=a_val, n_episodes=n_eps, seed=100 * r + n_s)
            all_runs[r] = ep_steps
        curves[label] = np.mean(all_runs, axis=0)

    print("\n=== Mountain Car Semi-Gradient n-Step Sarsa Summary ===")
    print(f"500-Ep Surface Run — Last 50 Eps Avg Steps: {np.mean(surf_steps[-50:]):.1f}")
    for label, _, _, _, _ in configs:
        print(f"  {label:16s} -> Avg Steps (All 200 Eps): {np.mean(curves[label]):6.1f} | Final 20 Eps: {np.mean(curves[label][-20:]):5.1f}")

    # 2-Panel Figure: Left = 3D Cost-to-Go Surface (Fig. 10.1), Right = n=1 vs n=8 Curves (Fig. 10.3)
    fig = plt.figure(figsize=(14.5, 5.6))

    # Left: 3D Surface
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    xs = np.linspace(POS_MIN, POS_MAX, 35)
    vs = np.linspace(VEL_MIN, VEL_MAX, 35)
    X, V_grid = np.meshgrid(xs, vs)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            max_q = max(q_value(W_surf, X[i, j], V_grid[i, j], a) for a in range(3))
            Z[i, j] = -max_q

    surf = ax1.plot_surface(X, V_grid, Z, cmap="viridis", edgecolor="none", alpha=0.92)
    ax1.set_title("Figure 10.1: Learned Cost-to-Go Surface (500 Episodes)")
    ax1.set_xlabel("Position (x)")
    ax1.set_ylabel("Velocity (v)")
    ax1.set_zlabel(r"$-\max_a \hat{q}(s, a, \mathbf{w})$")
    ax1.view_init(elev=28, azim=-125)
    fig.colorbar(surf, ax=ax1, shrink=0.58, pad=0.1, label="Steps to Goal")

    # Right: Learning Curves (n=1 vs n=8)
    ax2 = fig.add_subplot(1, 2, 2)
    eps_axis = np.arange(1, n_eps + 1)
    for label, _, _, color, ls in configs:
        ax2.plot(eps_axis, curves[label], label=label, color=color, linestyle=ls, linewidth=2.0)
    ax2.set_yscale("log")
    ax2.set_title(f"Figures 10.2–10.4: n = 1 vs. n = 8 Semi-Gradient Sarsa ({n_runs}-Run Avg)")
    ax2.set_xlabel("Episodes")
    ax2.set_ylabel("Steps per Episode (Log Scale)")
    ax2.set_ylim(100, 1000)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch10_mountain_car.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
