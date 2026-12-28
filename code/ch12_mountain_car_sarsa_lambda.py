"""
Chapter 12 — Mountain Car: Sarsa(λ) Trace Comparison (Accumulating, Replacing & Dutch)
Sutton & Barto Figures 12.10 & 12.11
Outputs: assets/images/ch12_mountain_car_sarsa_lambda.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

# Mountain Car Physics Constants
POS_MIN, POS_MAX = -1.2, 0.5
VEL_MIN, VEL_MAX = -0.07, 0.07
ACTIONS = (-1, 0, 1)
MAX_STEPS = 500

# Tile Coding: 8 tilings of 8x8 (9x9 with offset coverage) per action
N_TILINGS = 8
GRID_K = 8
CELLS_AXIS = GRID_K + 1
TILES_PER_TILING = CELLS_AXIS * CELLS_AXIS
TILES_PER_ACTION = N_TILINGS * TILES_PER_TILING
TOTAL_WEIGHTS = 3 * TILES_PER_ACTION

POS_TILE_W = (POS_MAX - POS_MIN) / GRID_K
VEL_TILE_W = (VEL_MAX - VEL_MIN) / GRID_K
OFFSETS_X = np.array([-((t * 1) % N_TILINGS) * (POS_TILE_W / N_TILINGS) for t in range(N_TILINGS)])
OFFSETS_Y = np.array([-((t * 3) % N_TILINGS) * (VEL_TILE_W / N_TILINGS) for t in range(N_TILINGS)])
TILING_BASE = np.arange(N_TILINGS, dtype=np.int32) * TILES_PER_TILING


def active_tiles(x: float, v: float, a_idx: int) -> np.ndarray:
    cols = np.clip(((x - POS_MIN - OFFSETS_X) / POS_TILE_W).astype(np.int32), 0, CELLS_AXIS - 1)
    rows = np.clip(((v - VEL_MIN - OFFSETS_Y) / VEL_TILE_W).astype(np.int32), 0, CELLS_AXIS - 1)
    return a_idx * TILES_PER_ACTION + TILING_BASE + rows * CELLS_AXIS + cols


def best_action(W: np.ndarray, x: float, v: float, rng: random.Random):
    t_list = [active_tiles(x, v, a) for a in range(3)]
    q_vals = [float(np.sum(W[t])) for t in t_list]
    max_q = max(q_vals)
    best = [a for a, q in enumerate(q_vals) if abs(q - max_q) < 1e-9]
    a_star = best[rng.randrange(len(best))]
    return a_star, t_list[a_star], q_vals[a_star]


def step_car(x: float, v: float, a_idx: int):
    nv = v + 0.001 * ACTIONS[a_idx] - 0.0025 * np.cos(3.0 * x)
    nv = max(VEL_MIN, min(VEL_MAX, nv))
    nx = x + nv
    if nx <= POS_MIN:
        nx, nv = POS_MIN, 0.0
    return nx, nv, -1.0, (nx >= POS_MAX)


def run_sarsa_lambda(lam: float, alpha: float, trace_type: str = "replacing", n_episodes: int = 50, seed: int = 0) -> float:
    """
    Run Sarsa(λ) on Mountain Car and return average steps over n_episodes.
    trace_type in {'accumulating', 'replacing', 'dutch'}.
    """
    rng = random.Random(seed)
    W = np.zeros(TOTAL_WEIGHTS, dtype=np.float64)
    step_alpha = alpha / N_TILINGS
    total_steps = 0

    for _ in range(n_episodes):
        Z = np.zeros(TOTAL_WEIGHTS, dtype=np.float64)
        x = rng.uniform(-0.6, -0.4)
        v = 0.0
        a, tiles, q_curr = best_action(W, x, v, rng)
        q_old = 0.0

        for step in range(1, MAX_STEPS + 1):
            nx, nv, r, done = step_car(x, v, a)
            if done:
                q_next = 0.0
            else:
                na, next_tiles, q_next = best_action(W, nx, nv, rng)

            delta = r + q_next - q_curr

            if trace_type == "accumulating":
                Z *= lam
                Z[tiles] += 1.0
                W += step_alpha * delta * Z
            elif trace_type == "replacing":
                Z *= lam
                Z[tiles] = 1.0
                W += step_alpha * delta * Z
            else:  # dutch / True Online Sarsa(λ)
                Z *= lam
                z_dot = float(np.sum(Z[tiles]))
                Z[tiles] += 1.0 - step_alpha * z_dot
                W += step_alpha * (delta + q_curr - q_old) * Z
                W[tiles] -= step_alpha * (q_curr - q_old)
                q_old = q_next

            # Abort if weights diverge (common for accumulating traces at large α)
            if not np.isfinite(W[tiles[0]]) or abs(W[tiles[0]]) > 1e5:
                return float(MAX_STEPS)

            total_steps += 1
            if done:
                break

            x, v, a, tiles, q_curr = nx, nv, na, next_tiles, q_next

    return total_steps / n_episodes


def main():
    n_runs = 6
    n_episodes = 50

    # --- Experiment 1: Figure 12.10 (Replacing Traces across λ and α) ---
    lambdas_10 = [0.0, 0.68, 0.84, 0.92, 0.96, 0.99]
    alphas_10 = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    res_fig10 = np.zeros((len(lambdas_10), len(alphas_10)), dtype=np.float64)

    print(f"Running Figure 12.10: Sarsa(λ) Replacing Traces ({n_runs} runs x {n_episodes} eps)...")
    for i, lam in enumerate(lambdas_10):
        for j, a in enumerate(alphas_10):
            vals = [run_sarsa_lambda(lam, a, "replacing", n_episodes, seed=100 * r + i) for r in range(n_runs)]
            res_fig10[i, j] = float(np.mean(vals))

    # --- Experiment 2: Figure 12.11 (Trace Type Comparison at λ = 0.90) ---
    alphas_11 = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    trace_types = [
        ("True Online Sarsa(λ) (Dutch)", "dutch", "#16a34a"),
        ("Sarsa(λ) Replacing Traces",    "replacing", "#2563eb"),
        ("Sarsa(λ) Accumulating Traces", "accumulating", "#dc2626"),
    ]
    res_fig11 = {}

    print(f"Running Figure 12.11: Trace Comparison at λ = 0.90 ({n_runs} runs x {n_episodes} eps)...")
    for label, t_type, _ in trace_types:
        means = []
        for a in alphas_11:
            vals = [run_sarsa_lambda(0.90, a, t_type, n_episodes, seed=200 * r) for r in range(n_runs)]
            means.append(float(np.mean(vals)))
        res_fig11[label] = np.array(means)

    print("\n=== Mountain Car Sarsa(λ) Summary (Avg Steps Over First 50 Episodes) ===")
    bi, bj = divmod(int(np.argmin(res_fig10)), len(alphas_10))
    print(f"Fig. 12.10 Best Replacing Trace: λ = {lambdas_10[bi]}, α×8 = {alphas_10[bj]:.1f} -> {res_fig10[bi, bj]:.1f} steps")
    for label, _, _ in trace_types:
        best_idx = int(np.argmin(res_fig11[label]))
        print(f"Fig. 12.11 {label:28s}: best α×8 = {alphas_11[best_idx]:.1f} -> {res_fig11[label][best_idx]:.1f} steps")

    # 2-Panel Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Figure 12.10
    colors_10 = ["#dc2626", "#f59e0b", "#16a34a", "#2563eb", "#7c3aed", "#0f172a"]
    for i, lam in enumerate(lambdas_10):
        axes[0].plot(alphas_10, res_fig10[i], "o-", color=colors_10[i], linewidth=2.0, label=f"λ = {lam}")
    axes[0].set_title(f"Figure 12.10: Sarsa(λ) Replacing Traces ({n_runs}-Run Avg)")
    axes[0].set_xlabel(r"Step Size $\alpha \times n_{\mathrm{tilings}}$")
    axes[0].set_ylabel("Avg Steps per Episode (First 50 Eps)")
    axes[0].set_ylim(140, 420)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.5)

    # Right: Figure 12.11
    for label, _, color in trace_types:
        axes[1].plot(alphas_11, res_fig11[label], "s-", color=color, linewidth=2.2, label=label)
    axes[1].set_title(r"Figure 12.11: Accumulating vs. Replacing vs. Dutch ($\lambda = 0.90$)")
    axes[1].set_xlabel(r"Step Size $\alpha \times n_{\mathrm{tilings}}$")
    axes[1].set_ylabel("Avg Steps per Episode (First 50 Eps)")
    axes[1].set_ylim(140, 480)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8.5)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch12_mountain_car_sarsa_lambda.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
