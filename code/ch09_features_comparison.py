"""
Chapter 9 — Feature Representations: Polynomials, Fourier Basis & Tile Coding
Sutton & Barto Figures 9.5 & 9.10 on the 1000-State Random Walk
Outputs: assets/images/ch09_features_comparison.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

N_STATES = 1000
START_STATE = 500
MAX_STEP = 100
N_EPISODES = 5000
EVAL_INTERVAL = 100


def compute_true_values() -> np.ndarray:
    """Exact v_pi(s) for states 1..1000 via O(N) prefix-sum DP."""
    V = np.linspace(-1.0, 1.0, N_STATES + 1)
    V[0] = 0.0
    for _ in range(150):
        P = np.cumsum(V)
        next_V = np.zeros_like(V)
        for s in range(1, N_STATES + 1):
            left_term = max(0, MAX_STEP + 1 - s)
            l_start, l_end = max(1, s - MAX_STEP), s - 1
            left_sum = (P[l_end] - P[l_start - 1] if l_end >= l_start else 0.0) - left_term

            right_term = max(0, s + MAX_STEP - N_STATES)
            r_start, r_end = s + 1, min(N_STATES, s + MAX_STEP)
            right_sum = (P[r_end] - P[r_start - 1] if r_end >= r_start else 0.0) + right_term

            next_V[s] = (left_sum + right_sum) / (2.0 * MAX_STEP)
        if np.max(np.abs(next_V - V)) < 1e-7:
            V = next_V
            break
        V = next_V
    return V[1:]


def generate_episode(rng: random.Random):
    s = START_STATE
    states = []
    while True:
        states.append(s)
        step = rng.randint(1, MAX_STEP)
        s += -step if rng.random() < 0.5 else step
        if s <= 0:
            return states, -1.0
        if s > N_STATES:
            return states, 1.0


def build_basis_matrix(basis_type: str, order: int) -> np.ndarray:
    """Precompute feature matrix X of shape (1000, order + 1)."""
    u = np.arange(1, N_STATES + 1, dtype=np.float64) / N_STATES
    i = np.arange(order + 1, dtype=np.float64)[None, :]
    if basis_type == "poly":
        return u[:, None] ** i
    return np.cos(np.pi * u[:, None] * i)


def run_basis_experiment(true_v: np.ndarray, episodes_list, basis_type: str, order: int, alpha: float):
    """Train Gradient MC with precomputed basis features and record sqrt(VE) curve."""
    X = build_basis_matrix(basis_type, order)
    w = np.zeros(order + 1, dtype=np.float64)
    curve = []

    for ep_idx, (states, G) in enumerate(episodes_list, start=1):
        for s in states:
            x = X[s - 1]
            w += alpha * (G - float(np.dot(w, x))) * x
        if ep_idx % EVAL_INTERVAL == 0:
            v_est = X @ w
            curve.append(float(np.sqrt(np.mean((v_est - true_v) ** 2))))

    return np.array(curve, dtype=np.float64)


def run_tile_coding_experiment(true_v: np.ndarray, episodes_list, n_tilings: int, tile_width: int = 200):
    """
    Figure 9.10: 1D Tile Coding on 1000-state Random Walk.
    - 1 tiling  (state aggregation, width 200): 5 bins
    - 50 tilings (width 200, offset 4 states each): 50 x 6 tiles
    """
    tiles_per_tiling = (N_STATES // tile_width) + 1
    offsets = np.arange(n_tilings) * (tile_width // n_tilings) if n_tilings > 1 else np.array([0])

    # Precompute active tile indices for every state s in 1..1000
    s_vals = np.arange(N_STATES)[:, None]  # 0..999
    local_idx = (s_vals + offsets[None, :]) // tile_width
    base_idx = (np.arange(n_tilings) * tiles_per_tiling)[None, :]
    active_tiles = local_idx + base_idx  # shape (1000, n_tilings)

    w = np.zeros(n_tilings * tiles_per_tiling, dtype=np.float64)
    alpha = 0.0001 / n_tilings
    curve = []

    for ep_idx, (states, G) in enumerate(episodes_list, start=1):
        for s in states:
            idx = active_tiles[s - 1]
            v_hat = float(np.sum(w[idx]))
            w[idx] += alpha * (G - v_hat)
        if ep_idx % EVAL_INTERVAL == 0:
            v_est = np.sum(w[active_tiles], axis=1)
            curve.append(float(np.sqrt(np.mean((v_est - true_v) ** 2))))

    return np.array(curve, dtype=np.float64)


def main():
    print("Computing exact true values...")
    true_v = compute_true_values()

    n_runs = 5
    orders = [5, 10, 20]
    ep_axis = np.arange(EVAL_INTERVAL, N_EPISODES + 1, EVAL_INTERVAL)

    poly_curves = {o: np.zeros(len(ep_axis)) for o in orders}
    four_curves = {o: np.zeros(len(ep_axis)) for o in orders}
    tile1_curve = np.zeros(len(ep_axis))
    tile50_curve = np.zeros(len(ep_axis))

    print(f"Running Polynomial, Fourier & Tile Coding comparisons ({n_runs} runs x {N_EPISODES} episodes)...")
    for run in range(n_runs):
        rng = random.Random(100 + run)
        episodes = [generate_episode(rng) for _ in range(N_EPISODES)]

        for o in orders:
            poly_curves[o] += run_basis_experiment(true_v, episodes, "poly", o, alpha=1e-4)
            four_curves[o] += run_basis_experiment(true_v, episodes, "fourier", o, alpha=5e-5)

        tile1_curve += run_tile_coding_experiment(true_v, episodes, n_tilings=1, tile_width=200)
        tile50_curve += run_tile_coding_experiment(true_v, episodes, n_tilings=50, tile_width=200)

    for o in orders:
        poly_curves[o] /= n_runs
        four_curves[o] /= n_runs
    tile1_curve /= n_runs
    tile50_curve /= n_runs

    print("\n=== Final Root Mean Squared Value Error @ Episode 5,000 ===")
    for o in orders:
        print(f"  Order {o:2d} — Polynomial: {poly_curves[o][-1]:.4f} | Fourier Basis: {four_curves[o][-1]:.4f}")
    print(f"  Tile Coding — 1 Tiling (Agg): {tile1_curve[-1]:.4f} | 50 Tilings: {tile50_curve[-1]:.4f}")

    # 2-Panel Plot: Left = Figure 9.5, Right = Figure 9.10
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left: Figure 9.5 (Polynomials vs Fourier Basis)
    colors = {5: "#16a34a", 10: "#2563eb", 20: "#dc2626"}
    for o in orders:
        axes[0].plot(ep_axis, poly_curves[o], linestyle="--", color=colors[o], linewidth=1.7, label=f"Poly (n={o})")
        axes[0].plot(ep_axis, four_curves[o], linestyle="-", color=colors[o], linewidth=2.2, label=f"Fourier (n={o})")
    axes[0].set_title("Figure 9.5: Polynomials vs. Fourier Basis (1000-State Walk)")
    axes[0].set_xlabel("Episodes")
    axes[0].set_ylabel(r"$\sqrt{\overline{VE}}$ (5-Run Average)")
    axes[0].set_ylim(0, 0.45)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.5)

    # Right: Figure 9.10 (Tile Coding: 1 Tiling vs 50 Tilings)
    axes[1].plot(ep_axis, tile1_curve, color="#dc2626", linewidth=2.0, linestyle="--", label="1 Tiling (State Aggregation, width=200)")
    axes[1].plot(ep_axis, tile50_curve, color="#2563eb", linewidth=2.4, label="50 Tilings (Tile Coding, width=200)")
    axes[1].set_title("Figure 9.10: Tile Coding — 1 Tiling vs. 50 Tilings")
    axes[1].set_xlabel("Episodes")
    axes[1].set_ylabel(r"$\sqrt{\overline{VE}}$ (5-Run Average)")
    axes[1].set_ylim(0, 0.35)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch09_features_comparison.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
