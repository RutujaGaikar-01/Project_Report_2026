"""
Chapter 12 — 19-State Random Walk: Off-line λ-Return, TD(λ) & True Online TD(λ)
Sutton & Barto Figures 12.3, 12.6 & 12.8
Outputs: assets/images/ch12_random_walk_lambda.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

N_STATES = 19
START_STATE = 10
TRUE_V = (np.arange(1, N_STATES + 1, dtype=np.float64) - 10.0) / 10.0

LAMBDAS = [0.0, 0.4, 0.8, 0.9, 0.95, 0.99, 1.0]
ALPHAS = np.linspace(0.0, 1.0, 21)
N_RUNS = 50
N_EPISODES = 10


def generate_episode(rng: random.Random):
    """Start at state 10; terminal 0 gives R=-1, terminal 20 gives R=+1."""
    s = START_STATE
    states = [s]
    while s != 0 and s != N_STATES + 1:
        s += -1 if rng.random() < 0.5 else 1
        states.append(s)
    r_term = 1.0 if s == N_STATES + 1 else -1.0
    return states, r_term


def run_algorithm_sweep(all_runs, algo: str) -> np.ndarray:
    """
    Evaluate 'offline', 'td_lambda', or 'true_online' vectorized across ALPHAS.
    Returns rms_grid of shape (len(LAMBDAS), len(ALPHAS)).
    """
    n_a = len(ALPHAS)
    rms_grid = np.zeros((len(LAMBDAS), n_a), dtype=np.float64)

    for l_idx, lam in enumerate(LAMBDAS):
        total_rms = np.zeros(n_a, dtype=np.float64)

        for run_eps in all_runs:
            V = np.zeros((n_a, N_STATES + 2), dtype=np.float64)

            for states, r_term in run_eps:
                T = len(states) - 1

                if algo == "offline":
                    # Off-line λ-return: compute G_t^λ backward using episode-start V
                    G_lam = np.full(n_a, r_term, dtype=np.float64)
                    delta_V = np.zeros_like(V)
                    for t in range(T - 1, -1, -1):
                        s_t = states[t]
                        if t < T - 1:
                            s_next = states[t + 1]
                            G_lam = (1.0 - lam) * V[:, s_next] + lam * G_lam
                        delta_V[:, s_t] += ALPHAS * (G_lam - V[:, s_t])
                    V += delta_V

                elif algo == "td_lambda":
                    # Standard Online TD(λ) with accumulating traces
                    Z = np.zeros((n_a, N_STATES + 2), dtype=np.float64)
                    for t in range(T):
                        s_t, s_next = states[t], states[t + 1]
                        r = r_term if (t == T - 1) else 0.0
                        v_next = 0.0 if (t == T - 1) else V[:, s_next]
                        delta = r + v_next - V[:, s_t]
                        Z *= lam
                        Z[:, s_t] += 1.0
                        V += (ALPHAS * delta)[:, None] * Z

                else:  # true_online
                    # True Online TD(λ) with Dutch traces
                    Z = np.zeros((n_a, N_STATES + 2), dtype=np.float64)
                    v_old = np.zeros(n_a, dtype=np.float64)
                    for t in range(T):
                        s_t, s_next = states[t], states[t + 1]
                        r = r_term if (t == T - 1) else 0.0
                        v_t = V[:, s_t].copy()
                        v_next = np.zeros(n_a) if (t == T - 1) else V[:, s_next].copy()
                        delta = r + v_next - v_t

                        Z *= lam
                        Z[:, s_t] += 1.0 - ALPHAS * Z[:, s_t]

                        V += (ALPHAS * (delta + v_t - v_old))[:, None] * Z
                        V[:, s_t] -= ALPHAS * (v_t - v_old)
                        v_old = v_next

                # Cap diverging runs before accumulating RMS error
                V = np.clip(V, -10.0, 10.0)
                err = np.sqrt(np.mean((V[:, 1 : N_STATES + 1] - TRUE_V[None, :]) ** 2, axis=1))
                total_rms += err

        rms_grid[l_idx] = total_rms / (len(all_runs) * N_EPISODES)

    return rms_grid


def main():
    rng = random.Random(42)
    all_runs = [[generate_episode(rng) for _ in range(N_EPISODES)] for _ in range(N_RUNS)]

    print(f"Running 19-State Random Walk λ-Sweep ({N_RUNS} runs x {N_EPISODES} episodes)...")
    res_offline = run_algorithm_sweep(all_runs, "offline")
    res_tdlam = run_algorithm_sweep(all_runs, "td_lambda")
    res_true = run_algorithm_sweep(all_runs, "true_online")

    print("\n=== Best (λ, α) Pair & Minimum RMS Error ===")
    for name, grid in [
        ("Off-line λ-Return (Fig. 12.3)  ", res_offline),
        ("Online TD(λ)      (Fig. 12.6)  ", res_tdlam),
        ("True Online TD(λ) (Fig. 12.8)  ", res_true),
    ]:
        bi, ba = divmod(int(np.argmin(grid)), len(ALPHAS))
        print(f"  {name} -> λ = {LAMBDAS[bi]:.2f}, α = {ALPHAS[ba]:.2f} | Min RMS = {grid[bi, ba]:.4f}")

    # 3-Panel Comparison Figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True)
    colors = ["#dc2626", "#f59e0b", "#16a34a", "#2563eb", "#7c3aed", "#0891b2", "#0f172a"]
    panels = [
        ("Figure 12.3: Off-line λ-Return", res_offline),
        ("Figure 12.6: Online TD(λ) (Accumulating)", res_tdlam),
        ("Figure 12.8: True Online TD(λ) (Dutch)", res_true),
    ]

    for ax, (title, grid) in zip(axes, panels):
        for i, lam in enumerate(LAMBDAS):
            ax.plot(ALPHAS, np.minimum(grid[i], 0.56), label=f"λ = {lam}", color=colors[i], linewidth=1.9)
        ax.set_title(title)
        ax.set_xlabel(r"Step Size ($\alpha$)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.25, 0.55)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=8)

    axes[0].set_ylabel("Average RMS Error Over 19 States & First 10 Episodes")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch12_random_walk_lambda.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
