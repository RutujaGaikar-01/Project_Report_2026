"""
Chapter 7 — 19-State Random Walk: n-Step TD Prediction
Sutton & Barto Example 7.1 (Figure 7.2)
Outputs: assets/images/ch07_nstep_random_walk.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

N_STATES = 19
START_STATE = 10
TRUE_VALUES = (np.arange(1, N_STATES + 1, dtype=np.float64) - 10.0) / 10.0

N_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
ALPHAS = np.linspace(0.0, 1.0, 21)  # 0.00, 0.05, ..., 1.00
N_RUNS = 100
N_EPISODES = 10


def generate_random_walk_episode(rng: random.Random):
    """Start at state 10; terminal 0 gives R=-1, terminal 20 gives R=+1."""
    s = START_STATE
    states = [s]
    while s != 0 and s != N_STATES + 1:
        s += -1 if rng.random() < 0.5 else 1
        states.append(s)
    terminal_reward = 1.0 if s == N_STATES + 1 else -1.0
    return states, terminal_reward


def evaluate_figure_7_2(n_runs: int = N_RUNS, n_episodes: int = N_EPISODES, seed: int = 42):
    """
    Vectorized over ALPHAS for each n in N_LIST.
    Returns rms_grid of shape (len(N_LIST), len(ALPHAS)).
    """
    rng = random.Random(seed)
    # Pre-generate identical episodes across all (n, alpha) pairs for low-variance comparison
    all_runs = [
        [generate_random_walk_episode(rng) for _ in range(n_episodes)]
        for _ in range(n_runs)
    ]

    n_alphas = len(ALPHAS)
    rms_grid = np.zeros((len(N_LIST), n_alphas), dtype=np.float64)

    for n_idx, n in enumerate(N_LIST):
        total_rms = np.zeros(n_alphas, dtype=np.float64)

        for run_episodes in all_runs:
            # V shape: (n_alphas, 21), initialized to 0 for all states
            V = np.zeros((n_alphas, N_STATES + 2), dtype=np.float64)

            for states, r_term in run_episodes:
                T = len(states) - 1
                # Exact n-step TD updates (gamma = 1; reward is 0 except at step T)
                for tau in range(T):
                    s_tau = states[tau]
                    if tau + n < T:
                        G = V[:, states[tau + n]]
                    else:
                        G = r_term
                    V[:, s_tau] += ALPHAS * (G - V[:, s_tau])

                # Accumulate RMS error across states 1..19 after each episode
                err = np.sqrt(np.mean((V[:, 1:N_STATES + 1] - TRUE_VALUES) ** 2, axis=1))
                total_rms += err

        rms_grid[n_idx] = total_rms / (n_runs * n_episodes)

    return rms_grid


def main():
    print(f"Running Figure 7.2 sweep ({N_RUNS} runs x {N_EPISODES} episodes x {len(N_LIST)} n-values)...")
    rms_grid = evaluate_figure_7_2()

    # Locate global optimal (n, alpha)
    best_flat = int(np.argmin(rms_grid))
    best_n_idx, best_a_idx = divmod(best_flat, len(ALPHAS))
    best_n = N_LIST[best_n_idx]
    best_alpha = ALPHAS[best_a_idx]
    best_rms = rms_grid[best_n_idx, best_a_idx]

    print("\n=== Figure 7.2 Results (19-State Random Walk, 100-Run Avg) ===")
    print(f"Optimal (n, alpha) = (n={best_n}, alpha={best_alpha:.2f}) -> Min RMS Error = {best_rms:.4f}\n")
    print("Best RMS Error per Horizon n:")
    for i, n in enumerate(N_LIST):
        a_opt = ALPHAS[int(np.argmin(rms_grid[i]))]
        r_opt = float(np.min(rms_grid[i]))
        print(f"  n = {n:3d} -> best alpha = {a_opt:.2f} | min RMS = {r_opt:.4f}")

    # Plot Figure 7.2
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(N_LIST)))

    for i, n in enumerate(N_LIST):
        y_vals = np.minimum(rms_grid[i], 0.56)  # Cap diverging tails cleanly as in Fig. 7.2
        ax.plot(ALPHAS, y_vals, label=f"n = {n}", color=colors[i], linewidth=2.0)

    ax.scatter([best_alpha], [best_rms], color="#0f172a", zorder=5, s=55,
               label=f"Best: n={best_n}, α={best_alpha:.2f} ({best_rms:.3f})")

    ax.set_title("Figure 7.2: 19-State Random Walk — n-Step TD Performance (100 Runs, 10 Episodes)")
    ax.set_xlabel(r"Step-Size Parameter ($\alpha$)")
    ax.set_ylabel("Average RMS Error Over 19 States & First 10 Episodes")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.25, 0.55)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch07_nstep_random_walk.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
