"""
Chapter 9 — 1000-State Random Walk: State Aggregation (Gradient MC & Semi-Gradient TD)
Sutton & Barto Figures 9.1 & 9.2
Outputs: assets/images/ch09_1000_state_walk.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

N_STATES = 1000
START_STATE = 500
MAX_STEP = 100
N_BINS = 10
BIN_SIZE = N_STATES // N_BINS  # 100 states per group


def compute_true_values() -> np.ndarray:
    """Exact v_pi(s) for states 1..1000 via O(N) prefix-sum Dynamic Programming."""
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
    return V[1:]  # shape (1000,)


def generate_episode(rng: random.Random):
    """Start at 500, jump uniformly +-1..+-100. Left terminal = -1, Right = +1."""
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


def run_gradient_mc_and_td0(n_episodes: int = 50_000, seed: int = 42):
    """Figure 9.1 & 9.2 (left): State Aggregation with Gradient MC and Semi-Gradient TD(0)."""
    rng = random.Random(seed)
    w_mc = np.zeros(N_BINS, dtype=np.float64)
    w_td = np.zeros(N_BINS, dtype=np.float64)
    visit_counts = np.zeros(N_STATES, dtype=np.float64)

    alpha_mc = 2e-5
    alpha_td = 2e-4

    for _ in range(n_episodes):
        states, G = generate_episode(rng)
        T = len(states)
        for t, s in enumerate(states):
            visit_counts[s - 1] += 1.0
            b = (s - 1) // BIN_SIZE

            # Gradient MC update
            w_mc[b] += alpha_mc * (G - w_mc[b])

            # Semi-Gradient TD(0) update
            if t + 1 < T:
                b_next = (states[t + 1] - 1) // BIN_SIZE
                target = w_td[b_next]
            else:
                target = G
            w_td[b] += alpha_td * (target - w_td[b])

    mu = visit_counts / np.sum(visit_counts)
    v_mc = np.repeat(w_mc, BIN_SIZE)
    v_td = np.repeat(w_td, BIN_SIZE)
    return v_mc, v_td, mu


def run_nstep_semigradient_td(true_v: np.ndarray, n_runs: int = 20, n_episodes: int = 10, seed: int = 7):
    """Figure 9.2 (right): n-step Semi-Gradient TD RMS error vs. alpha (20 groups of 50 states)."""
    n_list = [1, 2, 4, 8, 16, 32]
    alphas = np.linspace(0.05, 1.0, 20)
    n_groups = 20
    group_size = N_STATES // n_groups

    rng = random.Random(seed)
    all_runs = [[generate_episode(rng) for _ in range(n_episodes)] for _ in range(n_runs)]
    rms_grid = np.zeros((len(n_list), len(alphas)), dtype=np.float64)

    for n_idx, n in enumerate(n_list):
        total_rms = np.zeros(len(alphas), dtype=np.float64)
        for run_eps in all_runs:
            W = np.zeros((len(alphas), n_groups), dtype=np.float64)
            for states, r_term in run_eps:
                T = len(states)
                bins = [(s - 1) // group_size for s in states]
                for tau in range(T):
                    b_tau = bins[tau]
                    G = W[:, bins[tau + n]] if (tau + n < T) else r_term
                    W[:, b_tau] += alphas * (G - W[:, b_tau])

                v_est = np.repeat(W, group_size, axis=1)
                total_rms += np.sqrt(np.mean((v_est - true_v[None, :]) ** 2, axis=1))

        rms_grid[n_idx] = total_rms / (n_runs * n_episodes)

    return n_list, alphas, rms_grid


def main():
    print("Computing exact true values for 1000-state Random Walk...")
    true_v = compute_true_values()

    print("Running Gradient MC & Semi-Gradient TD(0) State Aggregation (50,000 episodes)...")
    v_mc, v_td, mu = run_gradient_mc_and_td0(n_episodes=50_000)

    print("Running n-step Semi-Gradient TD sweep (20 runs x 10 episodes)...")
    n_list, alphas, rms_grid = run_nstep_semigradient_td(true_v)

    rms_mc = float(np.sqrt(np.mean((v_mc - true_v) ** 2)))
    rms_td = float(np.sqrt(np.mean((v_td - true_v) ** 2)))
    best_flat = int(np.argmin(rms_grid))
    bn, ba = divmod(best_flat, len(alphas))

    print("\n=== Chapter 9: 1000-State Random Walk Summary ===")
    print(f"State Aggregation RMS Error — Gradient MC: {rms_mc:.4f} | Semi-Gradient TD(0): {rms_td:.4f}")
    print(f"n-Step Semi-Gradient TD Best — n={n_list[bn]}, alpha={alphas[ba]:.2f} -> RMS={rms_grid[bn, ba]:.4f}")

    # 2-Panel Plot: Left = Figs 9.1 & 9.2 (Values + mu(s)), Right = Fig 9.2 (n-step RMS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    states_x = np.arange(1, N_STATES + 1)

    # Left panel
    ax1 = axes[0]
    ax1.plot(states_x, true_v, "k--", linewidth=1.8, label=r"True Value $v_\pi(s)$")
    ax1.step(states_x, v_mc, where="mid", color="#2563eb", linewidth=2.0, label="Gradient MC (10 bins)")
    ax1.step(states_x, v_td, where="mid", color="#dc2626", linewidth=1.8, alpha=0.85, label="Semi-Gradient TD(0)")
    ax1.set_title("Figures 9.1 & 9.2: State Aggregation on 1000-State Random Walk")
    ax1.set_xlabel("State (1 to 1000)")
    ax1.set_ylabel("Value Scale")
    ax1.set_ylim(-1.05, 1.05)
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.fill_between(states_x, 0, mu, color="#94a3b8", alpha=0.25, label=r"State Distribution $\mu(s)$")
    ax1_r.set_ylabel(r"State Distribution $\mu(s)$", color="#64748b")
    ax1_r.set_ylim(0, np.max(mu) * 3.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    # Right panel
    colors = ["#dc2626", "#f59e0b", "#16a34a", "#2563eb", "#7c3aed", "#0f172a"]
    for i, n in enumerate(n_list):
        axes[1].plot(alphas, np.minimum(rms_grid[i], 0.56), label=f"n = {n}", color=colors[i], linewidth=2.0)
    axes[1].set_title("Figure 9.2 (Right): n-Step Semi-Gradient TD (20 Groups)")
    axes[1].set_xlabel(r"Step Size ($\alpha$)")
    axes[1].set_ylabel("Average RMS Error (First 10 Episodes)")
    axes[1].set_ylim(0.25, 0.55)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=2, fontsize=8.5)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch09_1000_state_walk.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
