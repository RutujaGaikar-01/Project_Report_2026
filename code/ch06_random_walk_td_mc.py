"""
Chapter 6 — 5-State Random Walk: TD(0) vs. Constant-alpha MC & Batch Updating
Sutton & Barto Example 6.2 & Figure 6.2
Outputs: assets/images/ch06_random_walk.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

TRUE_VALUES = np.array([1, 2, 3, 4, 5], dtype=np.float64) / 6.0
STATE_LABELS = ["A", "B", "C", "D", "E"]


def rms_error(v_est: np.ndarray) -> float:
    return float(np.sqrt(np.mean((v_est[1:6] - TRUE_VALUES) ** 2)))


def generate_episode(rng: random.Random):
    """Start at C (state 3); left terminal = 0 (R=0), right terminal = 6 (R=+1)."""
    s = 3
    states = [3]
    while s != 0 and s != 6:
        s += -1 if rng.random() < 0.5 else 1
        states.append(s)
    return states, (1.0 if s == 6 else 0.0)


def td0_snapshots(alpha: float = 0.1, seed: int = 42):
    """Left panel of Example 6.2: TD(0) value estimates at episodes 0, 1, 10, 100."""
    rng = random.Random(seed)
    V = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0], dtype=np.float64)
    snaps = {0: V[1:6].copy()}

    for ep in range(1, 101):
        states, _ = generate_episode(rng)
        for t in range(len(states) - 1):
            s, s_next = states[t], states[t + 1]
            r = 1.0 if s_next == 6 else 0.0
            V[s] += alpha * (r + V[s_next] - V[s])
        if ep in (1, 10, 100):
            snaps[ep] = V[1:6].copy()

    return snaps


def empirical_rms_comparison(n_runs: int = 100, n_episodes: int = 100, seed: int = 7):
    """Right panel of Example 6.2: TD(0) vs. Constant-alpha MC across step sizes."""
    td_alphas = [0.05, 0.10, 0.15]
    mc_alphas = [0.01, 0.02, 0.03, 0.04]

    td_rms = {a: np.zeros(n_episodes + 1, dtype=np.float64) for a in td_alphas}
    mc_rms = {a: np.zeros(n_episodes + 1, dtype=np.float64) for a in mc_alphas}

    rng = random.Random(seed)
    for _ in range(n_runs):
        episodes = [generate_episode(rng) for _ in range(n_episodes)]

        for a in td_alphas:
            V = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
            td_rms[a][0] += rms_error(V)
            for ep_idx, (states, _) in enumerate(episodes, start=1):
                for t in range(len(states) - 1):
                    s, s_next = states[t], states[t + 1]
                    r = 1.0 if s_next == 6 else 0.0
                    V[s] += a * (r + V[s_next] - V[s])
                td_rms[a][ep_idx] += rms_error(V)

        for a in mc_alphas:
            V = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
            mc_rms[a][0] += rms_error(V)
            for ep_idx, (states, G) in enumerate(episodes, start=1):
                for s in states[:-1]:
                    V[s] += a * (G - V[s])
                mc_rms[a][ep_idx] += rms_error(V)

    for a in td_alphas:
        td_rms[a] /= n_runs
    for a in mc_alphas:
        mc_rms[a] /= n_runs

    return td_rms, mc_rms


def batch_td_vs_mc(n_runs: int = 100, n_episodes: int = 100, seed: int = 99):
    """
    Figure 6.2: Batch TD(0) vs. Batch MC over 100 episodes (100-run average).
    Solves the exact batch fixed points:
      - Batch MC: sample mean of observed returns per visited state
      - Batch TD: certainty-equivalence MLE linear system (I - P_hat) V = r_hat
    """
    rng = random.Random(seed)
    rms_batch_td = np.zeros(n_episodes, dtype=np.float64)
    rms_batch_mc = np.zeros(n_episodes, dtype=np.float64)

    for _ in range(n_runs):
        trans_counts = np.zeros((5, 5), dtype=np.float64)
        reward_sums = np.zeros(5, dtype=np.float64)
        visit_counts = np.zeros(5, dtype=np.float64)
        return_sums = np.zeros(5, dtype=np.float64)

        for ep in range(n_episodes):
            states, G = generate_episode(rng)
            for t in range(len(states) - 1):
                s = states[t] - 1  # 0..4 for A..E
                s_next = states[t + 1]
                visit_counts[s] += 1.0
                return_sums[s] += G
                if 1 <= s_next <= 5:
                    trans_counts[s, s_next - 1] += 1.0
                elif s_next == 6:
                    reward_sums[s] += 1.0

            # Batch MC exact fixed point (unvisited states stay at 0.5)
            v_mc = np.full(5, 0.5, dtype=np.float64)
            visited = visit_counts > 0
            v_mc[visited] = return_sums[visited] / visit_counts[visited]

            # Batch TD exact fixed point: (I - P_hat) V = r_hat on visited states
            v_td = np.full(5, 0.5, dtype=np.float64)
            idx = np.flatnonzero(visited)
            if idx.size > 0:
                P_hat = trans_counts[np.ix_(idx, idx)] / visit_counts[idx, None]
                r_hat = reward_sums[idx] / visit_counts[idx]
                v_td[idx] = np.linalg.solve(np.eye(idx.size) - P_hat, r_hat)

            rms_batch_td[ep] += np.sqrt(np.mean((v_td - TRUE_VALUES) ** 2))
            rms_batch_mc[ep] += np.sqrt(np.mean((v_mc - TRUE_VALUES) ** 2))

    return rms_batch_td / n_runs, rms_batch_mc / n_runs


def main():
    snaps = td0_snapshots(alpha=0.1)
    td_rms, mc_rms = empirical_rms_comparison(n_runs=100, n_episodes=100)
    batch_td, batch_mc = batch_td_vs_mc(n_runs=100, n_episodes=100)

    print("=== Example 6.2: TD(0) Value Estimates (alpha=0.1) ===")
    print("True Values :", np.round(TRUE_VALUES, 3))
    print("Episode 100 :", np.round(snaps[100], 3))

    print("\n=== Final RMS Error @ Episode 100 (100-Run Average) ===")
    print(f"Online TD(0) (alpha=0.05): {td_rms[0.05][-1]:.4f} | (alpha=0.10): {td_rms[0.10][-1]:.4f}")
    print(f"Online MC    (alpha=0.01): {mc_rms[0.01][-1]:.4f} | (alpha=0.02): {mc_rms[0.02][-1]:.4f}")
    print(f"Batch TD(0)  (Fig. 6.2)  : {batch_td[-1]:.4f} | Batch MC: {batch_mc[-1]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    x_states = np.arange(5)

    # Panel 1: Example 6.2 Value Estimates
    axes[0].plot(x_states, TRUE_VALUES, "k--o", label="True Values", linewidth=2)
    for ep, color in [(0, "#94a3b8"), (1, "#f59e0b"), (10, "#16a34a"), (100, "#2563eb")]:
        axes[0].plot(x_states, snaps[ep], "-o", label=f"Episode {ep}", color=color, linewidth=1.8)
    axes[0].set_title(r"Example 6.2: TD(0) Estimates ($\alpha=0.1$)")
    axes[0].set_xticks(x_states)
    axes[0].set_xticklabels(STATE_LABELS)
    axes[0].set_ylabel("Estimated Value $V(s)$")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Empirical RMS Error across step sizes
    eps = np.arange(101)
    for a, ls in [(0.05, "-"), (0.10, "--"), (0.15, ":")]:
        axes[1].plot(eps, td_rms[a], color="#2563eb", linestyle=ls, linewidth=1.8, label=f"TD α={a}")
    for a, ls in [(0.01, "-"), (0.02, "--"), (0.03, "-."), (0.04, ":")]:
        axes[1].plot(eps, mc_rms[a], color="#dc2626", linestyle=ls, linewidth=1.6, label=f"MC α={a}")
    axes[1].set_title("Example 6.2: Empirical RMS Error (100 Runs)")
    axes[1].set_xlabel("Walks / Episodes")
    axes[1].set_ylabel("RMS Error Averaged Over States")
    axes[1].set_ylim(0, 0.25)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5, ncol=2)

    # Panel 3: Figure 6.2 Batch TD vs Batch MC
    eps_batch = np.arange(1, 101)
    axes[2].plot(eps_batch, batch_td, color="#2563eb", linewidth=2.2, label="Batch TD(0)")
    axes[2].plot(eps_batch, batch_mc, color="#dc2626", linewidth=2.2, linestyle="--", label="Batch MC")
    axes[2].set_title("Figure 6.2: Batch TD(0) vs. Batch MC")
    axes[2].set_xlabel("Walks / Episodes")
    axes[2].set_ylabel("RMS Error (100 Runs)")
    axes[2].set_ylim(0, 0.25)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=9)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch06_random_walk.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
