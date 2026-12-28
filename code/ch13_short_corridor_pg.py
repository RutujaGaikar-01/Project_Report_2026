"""
Chapter 13 — Short Corridor with Switched Actions: REINFORCE & REINFORCE with Baseline
Sutton & Barto Example 13.1 (Figures 13.1 & 13.2)
Outputs: assets/images/ch13_short_corridor.png
"""

import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt

OPT_P = 2.0 - math.sqrt(2.0)  # ~0.5858
OPT_V = (2.0 * OPT_P - 4.0) / (OPT_P * (1.0 - OPT_P))  # ~ -11.6569

N_RUNS = 100
N_EPISODES = 1000
MAX_STEPS = 1000
EPS_FLOOR = 0.05  # Keeps policy epsilon-soft so episodes always terminate


def exact_value(p: np.ndarray) -> np.ndarray:
    """Analytical start-state value v_pi(s_0) for the 3-state switched corridor."""
    return (2.0 * p - 4.0) / (p * (1.0 - p))


def softmax_prob_right(theta_r: float, theta_l: float) -> float:
    """Compute pi(Right | theta) with epsilon-soft clipping in [0.05, 0.95]."""
    diff = max(-20.0, min(20.0, theta_r - theta_l))
    p = 1.0 / (1.0 + math.exp(-diff))
    if p < EPS_FLOOR:
        return EPS_FLOOR
    if p > 1.0 - EPS_FLOOR:
        return 1.0 - EPS_FLOOR
    return p


def run_short_corridor(
    alpha_theta: float,
    alpha_w: float = 0.0,
    use_baseline: bool = False,
    n_runs: int = N_RUNS,
    n_episodes: int = N_EPISODES,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Run REINFORCE (or REINFORCE with constant state-value baseline w) on the Short Corridor.
    Uses Sutton & Barto's 2D preference parameterization:
      x(s, Right) = [1, 0], x(s, Left) = [0, 1], initial theta = [-1.47, 1.47] -> p(Right) ~ 0.05.
    Returns (mean_returns_per_episode, final_mean_p_right).
    """
    rng = random.Random(seed)
    returns_sum = np.zeros(n_episodes, dtype=np.float64)
    final_p_sum = 0.0

    for _ in range(n_runs):
        theta_r, theta_l = -1.47, 1.47
        w = 0.0

        for ep in range(n_episodes):
            # 1. Generate an episode
            s = 0
            actions = []
            for _ in range(MAX_STEPS):
                p_right = softmax_prob_right(theta_r, theta_l)
                a_right = 1 if rng.random() < p_right else 0
                actions.append(a_right)

                if s == 0:
                    s = 1 if a_right else 0
                elif s == 1:
                    s = 0 if a_right else 2  # Actions reversed in S1
                else:  # s == 2
                    s = 3 if a_right else 1

                if s == 3:
                    break

            T = len(actions)
            returns_sum[ep] += -float(T)

            # 2. Episodic policy gradient updates (gamma = 1, R_t = -1)
            for t, a_right in enumerate(actions):
                G = -float(T - t)
                p_right = softmax_prob_right(theta_r, theta_l)

                if use_baseline:
                    delta = G - w
                    w += alpha_w * delta
                else:
                    delta = G

                # grad_theta ln pi(a | theta) = x(s, a) - E_pi[x(s, .)]
                grad_r = (1.0 - p_right) if a_right else -p_right
                grad_l = -grad_r

                theta_r += alpha_theta * delta * grad_r
                theta_l += alpha_theta * delta * grad_l

        final_p_sum += softmax_prob_right(theta_r, theta_l)

    return returns_sum / n_runs, final_p_sum / n_runs


def main():
    print(f"Running Chapter 13 Short Corridor Experiments ({N_RUNS} runs x {N_EPISODES} episodes)...")

    # Figure 13.1: REINFORCE across three step sizes
    reinf_configs = [
        (r"REINFORCE ($\alpha = 2^{-12}$)", 2 ** -12, "#2563eb"),
        (r"REINFORCE ($\alpha = 2^{-13}$)", 2 ** -13, "#dc2626"),
        (r"REINFORCE ($\alpha = 2^{-14}$)", 2 ** -14, "#16a34a"),
    ]
    reinf_results = {}
    for label, alpha, _ in reinf_configs:
        rets, p_final = run_short_corridor(alpha_theta=alpha, use_baseline=False, seed=42)
        reinf_results[label] = (rets, p_final)

    # Figure 13.2: REINFORCE with Baseline
    base_rets, base_p_final = run_short_corridor(
        alpha_theta=2 ** -9, alpha_w=2 ** -6, use_baseline=True, seed=42
    )

    print("\n=== Chapter 13 Short Corridor Summary (100-Run Average) ===")
    print(f"Analytical Optimum : p*(Right) = {OPT_P:.4f} | v*(s_0) = {OPT_V:.2f}\n")
    for label, _, _ in reinf_configs:
        rets, p_fin = reinf_results[label]
        print(f"  {label:32s} -> Final 100-Ep Avg G0 = {np.mean(rets[-100:]):6.2f} | Final p(R) = {p_fin:.3f}")
    print(f"  {'REINFORCE + Baseline (2^-9, 2^-6)':32s} -> Final 100-Ep Avg G0 = {np.mean(base_rets[-100:]):6.2f} | Final p(R) = {base_p_final:.3f}")

    # 3-Panel Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    eps = np.arange(1, N_EPISODES + 1)

    # Panel 1: Exact Analytical Value Curve (Example 13.1)
    p_grid = np.linspace(0.05, 0.95, 300)
    axes[0].plot(p_grid, exact_value(p_grid), color="#0f172a", linewidth=2.2, label=r"$v_\pi(s_0) = \frac{2p - 4}{p(1-p)}$")
    axes[0].scatter([OPT_P], [OPT_V], color="#f59e0b", edgecolor="#0f172a", s=90, zorder=5,
                    label=f"Optimum: p*={OPT_P:.2f}, v*={OPT_V:.2f}")
    axes[0].axvline(OPT_P, color="#f59e0b", linestyle=":", linewidth=1.4)
    axes[0].set_title("Example 13.1: Exact Value vs. p(Right)")
    axes[0].set_xlabel("Probability of Right Action, p(Right)")
    axes[0].set_ylabel(r"Value of Start State $v_\pi(s_0)$")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(-90, -5)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower center", fontsize=8.5)

    # Panel 2: Figure 13.1 (REINFORCE step-size comparison)
    for label, _, color in reinf_configs:
        axes[1].plot(eps, reinf_results[label][0], label=label, color=color, linewidth=1.8)
    axes[1].axhline(OPT_V, color="#0f172a", linestyle="--", linewidth=1.4, label=r"$v_{\pi^*}(s_0) \approx -11.66$")
    axes[1].set_title(f"Figure 13.1: REINFORCE ({N_RUNS}-Run Avg)")
    axes[1].set_xlabel("Episodes")
    axes[1].set_ylabel(r"Total Reward on Episode ($G_0$)")
    axes[1].set_ylim(-90, -8)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)

    # Panel 3: Figure 13.2 (REINFORCE vs. REINFORCE with Baseline)
    best_reinf_lbl = r"REINFORCE ($\alpha = 2^{-13}$)"
    axes[2].plot(eps, reinf_results[best_reinf_lbl][0], label=best_reinf_lbl, color="#dc2626", linewidth=1.9)
    axes[2].plot(eps, base_rets, label=r"REINFORCE + Baseline ($\alpha_\theta=2^{-9}, \alpha_w=2^{-6}$)",
                 color="#16a34a", linewidth=2.2)
    axes[2].axhline(OPT_V, color="#0f172a", linestyle="--", linewidth=1.4, label=r"$v_{\pi^*}(s_0) \approx -11.66$")
    axes[2].set_title(f"Figure 13.2: REINFORCE vs. Baseline ({N_RUNS}-Run Avg)")
    axes[2].set_xlabel("Episodes")
    axes[2].set_ylabel(r"Total Reward on Episode ($G_0$)")
    axes[2].set_ylim(-90, -8)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right", fontsize=8)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch13_short_corridor.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
