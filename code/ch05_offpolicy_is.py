"""
Chapter 5 — Off-Policy Monte Carlo: Ordinary vs. Weighted Importance Sampling
Sutton & Barto Figure 5.3 (Blackjack) & Figure 5.4 (Infinite Variance MDP)
Outputs: assets/images/ch05_importance_sampling.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

DECK = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
TRUE_BJ_VALUE = -0.27726  # True v_pi(Player=13, Dealer=2, Usable Ace=True)


def draw_card(rng: random.Random) -> int:
    return DECK[rng.randrange(13)]


def play_dealer_from_two(rng: random.Random) -> int:
    """Dealer starts showing a 2 and draws until sum >= 17."""
    c2 = draw_card(rng)
    d_sum = 2 + (11 if c2 == 1 else c2)
    usable = (c2 == 1)

    while d_sum < 17:
        c = draw_card(rng)
        if c == 1 and d_sum + 11 <= 21:
            d_sum += 11
            usable = True
        else:
            d_sum += c
        if d_sum > 21 and usable:
            d_sum -= 10
            usable = False
    return d_sum


def run_figure_5_3(n_runs: int = 100, n_episodes: int = 10_000, seed: int = 42):
    """
    Figure 5.3: Ordinary vs. Weighted IS MSE on Blackjack state (13, 2, True).
    Target pi: Stick on 20/21, Hit otherwise.
    Behavior b: Equiprobable random (50% Stick, 50% Hit).
    """
    rng = random.Random(seed)
    mse_ord = np.zeros(n_episodes, dtype=np.float64)
    mse_wtd = np.zeros(n_episodes, dtype=np.float64)

    for _ in range(n_runs):
        sum_rho_g = 0.0
        sum_rho = 0.0

        for ep in range(n_episodes):
            p_sum = 13
            usable = True
            rho = 1.0
            busted = False

            while True:
                b_action = rng.randrange(2)          # 0 = Stick, 1 = Hit
                pi_action = 0 if p_sum >= 20 else 1

                if b_action != pi_action:
                    rho = 0.0
                    break
                rho *= 2.0  # pi(a|s) / b(a|s) = 1.0 / 0.5 = 2.0

                if b_action == 0:
                    break

                c = draw_card(rng)
                if c == 1 and p_sum + 11 <= 21:
                    p_sum += 11
                    usable = True
                else:
                    p_sum += c
                if p_sum > 21 and usable:
                    p_sum -= 10
                    usable = False
                if p_sum > 21:
                    busted = True
                    break

            if rho > 0.0:
                if busted:
                    G = -1.0
                else:
                    d_sum = play_dealer_from_two(rng)
                    if d_sum > 21 or p_sum > d_sum:
                        G = 1.0
                    elif p_sum < d_sum:
                        G = -1.0
                    else:
                        G = 0.0
                sum_rho_g += rho * G
                sum_rho += rho

            est_ord = sum_rho_g / (ep + 1)
            est_wtd = (sum_rho_g / sum_rho) if sum_rho > 0.0 else 0.0

            mse_ord[ep] += (est_ord - TRUE_BJ_VALUE) ** 2
            mse_wtd[ep] += (est_wtd - TRUE_BJ_VALUE) ** 2

    mse_ord /= n_runs
    mse_wtd /= n_runs
    return mse_ord, mse_wtd


def run_figure_5_4(n_runs: int = 10, n_episodes: int = 100_000, seed: int = 7):
    """
    Figure 5.4: 10 runs of Ordinary IS on the 1-state infinite-variance MDP.
    Target pi(left) = 1, Behavior b(left) = 0.5.
    Choosing left loops back with prob 0.9, or terminates with R=+1 (prob 0.1).
    Vectorized across all episodes per run for fast execution.
    """
    rng = np.random.default_rng(seed)
    episodes = np.arange(1, n_episodes + 1, dtype=np.float64)
    all_runs = np.zeros((n_runs, n_episodes), dtype=np.float64)
    max_rho_seen = 0.0

    for r in range(n_runs):
        active = np.ones(n_episodes, dtype=bool)
        rho = np.ones(n_episodes, dtype=np.float64)
        G = np.zeros(n_episodes, dtype=np.float64)

        while np.any(active):
            idx = np.flatnonzero(active)
            # Behavior policy: 50% right (0), 50% left (1)
            go_left = rng.random(idx.size) < 0.5

            right_idx = idx[~go_left]
            rho[right_idx] = 0.0
            active[right_idx] = False

            left_idx = idx[go_left]
            rho[left_idx] *= 2.0

            # 10% chance to terminate with R = +1, 90% chance to loop
            term = rng.random(left_idx.size) < 0.1
            term_idx = left_idx[term]
            G[term_idx] = 1.0
            active[term_idx] = False

        max_rho_seen = max(max_rho_seen, float(np.max(rho)))
        all_runs[r] = np.cumsum(rho * G) / episodes

    return all_runs, max_rho_seen


def main():
    print("Running Figure 5.3: Blackjack Off-Policy IS (100 runs x 10,000 episodes)...")
    mse_ord, mse_wtd = run_figure_5_3(n_runs=100, n_episodes=10_000)

    print("Running Figure 5.4: Infinite-Variance MDP (10 runs x 100,000 episodes)...")
    inf_runs, max_rho = run_figure_5_4(n_runs=10, n_episodes=100_000)

    print("\n=== Off-Policy Importance Sampling Summary ===")
    print(f"Fig. 5.3 Final MSE @ 10k eps — Ordinary IS: {mse_ord[-1]:.5f} | Weighted IS: {mse_wtd[-1]:.5f}")
    print(f"Fig. 5.4 Final Ordinary IS (10 runs @ 100k): min={inf_runs[:, -1].min():.3f}, max={inf_runs[:, -1].max():.3f}")
    print(f"Fig. 5.4 Max Importance Ratio Observed     : {max_rho:,.0f}")

    # 2-panel side-by-side plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Figure 5.3
    ep_bj = np.arange(1, len(mse_ord) + 1)
    axes[0].plot(ep_bj, mse_ord, label="Ordinary Importance Sampling", color="#16a34a", linewidth=1.8)
    axes[0].plot(ep_bj, mse_wtd, label="Weighted Importance Sampling", color="#dc2626", linewidth=2.0)
    axes[0].set_xscale("log")
    axes[0].set_ylim(0, 5.0)
    axes[0].set_title("Figure 5.3: Blackjack Off-Policy IS (State 13, Dealer 2, Usable Ace)")
    axes[0].set_xlabel("Episodes (log scale)")
    axes[0].set_ylabel("Mean Square Error (100 runs)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper right")

    # Right: Figure 5.4 (downsample to log-spaced indices for crisp rendering)
    log_idx = np.unique(np.geomspace(1, inf_runs.shape[1], 400).astype(int)) - 1
    ep_inf = log_idx + 1
    for r in range(inf_runs.shape[0]):
        axes[1].plot(ep_inf, inf_runs[r, log_idx], linewidth=1.3, alpha=0.85)
    axes[1].axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.6, label=r"True Value $v_\pi(s) = 1.0$")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 3.5)
    axes[1].set_title("Figure 5.4: Ordinary IS on 1-State Infinite-Variance MDP (10 Runs)")
    axes[1].set_xlabel("Episodes (log scale)")
    axes[1].set_ylabel("Monte Carlo Estimate of $v_\\pi(s)$")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="upper right")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch05_importance_sampling.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
