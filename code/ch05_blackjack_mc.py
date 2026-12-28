"""
Chapter 5 — Blackjack: First-Visit MC Prediction & Monte Carlo ES
Sutton & Barto Figures 5.1 & 5.2
Outputs: assets/images/ch05_blackjack.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

DECK = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
DEALER_LABELS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]


def draw_card(rng: random.Random) -> int:
    return DECK[rng.randrange(13)]


def play_dealer(dealer_showing: int, rng: random.Random) -> int:
    """Dealer hits on < 17 and sticks on >= 17 (with usable ace handling)."""
    c2 = draw_card(rng)
    d_sum = (11 if dealer_showing == 1 else dealer_showing) + (11 if c2 == 1 else c2)
    usable = (dealer_showing == 1) or (c2 == 1)
    if d_sum > 21:
        d_sum -= 10  # Two aces -> 12 with 1 usable ace

    while d_sum < 17:
        c = draw_card(rng)
        if c == 1:
            if d_sum + 11 <= 21:
                d_sum += 11
                usable = True
            else:
                d_sum += 1
        else:
            d_sum += c
        if d_sum > 21 and usable:
            d_sum -= 10
            usable = False
    return d_sum


def first_visit_mc_prediction(n_episodes: int = 500_000, seed: int = 42):
    """
    Figure 5.1: First-Visit MC Prediction for the fixed policy
    (Stick on 20 or 21, Hit otherwise).
    Returns V snapshots at 10,000 and n_episodes with shape (2, 10, 10):
      [usable_ace (0/1), player_sum - 12 (0..9), dealer_showing - 1 (0..9)]
    """
    rng = random.Random(seed)
    V = np.zeros((2, 10, 10), dtype=np.float64)
    N = np.zeros((2, 10, 10), dtype=np.int64)
    V_10k = None

    for ep in range(1, n_episodes + 1):
        dealer = draw_card(rng)
        c1, c2 = draw_card(rng), draw_card(rng)
        p_sum = (11 if c1 == 1 else c1) + (11 if c2 == 1 else c2)
        usable = 1 if (c1 == 1 or c2 == 1) else 0
        if p_sum > 21:
            p_sum -= 10

        # Auto-hit while player sum < 12 (cannot bust)
        while p_sum < 12:
            c = draw_card(rng)
            if c == 1 and p_sum + 11 <= 21:
                p_sum += 11
                usable = 1
            else:
                p_sum += c

        trajectory = []
        busted = False
        while True:
            trajectory.append((usable, p_sum - 12, dealer - 1))
            if p_sum >= 20:  # Stick
                break
            c = draw_card(rng)
            if c == 1 and p_sum + 11 <= 21:
                p_sum += 11
                usable = 1
            else:
                p_sum += c
            if p_sum > 21 and usable == 1:
                p_sum -= 10
                usable = 0
            if p_sum > 21:
                busted = True
                break

        if busted:
            G = -1.0
        else:
            d_sum = play_dealer(dealer, rng)
            if d_sum > 21 or p_sum > d_sum:
                G = 1.0
            elif p_sum < d_sum:
                G = -1.0
            else:
                G = 0.0

        visited = set()
        for state in trajectory:
            if state not in visited:
                visited.add(state)
                N[state] += 1
                V[state] += (G - V[state]) / N[state]

        if ep == 10_000:
            V_10k = V.copy()

    return V_10k, V


def monte_carlo_es(n_episodes: int = 500_000, seed: int = 123):
    """
    Figure 5.2: Monte Carlo Exploring Starts (MC-ES).
    Actions: 0 = Stick, 1 = Hit.
    """
    rng = random.Random(seed)
    Q = np.zeros((2, 10, 10, 2), dtype=np.float64)
    N = np.zeros((2, 10, 10, 2), dtype=np.int64)

    # Initial policy: Stick (0) on 20 or 21, Hit (1) otherwise
    pi = np.ones((2, 10, 10), dtype=np.int8)
    pi[:, 8:, :] = 0

    for _ in range(n_episodes):
        # Exploring starts: uniform random initial state and initial action
        usable = rng.randrange(2)
        p_sum = 12 + rng.randrange(10)
        dealer = 1 + rng.randrange(10)
        action = rng.randrange(2)

        trajectory = []
        busted = False
        first_step = True

        while True:
            s_idx = (usable, p_sum - 12, dealer - 1)
            if not first_step:
                action = int(pi[s_idx])
            first_step = False

            trajectory.append((s_idx[0], s_idx[1], s_idx[2], action))
            if action == 0:  # Stick
                break

            c = draw_card(rng)
            if c == 1 and p_sum + 11 <= 21:
                p_sum += 11
                usable = 1
            else:
                p_sum += c
            if p_sum > 21 and usable == 1:
                p_sum -= 10
                usable = 0
            if p_sum > 21:
                busted = True
                break

        if busted:
            G = -1.0
        else:
            d_sum = play_dealer(dealer, rng)
            if d_sum > 21 or p_sum > d_sum:
                G = 1.0
            elif p_sum < d_sum:
                G = -1.0
            else:
                G = 0.0

        visited = set()
        for sa in trajectory:
            if sa not in visited:
                visited.add(sa)
                N[sa] += 1
                Q[sa] += (G - Q[sa]) / N[sa]
                u, ps, d, _ = sa
                pi[u, ps, d] = 1 if Q[u, ps, d, 1] > Q[u, ps, d, 0] else 0

    V_star = np.max(Q, axis=3)
    return V_star, pi


def main():
    print("Running First-Visit MC Prediction (500,000 episodes)...")
    V_10k, V_500k = first_visit_mc_prediction(n_episodes=500_000)

    print("Running Monte Carlo Exploring Starts (500,000 episodes)...")
    V_star, pi_star = monte_carlo_es(n_episodes=500_000)

    print("\n=== Blackjack MC Summary ===")
    print(f"Fig. 5.1 V_pi(Sum=13, Dealer=2, Usable Ace)  @ 500k: {V_500k[1, 1, 1]:+.4f}")
    print(f"Fig. 5.1 V_pi(Sum=20, Dealer=10, No Ace)     @ 500k: {V_500k[0, 8, 9]:+.4f}")
    print(f"Fig. 5.2 Mean Optimal Value v*(Usable Ace)        : {np.mean(V_star[1]):+.4f}")
    print(f"Fig. 5.2 Mean Optimal Value v*(No Usable Ace)     : {np.mean(V_star[0]):+.4f}")

    # 2x4 Figure: Row 0 = Usable Ace, Row 1 = No Usable Ace
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
    policy_cmap = ListedColormap(["#86efac", "#93c5fd"])  # 0=Stick (green), 1=Hit (blue)
    row_titles = ["Usable Ace", "No Usable Ace"]

    for row, u_idx in enumerate((1, 0)):
        # Col 0: Fig 5.1 (10k)
        im0 = axes[row, 0].imshow(V_10k[u_idx], origin="lower", cmap="RdBu", vmin=-1, vmax=1)
        axes[row, 0].set_title(f"{row_titles[row]}: $v_\\pi$ (10k eps)")

        # Col 1: Fig 5.1 (500k)
        im1 = axes[row, 1].imshow(V_500k[u_idx], origin="lower", cmap="RdBu", vmin=-1, vmax=1)
        axes[row, 1].set_title(f"{row_titles[row]}: $v_\\pi$ (500k eps)")

        # Col 2: Fig 5.2 Optimal Policy pi_*
        axes[row, 2].imshow(pi_star[u_idx], origin="lower", cmap=policy_cmap, vmin=0, vmax=1)
        axes[row, 2].set_title(f"{row_titles[row]}: Optimal $\\pi_*$ (H/S)")
        for r in range(10):
            for c in range(10):
                lbl = "H" if pi_star[u_idx, r, c] == 1 else "S"
                axes[row, 2].text(c, r, lbl, ha="center", va="center", fontsize=8, fontweight="bold")

        # Col 3: Fig 5.2 Optimal Value v_*
        im3 = axes[row, 3].imshow(V_star[u_idx], origin="lower", cmap="RdBu", vmin=-1, vmax=1)
        axes[row, 3].set_title(f"{row_titles[row]}: Optimal $v_*$")

        for col in range(4):
            ax = axes[row, col]
            ax.set_xticks(range(10))
            ax.set_xticklabels(DEALER_LABELS, fontsize=8)
            ax.set_yticks(range(10))
            ax.set_yticklabels(range(12, 22), fontsize=8)
            if row == 1:
                ax.set_xlabel("Dealer Showing")
            if col == 0:
                ax.set_ylabel("Player Sum")

    fig.colorbar(im3, ax=axes[:, 3], fraction=0.046, pad=0.04, label="State Value")
    fig.suptitle("Chapter 5: Blackjack First-Visit MC Prediction (Fig. 5.1) & MC-ES Control (Fig. 5.2)", fontsize=13, fontweight="bold")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch05_blackjack.png"
    plt.tight_layout(rect=[0, 0, 0.96, 0.95])
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
