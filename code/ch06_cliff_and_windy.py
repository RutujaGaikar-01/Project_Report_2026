"""
Chapter 6 — Cliff Walking (SARSA vs. Q-Learning vs. Expected Sarsa) & Windy Gridworld
Sutton & Barto Examples 6.5 & 6.6
Outputs: assets/images/ch06_cliff_walking.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

# Cliff Walking Dimensions
ROWS, COLS = 4, 12
N_STATES = ROWS * COLS
START_S = 3 * COLS + 0
GOAL_S = 3 * COLS + 11
ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1)]  # Up, Down, Right, Left


def build_cliff_transitions():
    """Precompute (next_state, reward, done) for all 48 states x 4 actions."""
    next_s = np.zeros((N_STATES, 4), dtype=np.int32)
    rew = np.full((N_STATES, 4), -1.0, dtype=np.float64)
    done = np.zeros((N_STATES, 4), dtype=bool)

    for r in range(ROWS):
        for c in range(COLS):
            s = r * COLS + c
            for a, (dr, dc) in enumerate(ACTIONS):
                nr = max(0, min(ROWS - 1, r + dr))
                nc = max(0, min(COLS - 1, c + dc))
                if nr == 3 and 1 <= nc <= 10:  # Fell off cliff
                    next_s[s, a] = START_S
                    rew[s, a] = -100.0
                    done[s, a] = False
                else:
                    ns = nr * COLS + nc
                    next_s[s, a] = ns
                    rew[s, a] = -1.0
                    done[s, a] = (ns == GOAL_S)
    return next_s, rew, done


def choose_eps_greedy(q_row: np.ndarray, eps: float, rng: random.Random) -> int:
    if rng.random() < eps:
        return rng.randrange(4)
    max_q = float(np.max(q_row))
    best = [i for i in range(4) if abs(q_row[i] - max_q) < 1e-9]
    return best[rng.randrange(len(best))]


def expected_q_value(q_row: np.ndarray, eps: float) -> float:
    max_q = float(np.max(q_row))
    best_mask = np.abs(q_row - max_q) < 1e-9
    n_best = int(np.sum(best_mask))
    probs = np.full(4, eps / 4.0)
    probs[best_mask] += (1.0 - eps) / n_best
    return float(np.dot(probs, q_row))


def run_cliff_walking(n_runs: int = 500, n_episodes: int = 500, alpha: float = 0.5, eps: float = 0.1, seed: int = 42):
    """Run SARSA, Q-Learning, and Expected Sarsa on Cliff Walking."""
    next_s, rew, done_tbl = build_cliff_transitions()
    rng = random.Random(seed)

    algos = ("sarsa", "q_learning", "expected_sarsa")
    rewards_avg = {k: np.zeros(n_episodes, dtype=np.float64) for k in algos}
    visit_maps = {k: np.zeros((ROWS, COLS), dtype=np.float64) for k in ("sarsa", "q_learning")}

    for _ in range(n_runs):
        for algo in algos:
            Q = np.zeros((N_STATES, 4), dtype=np.float64)
            for ep in range(n_episodes):
                s = START_S
                a = choose_eps_greedy(Q[s], eps, rng)
                ep_ret = 0.0
                steps = 0

                while steps < 500:
                    if ep >= n_episodes - 50 and algo in visit_maps:
                        visit_maps[algo][s // COLS, s % COLS] += 1.0

                    ns = int(next_s[s, a])
                    r = float(rew[s, a])
                    is_done = bool(done_tbl[s, a])
                    ep_ret += r
                    steps += 1

                    if is_done:
                        Q[s, a] += alpha * (r - Q[s, a])
                        break

                    if algo == "sarsa":
                        na = choose_eps_greedy(Q[ns], eps, rng)
                        Q[s, a] += alpha * (r + Q[ns, na] - Q[s, a])
                        s, a = ns, na
                    elif algo == "q_learning":
                        Q[s, a] += alpha * (r + float(np.max(Q[ns])) - Q[s, a])
                        s = ns
                        a = choose_eps_greedy(Q[s], eps, rng)
                    else:  # expected_sarsa
                        exp_q = expected_q_value(Q[ns], eps)
                        Q[s, a] += alpha * (r + exp_q - Q[s, a])
                        s = ns
                        a = choose_eps_greedy(Q[s], eps, rng)

                rewards_avg[algo][ep] += ep_ret

    for algo in algos:
        rewards_avg[algo] /= n_runs
    for k in visit_maps:
        visit_maps[k] /= (n_runs * 50)

    return rewards_avg, visit_maps


def quick_windy_gridworld_sarsa(n_episodes: int = 170, alpha: float = 0.5, eps: float = 0.1, seed: int = 7):
    """Companion check for Example 6.5 (10x7 Windy Gridworld, 4 actions)."""
    wind = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
    Q = np.zeros((7, 10, 4), dtype=np.float64)
    rng = random.Random(seed)
    total_steps = 0

    for _ in range(n_episodes):
        r, c = 3, 0
        a = choose_eps_greedy(Q[r, c], eps, rng)
        while (r, c) != (3, 7):
            dr, dc = ACTIONS[a]
            nr = max(0, min(6, r + dr - wind[c]))
            nc = max(0, min(9, c + dc))
            total_steps += 1
            if (nr, nc) == (3, 7):
                Q[r, c, a] += alpha * (-1.0 - Q[r, c, a])
                break
            na = choose_eps_greedy(Q[nr, nc], eps, rng)
            Q[r, c, a] += alpha * (-1.0 + Q[nr, nc, na] - Q[r, c, a])
            r, c, a = nr, nc, na

    # Measure greedy path length
    r, c, greedy_steps = 3, 0, 0
    while (r, c) != (3, 7) and greedy_steps < 50:
        a = int(np.argmax(Q[r, c]))
        dr, dc = ACTIONS[a]
        r = max(0, min(6, r + dr - wind[c]))
        c = max(0, min(9, c + dc))
        greedy_steps += 1
    return total_steps, greedy_steps


def smooth(x: np.ndarray, window: int = 10) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def main():
    print("Running Cliff Walking (500 runs x 500 episodes)...")
    rewards, visits = run_cliff_walking(n_runs=500, n_episodes=500)
    windy_steps, windy_greedy = quick_windy_gridworld_sarsa()

    print("\n=== Cliff Walking Online Return (Last 100 Episodes, 500-Run Avg) ===")
    print(f"SARSA          : {np.mean(rewards['sarsa'][-100:]):6.2f}")
    print(f"Q-Learning     : {np.mean(rewards['q_learning'][-100:]):6.2f}")
    print(f"Expected Sarsa : {np.mean(rewards['expected_sarsa'][-100:]):6.2f}")

    print("\n=== Windy Gridworld SARSA Check (Example 6.5) ===")
    print(f"170 episodes completed in {windy_steps:,} steps | Greedy path length = {windy_greedy} steps (optimal = 15)")

    # 3-panel figure: Online rewards + SARSA heatmap + Q-Learning heatmap
    fig = plt.figure(figsize=(14, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])

    ax_top = fig.add_subplot(gs[0, :])
    ep_x = np.arange(10, 501)
    ax_top.plot(ep_x, smooth(rewards["sarsa"]), label="SARSA (Safe Path)", color="#2563eb", linewidth=2.0)
    ax_top.plot(ep_x, smooth(rewards["q_learning"]), label="Q-Learning (Optimal Edge)", color="#dc2626", linewidth=2.0)
    ax_top.plot(ep_x, smooth(rewards["expected_sarsa"]), label="Expected Sarsa", color="#16a34a", linewidth=2.0)
    ax_top.set_title("Example 6.6: Cliff Walking Online Performance (500-Run Average, α=0.5, ε=0.1)")
    ax_top.set_xlabel("Episodes")
    ax_top.set_ylabel("Sum of Rewards per Episode")
    ax_top.set_ylim(-100, -10)
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(loc="lower right")

    for col, (key, title, cmap) in enumerate([
        ("sarsa", "SARSA State Visitation Heatmap (Safe Upper Route)", "Blues"),
        ("q_learning", "Q-Learning State Visitation Heatmap (Optimal Cliff Edge)", "Reds"),
    ]):
        ax = fig.add_subplot(gs[1, col])
        hm = visits[key].copy()
        hm[3, 1:11] = np.nan  # Mask cliff cells
        im = ax.imshow(hm, cmap=cmap, vmin=0, vmax=1.2)
        ax.set_title(title)
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
        ax.text(0, 3, "S", ha="center", va="center", fontweight="bold", color="black")
        ax.text(11, 3, "G", ha="center", va="center", fontweight="bold", color="black")
        for c in range(1, 11):
            ax.add_patch(plt.Rectangle((c - 0.5, 2.5), 1, 1, facecolor="#1e293b", edgecolor="white"))
        ax.text(5.5, 3, "THE CLIFF (−100)", ha="center", va="center", color="#fca5a5", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03, label="Visits / Ep")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch06_cliff_walking.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()

