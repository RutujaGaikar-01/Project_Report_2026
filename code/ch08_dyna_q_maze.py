"""
Chapter 8 — Dyna-Q & Dyna-Q+ on Static, Blocking, and Shortcut Mazes
Sutton & Barto Figures 8.2, 8.4 & 8.5
Outputs: assets/images/ch08_dyna_maze.png
"""

import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt

ROWS, COLS = 6, 9
N_STATES = ROWS * COLS
ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1)]  # Up, Down, Right, Left

GAMMA = 0.95
EPSILON = 0.1


def to_idx(r: int, c: int) -> int:
    return r * COLS + c


def build_maze_transitions(walls: set[tuple[int, int]], goal: tuple[int, int]):
    """Precompute deterministic (next_state, reward, done) tables for a 6x9 maze."""
    goal_s = to_idx(*goal)
    next_s = np.zeros((N_STATES, 4), dtype=np.int32)
    rew = np.zeros((N_STATES, 4), dtype=np.float64)
    done = np.zeros((N_STATES, 4), dtype=bool)

    for r in range(ROWS):
        for c in range(COLS):
            s = to_idx(r, c)
            for a, (dr, dc) in enumerate(ACTIONS):
                nr = max(0, min(ROWS - 1, r + dr))
                nc = max(0, min(COLS - 1, c + dc))
                if (nr, nc) in walls:
                    nr, nc = r, c
                ns = to_idx(nr, nc)
                next_s[s, a] = ns
                if ns == goal_s:
                    rew[s, a] = 1.0
                    done[s, a] = True
    return next_s, rew, done


def choose_eps_greedy(q_row: np.ndarray, rng: random.Random, eps: float = EPSILON) -> int:
    if rng.random() < eps:
        return rng.randrange(4)
    max_q = float(np.max(q_row))
    best = [i for i in range(4) if abs(q_row[i] - max_q) < 1e-9]
    return best[rng.randrange(len(best))]


def run_figure_8_2(n_list=(0, 5, 50), n_runs: int = 20, n_episodes: int = 50, alpha: float = 0.1, seed: int = 42):
    """Figure 8.2: Steps per episode for Dyna-Q with n = 0, 5, 50 on the 6x9 Dyna Maze."""
    walls = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
    start_s = to_idx(2, 0)
    next_s_tbl, rew_tbl, done_tbl = build_maze_transitions(walls, goal=(0, 8))

    rng = random.Random(seed)
    steps_avg = {n: np.zeros(n_episodes, dtype=np.float64) for n in n_list}

    for n in n_list:
        for _ in range(n_runs):
            Q = np.zeros((N_STATES, 4), dtype=np.float64)
            model = {}
            model_keys = []

            for ep in range(n_episodes):
                s = start_s
                steps = 0
                while steps < 2000:
                    a = choose_eps_greedy(Q[s], rng)
                    ns = int(next_s_tbl[s, a])
                    r = float(rew_tbl[s, a])
                    is_done = bool(done_tbl[s, a])
                    steps += 1

                    # Direct Q-learning update
                    max_next = 0.0 if is_done else float(np.max(Q[ns]))
                    Q[s, a] += alpha * (r + GAMMA * max_next - Q[s, a])

                    # Model learning
                    if (s, a) not in model:
                        model_keys.append((s, a))
                    model[(s, a)] = (ns, r, is_done)

                    # n planning updates
                    m_len = len(model_keys)
                    for _ in range(n):
                        ps, pa = model_keys[rng.randrange(m_len)]
                        pns, pr, pdone = model[(ps, pa)]
                        p_max_next = 0.0 if pdone else float(np.max(Q[pns]))
                        Q[ps, pa] += alpha * (pr + GAMMA * p_max_next - Q[ps, pa])

                    s = ns
                    if is_done:
                        break

                steps_avg[n][ep] += steps

        steps_avg[n] /= n_runs

    return steps_avg


def run_changing_maze(
    walls_before: set[tuple[int, int]],
    walls_after: set[tuple[int, int]],
    shift_step: int,
    total_steps: int,
    n_plan: int,
    kappa: float,
    n_runs: int = 12,
    alpha: float = 1.0,
    seed: int = 7,
):
    """
    Figures 8.4 (Blocking Maze) & 8.5 (Shortcut Maze):
    Compare Dyna-Q vs. Dyna-Q+ cumulative reward over total_steps.
    """
    start_s = to_idx(5, 3)
    goal = (0, 8)
    tbl_before = build_maze_transitions(walls_before, goal)
    tbl_after = build_maze_transitions(walls_after, goal)

    rng = random.Random(seed)
    cum_rewards = {
        "dyna_q": np.zeros(total_steps, dtype=np.float64),
        "dyna_q_plus": np.zeros(total_steps, dtype=np.float64),
    }

    for algo in ("dyna_q", "dyna_q_plus"):
        is_plus = (algo == "dyna_q_plus")

        for _ in range(n_runs):
            Q = np.zeros((N_STATES, 4), dtype=np.float64)
            model = {}
            model_keys = []
            last_visit = np.zeros((N_STATES, 4), dtype=np.int32)

            s = start_s
            cum_r = 0.0

            for step in range(1, total_steps + 1):
                next_s_tbl, rew_tbl, done_tbl = tbl_before if step < shift_step else tbl_after

                a = choose_eps_greedy(Q[s], rng)
                ns = int(next_s_tbl[s, a])
                r = float(rew_tbl[s, a])
                is_done = bool(done_tbl[s, a])

                cum_r += r
                cum_rewards[algo][step - 1] += cum_r

                # Direct RL update
                max_next = 0.0 if is_done else float(np.max(Q[ns]))
                Q[s, a] += alpha * (r + GAMMA * max_next - Q[s, a])

                # Model update (Dyna-Q+ also registers untried actions from visited states)
                if (s, a) not in model:
                    model_keys.append((s, a))
                    if is_plus:
                        for oa in range(4):
                            if (s, oa) not in model:
                                model[(s, oa)] = (s, 0.0, False)
                                model_keys.append((s, oa))
                model[(s, a)] = (ns, r, is_done)
                last_visit[s, a] = step

                # Planning updates
                m_len = len(model_keys)
                for _ in range(n_plan):
                    ps, pa = model_keys[rng.randrange(m_len)]
                    pns, pr, pdone = model[(ps, pa)]
                    if is_plus:
                        tau = step - int(last_visit[ps, pa])
                        pr += kappa * math.sqrt(max(0, tau))
                    p_max_next = 0.0 if pdone else float(np.max(Q[pns]))
                    Q[ps, pa] += alpha * (pr + GAMMA * p_max_next - Q[ps, pa])

                s = start_s if is_done else ns

        cum_rewards[algo] /= n_runs

    return cum_rewards


def main():
    print("Running Figure 8.2: Standard 6x9 Dyna Maze (n = 0, 5, 50)...")
    fig82 = run_figure_8_2(n_list=(0, 5, 50), n_runs=20, n_episodes=50)

    print("Running Figure 8.4: Blocking Maze (Dyna-Q vs. Dyna-Q+, shift @ 1,000)...")
    blocking_before = {(3, c) for c in range(0, 8)}
    blocking_after = {(3, c) for c in range(1, 9)}
    fig84 = run_changing_maze(
        blocking_before, blocking_after, shift_step=1000, total_steps=3000,
        n_plan=10, kappa=1e-4, n_runs=12, seed=11
    )

    print("Running Figure 8.5: Shortcut Maze (Dyna-Q vs. Dyna-Q+, shift @ 3,000)...")
    shortcut_before = {(3, c) for c in range(1, 9)}
    shortcut_after = {(3, c) for c in range(1, 8)}
    fig85 = run_changing_maze(
        shortcut_before, shortcut_after, shift_step=3000, total_steps=6000,
        n_plan=50, kappa=1e-3, n_runs=10, seed=23
    )

    print("\n=== Chapter 8 Dyna-Q Summary ===")
    print(f"Fig. 8.2 Episode 2 Steps  — n=0: {fig82[0][1]:.1f} | n=5: {fig82[5][1]:.1f} | n=50: {fig82[50][1]:.1f}")
    print(f"Fig. 8.2 Episode 50 Steps — n=0: {fig82[0][-1]:.1f} | n=5: {fig82[5][-1]:.1f} | n=50: {fig82[50][-1]:.1f}")
    print(f"Fig. 8.4 Blocking Cum. R  — Dyna-Q: {fig84['dyna_q'][-1]:.1f} | Dyna-Q+: {fig84['dyna_q_plus'][-1]:.1f}")
    print(f"Fig. 8.5 Shortcut Cum. R  — Dyna-Q: {fig85['dyna_q'][-1]:.1f} | Dyna-Q+: {fig85['dyna_q_plus'][-1]:.1f}")

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))

    # Panel 1: Figure 8.2 (Episodes 2..50 as in Sutton & Barto)
    eps = np.arange(2, 51)
    axes[0].plot(eps, fig82[0][1:], label="n = 0 (Direct RL)", color="#dc2626", linewidth=2.0)
    axes[0].plot(eps, fig82[5][1:], label="n = 5 planning", color="#16a34a", linewidth=2.0)
    axes[0].plot(eps, fig82[50][1:], label="n = 50 planning", color="#2563eb", linewidth=2.2)
    axes[0].set_title("Figure 8.2: 6×9 Dyna Maze (Planning Steps n)")
    axes[0].set_xlabel("Episodes")
    axes[0].set_ylabel("Steps per Episode")
    axes[0].set_ylim(0, 600)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # Panel 2: Figure 8.4 Blocking Maze
    steps_b = np.arange(1, 3001)
    axes[1].plot(steps_b, fig84["dyna_q"], label="Dyna-Q", color="#dc2626", linewidth=2.0)
    axes[1].plot(steps_b, fig84["dyna_q_plus"], label=r"Dyna-Q+ ($\kappa=10^{-4}$)", color="#2563eb", linewidth=2.2)
    axes[1].axvline(1000, color="#64748b", linestyle="--", linewidth=1.3, label="Wall Shifts")
    axes[1].set_title("Figure 8.4: Blocking Maze (n = 10)")
    axes[1].set_xlabel("Time Steps")
    axes[1].set_ylabel("Cumulative Reward")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left")

    # Panel 3: Figure 8.5 Shortcut Maze
    steps_s = np.arange(1, 6001)
    axes[2].plot(steps_s, fig85["dyna_q"], label="Dyna-Q", color="#dc2626", linewidth=2.0)
    axes[2].plot(steps_s, fig85["dyna_q_plus"], label=r"Dyna-Q+ ($\kappa=10^{-3}$)", color="#16a34a", linewidth=2.2)
    axes[2].axvline(3000, color="#64748b", linestyle="--", linewidth=1.3, label="Shortcut Opens")
    axes[2].set_title("Figure 8.5: Shortcut Maze (n = 50)")
    axes[2].set_xlabel("Time Steps")
    axes[2].set_ylabel("Cumulative Reward")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch08_dyna_maze.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
