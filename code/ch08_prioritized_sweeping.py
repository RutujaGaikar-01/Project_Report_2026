"""
Chapter 8 — Prioritized Sweeping vs. Dyna-Q Across Scaled Mazes
Sutton & Barto Example 8.4
Outputs: assets/images/ch08_prioritized_sweeping.png
"""

from collections import defaultdict, deque
import heapq
import os
import random
import numpy as np
import matplotlib.pyplot as plt

BASE_ROWS, BASE_COLS = 6, 9
BASE_WALLS = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1)]  # Up, Down, Right, Left

GAMMA = 0.95
ALPHA = 0.5
EPSILON = 0.1
N_PLAN = 5
THETA = 1e-4


def build_scaled_maze(scale: int):
    """
    Scale the 6x9 Dyna Maze by `scale` (1x, 2x, 3x, 4x).
    Returns transition tables, start_s, goal_s, n_free_states, and exact BFS optimal length.
    """
    rows = BASE_ROWS * scale
    cols = BASE_COLS * scale
    n_states = rows * cols

    walls = set()
    for br, bc in BASE_WALLS:
        for dr in range(scale):
            for dc in range(scale):
                walls.add((br * scale + dr, bc * scale + dc))

    start = (2 * scale, 0)
    goal = (0, cols - 1)
    start_s = start[0] * cols + start[1]
    goal_s = goal[0] * cols + goal[1]

    next_s = np.zeros((n_states, 4), dtype=np.int32)
    rew = np.zeros((n_states, 4), dtype=np.float64)
    done = np.zeros((n_states, 4), dtype=bool)

    for r in range(rows):
        for c in range(cols):
            s = r * cols + c
            for a, (dr, dc) in enumerate(ACTIONS):
                nr = max(0, min(rows - 1, r + dr))
                nc = max(0, min(cols - 1, c + dc))
                if (nr, nc) in walls:
                    nr, nc = r, c
                ns = nr * cols + nc
                next_s[s, a] = ns
                if ns == goal_s:
                    rew[s, a] = 1.0
                    done[s, a] = True

    # Exact BFS shortest path length from start_s to goal_s
    q = deque([(start_s, 0)])
    visited = {start_s}
    opt_len = -1
    while q:
        curr, dist = q.popleft()
        if curr == goal_s:
            opt_len = dist
            break
        for a in range(4):
            ns = int(next_s[curr, a])
            if ns not in visited:
                visited.add(ns)
                q.append((ns, dist + 1))

    n_free = n_states - len(walls)
    return next_s, rew, done, start_s, goal_s, n_free, opt_len


def choose_eps_greedy(q_row: np.ndarray, rng: random.Random) -> int:
    if rng.random() < EPSILON:
        return rng.randrange(4)
    max_q = float(np.max(q_row))
    best = [i for i in range(4) if abs(q_row[i] - max_q) < 1e-9]
    return best[rng.randrange(len(best))]


def has_optimal_policy(Q: np.ndarray, next_s_tbl: np.ndarray, start_s: int, goal_s: int, opt_len: int) -> bool:
    """Check if the current greedy policy reaches goal_s within optimal steps (<= 1.05 * opt_len)."""
    max_allowed = int(np.ceil(opt_len * 1.05))
    s = start_s
    for _ in range(max_allowed):
        if s == goal_s:
            return True
        if float(np.max(Q[s])) <= 1e-9:
            return False
        a = int(np.argmax(Q[s]))
        s = int(next_s_tbl[s, a])
    return s == goal_s


def backups_dyna_q(next_s_tbl, rew_tbl, done_tbl, start_s, goal_s, opt_len, seed: int) -> int:
    """Count total backups (direct + planning) for Dyna-Q until optimal path is found."""
    rng = random.Random(seed)
    Q = np.zeros((next_s_tbl.shape[0], 4), dtype=np.float64)
    model = {}
    model_keys = []
    backups = 0

    while backups < 600_000:
        s = start_s
        while True:
            a = choose_eps_greedy(Q[s], rng)
            ns = int(next_s_tbl[s, a])
            r = float(rew_tbl[s, a])
            is_done = bool(done_tbl[s, a])

            max_next = 0.0 if is_done else float(np.max(Q[ns]))
            Q[s, a] += ALPHA * (r + GAMMA * max_next - Q[s, a])
            backups += 1

            if (s, a) not in model:
                model_keys.append((s, a))
            model[(s, a)] = (ns, r, is_done)

            m_len = len(model_keys)
            for _ in range(N_PLAN):
                ps, pa = model_keys[rng.randrange(m_len)]
                pns, pr, pdone = model[(ps, pa)]
                p_max_next = 0.0 if pdone else float(np.max(Q[pns]))
                Q[ps, pa] += ALPHA * (pr + GAMMA * p_max_next - Q[ps, pa])
                backups += 1

            s = ns
            if is_done:
                break

        if has_optimal_policy(Q, next_s_tbl, start_s, goal_s, opt_len):
            return backups

    return backups


def backups_prioritized_sweeping(next_s_tbl, rew_tbl, done_tbl, start_s, goal_s, opt_len, seed: int) -> int:
    """Count total backups for Prioritized Sweeping (heapq max-priority queue + predecessors)."""
    rng = random.Random(seed)
    Q = np.zeros((next_s_tbl.shape[0], 4), dtype=np.float64)
    model = {}
    predecessors = defaultdict(set)
    pq = []          # Min-heap storing (-priority, tie_id, s, a)
    queued_prio = {} # Tracks highest queued priority per (s, a) for lazy deletion
    tie_id = 0
    backups = 0

    def push_pq(s_in: int, a_in: int, prio: float):
        nonlocal tie_id
        if prio > THETA and prio > queued_prio.get((s_in, a_in), 0.0):
            queued_prio[(s_in, a_in)] = prio
            tie_id += 1
            heapq.heappush(pq, (-prio, tie_id, s_in, a_in))

    while backups < 600_000:
        s = start_s
        while True:
            a = choose_eps_greedy(Q[s], rng)
            ns = int(next_s_tbl[s, a])
            r = float(rew_tbl[s, a])
            is_done = bool(done_tbl[s, a])

            model[(s, a)] = (ns, r, is_done)
            predecessors[ns].add((s, a))

            max_next = 0.0 if is_done else float(np.max(Q[ns]))
            prio = abs(r + GAMMA * max_next - Q[s, a])
            push_pq(s, a, prio)

            # Up to N_PLAN prioritized backups
            planned = 0
            while pq and planned < N_PLAN:
                neg_p, _, ps, pa = heapq.heappop(pq)
                p_val = -neg_p
                if p_val < queued_prio.get((ps, pa), 0.0) - 1e-12:
                    continue  # Skip stale heap entry
                queued_prio.pop((ps, pa), None)

                pns, pr, pdone = model[(ps, pa)]
                p_max_next = 0.0 if pdone else float(np.max(Q[pns]))
                Q[ps, pa] += ALPHA * (pr + GAMMA * p_max_next - Q[ps, pa])
                backups += 1
                planned += 1

                # Propagate priority backward to all predecessors of ps
                max_q_ps = float(np.max(Q[ps]))
                for bar_s, bar_a in predecessors[ps]:
                    _, bar_r, _ = model[(bar_s, bar_a)]
                    bar_p = abs(bar_r + GAMMA * max_q_ps - Q[bar_s, bar_a])
                    push_pq(bar_s, bar_a, bar_p)

            s = ns
            if is_done:
                break

        if has_optimal_policy(Q, next_s_tbl, start_s, goal_s, opt_len):
            return backups

    return backups


def main():
    scales = [1, 2, 3, 4]
    n_runs = 5

    state_counts = []
    dyna_means = []
    ps_means = []

    print(f"=== Example 8.4: Dyna-Q vs. Prioritized Sweeping ({n_runs}-Run Average) ===")
    print(f"{'Scale':>5} | {'States':>6} | {'Opt Len':>7} | {'Dyna-Q Backups':>14} | {'PS Backups':>10} | {'Speedup':>7}")
    print("-" * 64)

    for scale in scales:
        next_s, rew, done, start_s, goal_s, n_free, opt_len = build_scaled_maze(scale)
        d_runs = [backups_dyna_q(next_s, rew, done, start_s, goal_s, opt_len, seed=100 * r + scale) for r in range(n_runs)]
        p_runs = [backups_prioritized_sweeping(next_s, rew, done, start_s, goal_s, opt_len, seed=100 * r + scale) for r in range(n_runs)]

        d_avg = float(np.mean(d_runs))
        p_avg = float(np.mean(p_runs))
        speedup = d_avg / max(1.0, p_avg)

        state_counts.append(n_free)
        dyna_means.append(d_avg)
        ps_means.append(p_avg)

        print(f"{scale:>4}x | {n_free:>6d} | {opt_len:>7d} | {d_avg:>14,.0f} | {p_avg:>10,.0f} | {speedup:>6.1f}x")

    # 2-panel plot: Log-scale Updates vs. Maze Size + Speedup Factor
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    axes[0].plot(state_counts, dyna_means, "o-", color="#dc2626", linewidth=2.2, markersize=7, label="Dyna-Q (Random Model Sampling)")
    axes[0].plot(state_counts, ps_means, "s-", color="#2563eb", linewidth=2.2, markersize=7, label="Prioritized Sweeping (TD-Error Queue)")
    axes[0].set_yscale("log")
    axes[0].set_title("Example 8.4: Updates Until Optimal Solution (Log Scale)")
    axes[0].set_xlabel("Maze Size (Number of Non-Wall States)")
    axes[0].set_ylabel("Total Backups Required (Log Scale)")
    axes[0].set_xticks(state_counts)
    axes[0].set_xticklabels([f"{n}\n({s}×)" for n, s in zip(state_counts, scales)])
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(loc="upper left")

    speedups = [d / p for d, p in zip(dyna_means, ps_means)]
    bars = axes[1].bar([f"{s}× ({n} states)" for s, n in zip(scales, state_counts)], speedups, color="#16a34a", alpha=0.88)
    for bar, sp in zip(bars, speedups):
        axes[1].text(bar.get_x() + bar.get_width() / 2, sp + 0.2, f"{sp:.1f}×", ha="center", va="bottom", fontweight="bold")
    axes[1].set_title("Prioritized Sweeping Sample-Efficiency Speedup")
    axes[1].set_ylabel("Speedup Factor (Dyna-Q / Prioritized Sweeping)")
    axes[1].grid(True, axis="y", alpha=0.3)

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch08_prioritized_sweeping.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
