"""
Chapter 2 — Part 2: Nonstationary 10-Armed Bandit (Sutton & Barto, Exercise 2.5)
Proves that constant step-size (alpha = 0.1) outperforms sample-average (1 / n)
when true action values q*(a) take independent random walks over 10,000 steps.
"""

import numpy as np
import matplotlib.pyplot as plt


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise argmax with random tie-breaking for shape (n_runs, k)."""
    noise = rng.random(values.shape) * 1e-12
    return np.argmax(values + noise, axis=1)


def select_egreedy(Q: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Vectorized epsilon-greedy action selection across all runs."""
    n_runs, k = Q.shape
    actions = argmax_random_tie(Q, rng)
    explore_mask = rng.random(n_runs) < eps
    random_actions = rng.integers(0, k, size=n_runs)
    return np.where(explore_mask, random_actions, actions)


def run_exercise_2_5(
    n_runs: int = 2000,
    n_steps: int = 10000,
    k: int = 10,
    eps: float = 0.1,
    alpha: float = 0.1,
    walk_std: float = 0.01,
    seed: int = 42,
):
    """Run Sample-Average vs. Constant-Alpha on a shared nonstationary testbed."""
    rng = np.random.default_rng(seed)
    run_idx = np.arange(n_runs)

    # All true action values start equal at 0.0
    q_true = np.zeros((n_runs, k), dtype=np.float64)

    # Agent 1: Sample-Average (step-size = 1 / N(a))
    Q_sa = np.zeros((n_runs, k), dtype=np.float64)
    N_sa = np.zeros((n_runs, k), dtype=np.int64)

    # Agent 2: Constant Step-Size (alpha = 0.1)
    Q_const = np.zeros((n_runs, k), dtype=np.float64)

    # Metrics
    rew_sa = np.zeros(n_steps, dtype=np.float64)
    opt_sa = np.zeros(n_steps, dtype=np.float64)
    rew_const = np.zeros(n_steps, dtype=np.float64)
    opt_const = np.zeros(n_steps, dtype=np.float64)

    for t in range(n_steps):
        # 1. Independent random walk on all true arm values: q*(a) += N(0, 0.01^2)
        q_true += rng.normal(0.0, walk_std, size=(n_runs, k))
        optimal_actions = np.argmax(q_true, axis=1)

        # Shared reward noise per run for a lower-variance comparison
        reward_noise = rng.normal(0.0, 1.0, size=n_runs)

        # --- Agent 1: Sample-Average ---
        a_sa = select_egreedy(Q_sa, eps, rng)
        r_sa = q_true[run_idx, a_sa] + reward_noise
        N_sa[run_idx, a_sa] += 1
        Q_sa[run_idx, a_sa] += (r_sa - Q_sa[run_idx, a_sa]) / N_sa[run_idx, a_sa]

        rew_sa[t] = np.mean(r_sa)
        opt_sa[t] = np.mean(a_sa == optimal_actions) * 100.0

        # --- Agent 2: Constant Step-Size (alpha = 0.1) ---
        a_const = select_egreedy(Q_const, eps, rng)
        r_const = q_true[run_idx, a_const] + reward_noise
        Q_const[run_idx, a_const] += alpha * (r_const - Q_const[run_idx, a_const])

        rew_const[t] = np.mean(r_const)
        opt_const[t] = np.mean(a_const == optimal_actions) * 100.0

    return (rew_sa, opt_sa), (rew_const, opt_const)


def main():
    N_RUNS = 2000
    N_STEPS = 10000

    print(f"Running Exercise 2.5 ({N_RUNS} runs x {N_STEPS} steps)...")
    (rew_sa, opt_sa), (rew_const, opt_const) = run_exercise_2_5(
        n_runs=N_RUNS,
        n_steps=N_STEPS,
        eps=0.1,
        alpha=0.1,
        walk_std=0.01,
    )

    # Print final 1,000-step performance summary
    print("\n--- Final 1,000-Step Averages ---")
    print(f"Sample-Average (1/n):  Avg Reward = {np.mean(rew_sa[-1000:]):.3f} | % Optimal = {np.mean(opt_sa[-1000:]):.1f}%")
    print(f"Constant-Alpha (0.1):  Avg Reward = {np.mean(rew_const[-1000:]):.3f} | % Optimal = {np.mean(opt_const[-1000:]):.1f}%")

    # Plot comparison
    steps = np.arange(1, N_STEPS + 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(steps, rew_const, label="Constant Step-Size (α = 0.1, ε = 0.1)", color="#16a34a", linewidth=1.6)
    axes[0].plot(steps, rew_sa, label="Sample-Average (1/n, ε = 0.1)", color="#dc2626", linewidth=1.6)
    axes[0].set_title(f"Exercise 2.5: Nonstationary 10-Armed Bandit ({N_RUNS} Runs)")
    axes[0].set_ylabel("Average Reward")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper left")

    axes[1].plot(steps, opt_const, label="Constant Step-Size (α = 0.1, ε = 0.1)", color="#16a34a", linewidth=1.6)
    axes[1].plot(steps, opt_sa, label="Sample-Average (1/n, ε = 0.1)", color="#dc2626", linewidth=1.6)
    axes[1].set_xlabel("Steps")
    axes[1].set_ylabel("% Optimal Action")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("ch02_nonstationary_ex2_5.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
