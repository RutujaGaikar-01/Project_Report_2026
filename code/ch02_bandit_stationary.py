"""
Chapter 2 — Part 1: Stationary 10-Armed Bandit Benchmark (Sutton & Barto)
Compares across 2,000 runs x 1,000 steps:
  1. Pure Greedy (eps = 0)
  2. eps-Greedy (eps = 0.1, 0.01)
  3. Optimistic Greedy (Q1 = 5.0, alpha = 0.1)
  4. UCB (c = 2.0)
  5. Gradient Bandit (alpha = 0.1, with and without baseline)
"""

import numpy as np
import matplotlib.pyplot as plt


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise argmax with random tie-breaking for shape (n_runs, k)."""
    noise = rng.random(values.shape) * 1e-12
    return np.argmax(values + noise, axis=1)


def run_stationary_agent(
    mode: str,
    n_runs: int = 2000,
    n_steps: int = 1000,
    k: int = 10,
    eps: float = 0.0,
    alpha: float | None = None,
    q_init: float = 0.0,
    ucb_c: float = 2.0,
    use_baseline: bool = True,
    seed: int = 42,
):
    """Simulate a single bandit algorithm across n_runs simultaneously."""
    rng = np.random.default_rng(seed)

    # True action values q*(a) ~ N(0, 1) for each run
    q_true = rng.normal(0.0, 1.0, size=(n_runs, k))
    optimal_actions = np.argmax(q_true, axis=1)

    # Agent state arrays
    Q = np.full((n_runs, k), q_init, dtype=np.float64)
    N = np.zeros((n_runs, k), dtype=np.int64)
    H = np.zeros((n_runs, k), dtype=np.float64)
    avg_reward_baseline = np.zeros(n_runs, dtype=np.float64)

    avg_rewards = np.zeros(n_steps, dtype=np.float64)
    opt_action_pct = np.zeros(n_steps, dtype=np.float64)
    run_idx = np.arange(n_runs)

    for t in range(1, n_steps + 1):
        # 1. Select action A_t for all runs
        if mode == "egreedy":
            actions = argmax_random_tie(Q, rng)
            if eps > 0.0:
                explore_mask = rng.random(n_runs) < eps
                random_actions = rng.integers(0, k, size=n_runs)
                actions = np.where(explore_mask, random_actions, actions)

        elif mode == "ucb":
            # Avoid division by zero: unvisited arms get +inf priority
            with np.errstate(divide="ignore", invalid="ignore"):
                bonus = ucb_c * np.sqrt(np.log(t) / N)
                bonus = np.where(N == 0, np.inf, bonus)
            actions = argmax_random_tie(Q + bonus, rng)

        elif mode == "gradient":
            # Numerically stable row-wise softmax
            H_shifted = H - np.max(H, axis=1, keepdims=True)
            exp_H = np.exp(H_shifted)
            probs = exp_H / np.sum(exp_H, axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random((n_runs, 1))
            actions = np.argmax(u < cdf, axis=1)

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # 2. Sample reward R_t ~ N(q*(A_t), 1)
        rewards = rng.normal(q_true[run_idx, actions], 1.0)

        # 3. Record metrics
        avg_rewards[t - 1] = np.mean(rewards)
        opt_action_pct[t - 1] = np.mean(actions == optimal_actions) * 100.0

        # 4. Update estimates / preferences
        if mode in ("egreedy", "ucb"):
            N[run_idx, actions] += 1
            if alpha is None:
                step_size = 1.0 / N[run_idx, actions]
            else:
                step_size = alpha
            Q[run_idx, actions] += step_size * (rewards - Q[run_idx, actions])

        elif mode == "gradient":
            if use_baseline:
                avg_reward_baseline += (rewards - avg_reward_baseline) / t
                baseline = avg_reward_baseline
            else:
                baseline = 0.0

            advantage = (rewards - baseline)[:, None]  # shape (n_runs, 1)
            one_hot = np.zeros((n_runs, k), dtype=np.float64)
            one_hot[run_idx, actions] = 1.0
            H += alpha * advantage * (one_hot - probs)

    return avg_rewards, opt_action_pct


def main():
    N_RUNS = 2000
    N_STEPS = 1000

    configs = [
        ("Greedy (ε=0)",                 dict(mode="egreedy",  eps=0.0)),
        ("ε-Greedy (ε=0.1)",             dict(mode="egreedy",  eps=0.1)),
        ("ε-Greedy (ε=0.01)",            dict(mode="egreedy",  eps=0.01)),
        ("Optimistic (Q₁=5, α=0.1)",     dict(mode="egreedy",  eps=0.0, q_init=5.0, alpha=0.1)),
        ("UCB (c=2)",                    dict(mode="ucb",      ucb_c=2.0)),
        ("Gradient (α=0.1, baseline)",   dict(mode="gradient", alpha=0.1, use_baseline=True)),
        ("Gradient (α=0.1, no baseline)",dict(mode="gradient", alpha=0.1, use_baseline=False)),
    ]

    results = {}
    for label, kwargs in configs:
        print(f"Running {label}...")
        results[label] = run_stationary_agent(n_runs=N_RUNS, n_steps=N_STEPS, **kwargs)

    # Plot Average Reward and % Optimal Action
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    steps = np.arange(1, N_STEPS + 1)

    for label, (avg_r, opt_pct) in results.items():
        axes[0].plot(steps, avg_r, label=label, linewidth=1.6)
        axes[1].plot(steps, opt_pct, label=label, linewidth=1.6)

    axes[0].set_title(f"Stationary 10-Armed Bandit Benchmark ({N_RUNS} Runs)")
    axes[0].set_ylabel("Average Reward")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5, ncol=2)

    axes[1].set_xlabel("Steps")
    axes[1].set_ylabel("% Optimal Action")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("ch02_stationary_benchmark.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
