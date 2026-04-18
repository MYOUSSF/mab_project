"""
mab_algorithms.py
=================
Multi-Armed Bandit algorithms for email variant selection.

Implements four strategies sharing a common interface:
  - choose(t)           -> arm index to pull at step t
  - update(arm, reward) -> update internal state
  - reset()             -> reinitialise to prior state

Algorithms
----------
1. EpsilonGreedy    -- explore with prob eps, exploit otherwise
2. UCB1             -- Upper Confidence Bound (frequentist optimism)
3. ThompsonSampling -- Bayesian Beta-Binomial posterior sampling
4. ClassicAB        -- Fixed 50/50 split (baseline comparator)

Top-level helpers
-----------------
simulate(bandit, true_rates, n_steps)  -> result dict
simulate_all(true_rates, n_steps, ...) -> dict of result dicts
monte_carlo(true_rates, n_steps, ...)  -> MC summary dict
"""

import numpy as np
from abc import ABC, abstractmethod


# ── Abstract base ─────────────────────────────────────────────────────────────

class BanditBase(ABC):
    def __init__(self, n_arms, arm_names=None, seed=None):
        self.n_arms    = n_arms
        self.arm_names = arm_names or [f"Arm {i}" for i in range(n_arms)]
        self.rng       = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.counts    = np.zeros(self.n_arms, dtype=int)
        self.successes = np.zeros(self.n_arms, dtype=int)
        self.history   = []

    @abstractmethod
    def choose(self, t):
        pass

    def update(self, arm, reward):
        self.counts[arm]    += 1
        self.successes[arm] += reward
        self.history.append((len(self.history), arm, reward))

    def rates(self):
        with np.errstate(invalid='ignore'):
            return np.where(self.counts > 0,
                            self.successes / self.counts, 0.0)

    def best_arm(self):
        return int(np.argmax(self.rates()))

    @property
    def name(self):
        return self.__class__.__name__


# ── 1. Classic A/B ───────────────────────────────────────────────────────────

class ClassicAB(BanditBase):
    """Fixed uniform random allocation — equivalent to a standard A/B test."""
    def choose(self, t):
        return int(self.rng.integers(0, self.n_arms))


# ── 2. Epsilon-Greedy ────────────────────────────────────────────────────────

class EpsilonGreedy(BanditBase):
    """
    With probability epsilon -> explore (random arm).
    With probability 1-epsilon -> exploit (current best arm).

    Parameters
    ----------
    epsilon : float  -- exploration rate
    decay   : float  -- multiplicative decay per step (1.0 = no decay)
    """
    def __init__(self, n_arms, epsilon=0.10, decay=1.0, arm_names=None, seed=None):
        self.epsilon0 = epsilon
        self.decay    = decay
        super().__init__(n_arms, arm_names, seed)

    def reset(self):
        super().reset()
        self.epsilon = self.epsilon0

    def choose(self, t):
        if self.rng.random() < self.epsilon:
            arm = int(self.rng.integers(0, self.n_arms))
        else:
            r   = self.rates()
            arm = int(self.rng.choice(np.flatnonzero(r == r.max())))
        self.epsilon = max(self.epsilon * self.decay, 0.01)
        return arm


# ── 3. UCB1 ──────────────────────────────────────────────────────────────────

class UCB1(BanditBase):
    """
    Upper Confidence Bound. Selects arm with highest:
        Q(k) + c * sqrt( ln(t) / N(k) )

    Parameters
    ----------
    c : float  -- exploration coefficient (default 2 from theory)
    """
    def __init__(self, n_arms, c=2.0, arm_names=None, seed=None):
        self.c = c
        super().__init__(n_arms, arm_names, seed)

    def choose(self, t):
        # Pull each arm once before applying UCB
        for k in range(self.n_arms):
            if self.counts[k] == 0:
                return k
        total = self.counts.sum()
        ucb   = self.rates() + self.c * np.sqrt(np.log(total) / self.counts)
        return int(np.argmax(ucb))


# ── 4. Thompson Sampling ─────────────────────────────────────────────────────

class ThompsonSampling(BanditBase):
    """
    Bayesian bandit using Beta-Binomial conjugate model.

    Prior : Beta(alpha0, beta0)  -- default Beta(1,1) = uniform
    At each step sample theta_k ~ Posterior_k; pull argmax theta_k.
    """
    def __init__(self, n_arms, alpha0=1.0, beta0=1.0, arm_names=None, seed=None):
        self.alpha0 = alpha0
        self.beta0  = beta0
        super().__init__(n_arms, arm_names, seed)

    def choose(self, t):
        samples = np.array([
            self.rng.beta(
                self.alpha0 + self.successes[k],
                self.beta0  + self.counts[k] - self.successes[k]
            )
            for k in range(self.n_arms)
        ])
        return int(np.argmax(samples))

    def posterior_params(self):
        alphas = self.alpha0 + self.successes
        betas  = self.beta0  + self.counts - self.successes
        return alphas, betas


# ── Simulation engine ─────────────────────────────────────────────────────────

def simulate(bandit, true_rates, n_steps, seed=None):
    """
    Run one simulation of n_steps Bernoulli-reward steps.

    Returns dict with:
      rewards, arms_chosen, cumulative_rewards, cumulative_regret,
      arm_counts, arm_rates, optimal_arm, total_reward,
      total_regret, pct_optimal, n_steps, true_rates, bandit_name
    """
    rng_reward  = np.random.default_rng(seed)
    bandit.reset()

    optimal_arm = int(np.argmax(true_rates))
    opt_rate    = true_rates[optimal_arm]

    rewards     = np.zeros(n_steps, dtype=int)
    arms_chosen = np.zeros(n_steps, dtype=int)
    cum_reward  = np.zeros(n_steps, dtype=int)
    cum_regret  = np.zeros(n_steps)

    for t in range(n_steps):
        arm    = bandit.choose(t)
        reward = int(rng_reward.random() < true_rates[arm])
        bandit.update(arm, reward)

        rewards[t]     = reward
        arms_chosen[t] = arm
        cum_reward[t]  = (cum_reward[t-1] if t > 0 else 0) + reward
        cum_regret[t]  = (cum_regret[t-1] if t > 0 else 0.0) + (opt_rate - true_rates[arm])

    return {
        "rewards"            : rewards,
        "arms_chosen"        : arms_chosen,
        "cumulative_rewards" : cum_reward,
        "cumulative_regret"  : cum_regret,
        "arm_counts"         : bandit.counts.copy(),
        "arm_rates"          : bandit.rates(),
        "optimal_arm"        : optimal_arm,
        "total_reward"       : int(cum_reward[-1]),
        "total_regret"       : float(cum_regret[-1]),
        "pct_optimal"        : float((arms_chosen == optimal_arm).mean()),
        "n_steps"            : n_steps,
        "true_rates"         : true_rates,
        "bandit_name"        : bandit.name,
    }


def simulate_all(true_rates, n_steps, arm_names=None, seeds=None,
                 epsilon=0.10, epsilon_decay=0.999, ucb_c=2.0):
    """
    Run all four strategies. Returns dict: name -> simulate() result.
    """
    seeds = seeds or {}
    n     = len(true_rates)
    bandits = {
        "Classic A/B"      : ClassicAB(n, arm_names, seed=seeds.get("Classic A/B", 0)),
        "Epsilon-Greedy"   : EpsilonGreedy(n, epsilon, epsilon_decay,
                                            arm_names, seed=seeds.get("Epsilon-Greedy", 1)),
        "UCB1"             : UCB1(n, ucb_c, arm_names, seed=seeds.get("UCB1", 2)),
        "Thompson Sampling": ThompsonSampling(n, arm_names=arm_names,
                                               seed=seeds.get("Thompson Sampling", 3)),
    }
    results = {}
    for name, bandit in bandits.items():
        res = simulate(bandit, true_rates, n_steps, seed=seeds.get(name, 42))
        res["bandit_name"] = name
        results[name] = res
    return results


def monte_carlo(true_rates, n_steps, n_trials=200, arm_names=None, **kwargs):
    """
    Run n_trials independent simulations per algorithm.
    Returns mean/std of cumulative regret and reward at every step.

    Returns
    -------
    dict: algo_name -> {
        mean_regret, std_regret, mean_reward, std_reward,
        total_rewards (list), total_regrets (list)
    }
    """
    algo_names = ["Classic A/B", "Epsilon-Greedy", "UCB1", "Thompson Sampling"]
    mc = {n: {"regrets": [], "rewards": []} for n in algo_names}

    for trial in range(n_trials):
        seeds = {k: trial * 10 + i for i, k in enumerate(algo_names)}
        res   = simulate_all(true_rates, n_steps,
                             arm_names=arm_names, seeds=seeds, **kwargs)
        for name, r in res.items():
            mc[name]["regrets"].append(r["cumulative_regret"])
            mc[name]["rewards"].append(r["cumulative_rewards"])

    summary = {}
    for name in algo_names:
        reg = np.array(mc[name]["regrets"])
        rew = np.array(mc[name]["rewards"])
        summary[name] = {
            "mean_regret"  : reg.mean(axis=0),
            "std_regret"   : reg.std(axis=0),
            "mean_reward"  : rew.mean(axis=0),
            "std_reward"   : rew.std(axis=0),
            "total_rewards": rew[:, -1].tolist(),
            "total_regrets": reg[:, -1].tolist(),
        }
    return summary


# ── Pool-based simulation (sampling WITH replacement from real data) ──────────

def simulate_pool(bandit, pools, n_steps, seed=None):
    """
    Run one simulation drawing rewards from real user pools (with replacement).

    At each step the algorithm picks an arm, then a user is drawn uniformly
    at random WITH REPLACEMENT from that arm's historical outcomes.
    This preserves real heterogeneity (user purchase history, country, etc.)
    while being unbiased — every draw is independent and identically distributed
    conditional on the arm, just like the Bernoulli model but with empirical rates.

    Parameters
    ----------
    bandit   : BanditBase  -- algorithm instance (will be reset)
    pools    : list of np.ndarray  -- pools[k] = array of 0/1 click outcomes for arm k
    n_steps  : int  -- number of steps to simulate
    seed     : int  -- random seed for reproducibility

    Returns
    -------
    Same dict structure as simulate(), plus:
        "pool_sizes"  : list of pool sizes per arm
        "source"      : "pool"
    """
    rng = np.random.default_rng(seed)
    bandit.reset()

    optimal_arm = int(np.argmax([p.mean() for p in pools]))
    opt_rate    = pools[optimal_arm].mean()

    rewards     = np.zeros(n_steps, dtype=int)
    arms_chosen = np.zeros(n_steps, dtype=int)
    cum_reward  = np.zeros(n_steps, dtype=int)
    cum_regret  = np.zeros(n_steps)

    # Pre-sample all draws at once for speed (with replacement)
    # For each arm, pre-draw n_steps indices
    arm_draws = [
        rng.integers(0, len(pool), size=n_steps)
        for pool in pools
    ]
    arm_draw_counts = [0] * len(pools)

    for t in range(n_steps):
        arm    = bandit.choose(t)
        # Draw one user from this arm's pool with replacement
        idx    = arm_draws[arm][arm_draw_counts[arm]]
        arm_draw_counts[arm] += 1
        reward = int(pools[arm][idx])
        bandit.update(arm, reward)

        rewards[t]     = reward
        arms_chosen[t] = arm
        cum_reward[t]  = (cum_reward[t-1] if t > 0 else 0) + reward
        cum_regret[t]  = ((cum_regret[t-1] if t > 0 else 0.0)
                          + (opt_rate - pools[arm].mean()))

    return {
        "rewards"            : rewards,
        "arms_chosen"        : arms_chosen,
        "cumulative_rewards" : cum_reward,
        "cumulative_regret"  : cum_regret,
        "arm_counts"         : bandit.counts.copy(),
        "arm_rates"          : bandit.rates(),
        "optimal_arm"        : optimal_arm,
        "total_reward"       : int(cum_reward[-1]),
        "total_regret"       : float(cum_regret[-1]),
        "pct_optimal"        : float((arms_chosen == optimal_arm).mean()),
        "n_steps"            : n_steps,
        "true_rates"         : np.array([p.mean() for p in pools]),
        "bandit_name"        : bandit.name,
        "pool_sizes"         : [len(p) for p in pools],
        "source"             : "pool",
    }


def simulate_all_pool(pools, n_steps, arm_names=None, seeds=None,
                      epsilon=0.10, epsilon_decay=0.999, ucb_c=2.0):
    """
    Run all four strategies using pool-based simulation.
    Same interface as simulate_all() but uses simulate_pool().
    """
    seeds  = seeds or {}
    n      = len(pools)
    bandits = {
        "Classic A/B"      : ClassicAB(n, arm_names,
                                       seed=seeds.get("Classic A/B", 0)),
        "Epsilon-Greedy"   : EpsilonGreedy(n, epsilon, epsilon_decay,
                                           arm_names,
                                           seed=seeds.get("Epsilon-Greedy", 1)),
        "UCB1"             : UCB1(n, ucb_c, arm_names,
                                  seed=seeds.get("UCB1", 2)),
        "Thompson Sampling": ThompsonSampling(n, arm_names=arm_names,
                                              seed=seeds.get("Thompson Sampling", 3)),
    }
    results = {}
    for name, bandit in bandits.items():
        res = simulate_pool(bandit, pools, n_steps,
                            seed=seeds.get(name, 42))
        res["bandit_name"] = name
        results[name] = res
    return results


def monte_carlo_pool(pools, n_steps, n_trials=200, arm_names=None, **kwargs):
    """
    Monte Carlo averaging using pool-based simulation.
    Same interface as monte_carlo() but uses simulate_all_pool().

    Because sampling is WITH replacement, each trial is independent
    and the pool never exhausts regardless of n_trials or n_steps.

    Returns
    -------
    Same dict structure as monte_carlo().
    """
    algo_names = ["Classic A/B", "Epsilon-Greedy", "UCB1", "Thompson Sampling"]
    mc = {n: {"regrets": [], "rewards": []} for n in algo_names}

    for trial in range(n_trials):
        seeds   = {k: trial * 10 + i for i, k in enumerate(algo_names)}
        results = simulate_all_pool(pools, n_steps,
                                    arm_names=arm_names,
                                    seeds=seeds, **kwargs)
        for name, res in results.items():
            mc[name]["regrets"].append(res["cumulative_regret"])
            mc[name]["rewards"].append(res["cumulative_rewards"])

    summary = {}
    for name in algo_names:
        reg = np.array(mc[name]["regrets"])
        rew = np.array(mc[name]["rewards"])
        summary[name] = {
            "mean_regret"  : reg.mean(axis=0),
            "std_regret"   : reg.std(axis=0),
            "mean_reward"  : rew.mean(axis=0),
            "std_reward"   : rew.std(axis=0),
            "total_rewards": rew[:, -1].tolist(),
            "total_regrets": reg[:, -1].tolist(),
        }
    return summary
