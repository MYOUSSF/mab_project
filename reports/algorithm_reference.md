# Algorithm Reference Card

## 1. Classic A/B (Baseline)
- **Decision rule:** Uniform random arm selection — P(arm k) = 1/K
- **Regret:** O(T) — grows linearly with users
- **Parameters:** None
- **Strengths:** Simple; strong statistical guarantees (p-values, CIs)
- **Weaknesses:** Wastes 50% of traffic on the loser throughout

## 2. Epsilon-Greedy
- **Decision rule:** With prob ε → explore (random arm); with prob 1-ε → exploit (best arm)
- **Regret:** O(T) with fixed ε; O(sqrt(T log T)) with optimal decaying ε
- **Parameters:** ε (exploration rate), decay (annealing factor)
- **Strengths:** Simple to implement and tune
- **Weaknesses:** Dumb exploration — wastes explore budget on arms already known to be bad

## 3. UCB1 (Upper Confidence Bound)
- **Decision rule:** argmax_k [ Q(k) + c * sqrt(ln(t) / N(k)) ]
  - Q(k) = empirical mean reward of arm k
  - N(k) = number of times arm k has been pulled
  - c = exploration coefficient (default 2 from theory)
- **Regret:** O(log T) — provably optimal rate
- **Parameters:** c (exploration width)
- **Strengths:** Deterministic; strong theoretical guarantees; no prior needed
- **Weaknesses:** Sensitive to c; performs poorly in non-stationary environments

## 4. Thompson Sampling
- **Model:** Beta-Binomial conjugate
  - Prior: Beta(alpha_0, beta_0) — default Beta(1,1) = uniform
  - Posterior after n pulls with s successes: Beta(alpha_0+s, beta_0+n-s)
- **Decision rule:** Sample theta_k ~ Posterior_k for each arm; pull argmax_k theta_k
- **Update:** Observe reward r; update posterior: alpha += r, beta += (1-r)
- **Regret:** O(log T) with the best known constant
- **Parameters:** alpha_0, beta_0 (prior hyperparameters)
- **Strengths:** Naturally balances exploration/exploitation; best empirical performance
- **Weaknesses:** Requires Bayesian framing; harder to explain to non-technical audiences

## Regret Comparison

| Algorithm | Regret | Growth type |
|---|---|---|
| Classic A/B | O(T) | Linear — never learns |
| Epsilon-Greedy (fixed) | O(T) | Linear |
| Epsilon-Greedy (decaying) | O(sqrt(T log T)) | Sub-linear |
| UCB1 | O(log T) | Logarithmic — optimal |
| Thompson Sampling | O(log T) — best constant | Logarithmic — optimal |

## Key Formulas

**Regret:**
R(T) = sum_{t=1}^{T} (mu_* - mu_{a_t})

**Lai-Robbins lower bound:**
R(T) >= Omega(log T / KL(mu_subopt || mu_*))

**UCB score for arm k at step t:**
UCB_k(t) = x_bar_k + c * sqrt(ln(t) / n_k)

**Beta posterior mode (Thompson Sampling):**
mode = (alpha - 1) / (alpha + beta - 2)

**P(treatment > control) via Monte Carlo:**
theta_c ~ Beta(1+s_c, 1+n_c-s_c)
theta_t ~ Beta(1+s_t, 1+n_t-s_t)
P(trt > ctrl) = mean(theta_t > theta_c)  [over 100k samples]
