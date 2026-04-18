# Multi-Armed Bandit vs Classic A/B Test
### Email Marketing Campaign 

## Overview
Extends the Classic A/B test project by asking: "What if we had used a
Multi-Armed Bandit instead of a fixed 50/50 split?" We implement and compare
four strategies on the same email campaign dataset.

## Algorithms

| Algorithm | Regret | Best for |
|---|---|---|
| Classic A/B | O(T) linear | Compliance, one-shot decisions |
| Epsilon-Greedy | O(T) fixed eps | Simple baseline |
| UCB1 | O(log T) optimal | High-traffic continuous testing |
| Thompson Sampling | O(log T) best constant | Recommendation systems, adaptive content |

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_theory.ipynb
```

## Project Structure
```
mab_project/
├── data/email_campaign.csv           (41,740 rows)
├── src/
│   ├── mab_algorithms.py             All 4 bandit classes + simulation + Monte Carlo
│   ├── mab_plot_utils.py             12 MAB-specific plotting functions
│   ├── stats_utils.py                Shared from AB project
│   └── plot_utils.py                 Shared from AB project
├── notebooks/
│   ├── 01_theory.ipynb               Regret, explore-exploit, algorithm mechanics
│   ├── 02_simulation.ipynb           Single run head-to-head comparison
│   ├── 03_monte_carlo.ipynb          200-trial MC, sensitivity, business impact
│   └── 04_comparison.ipynb           MAB vs A/B full decision framework
├── plots/                            27 pre-rendered PNG plots
└── reports/
    ├── executive_summary.md
    └── algorithm_reference.md
```

## Key Results (20,000-step simulation)
Thompson Sampling earns ~500-800 extra clicks vs Classic A/B.
Scaled to 500k monthly emails at $15/click = ~$90k-$180k/month advantage.

## Concepts Covered
- Explore-exploit dilemma and regret formalisation
- Lai-Robbins lower bound: R(T) >= Omega(log T)
- O(T) vs O(log T) regret growth rates
- Beta-Binomial conjugate model (Thompson Sampling)
- UCB confidence bound construction
- Monte Carlo analysis and hyperparameter sensitivity
- Business impact quantification
- Decision framework: when to use MAB vs Classic A/B
