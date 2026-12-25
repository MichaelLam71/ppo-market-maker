<div align="center">

# Market Making with Reinforcement Learning

**Can an agent learn the optimal market-making strategy by trial and error?**

<img src="results/quotes_main.png" width="720" alt="The agent's buy and sell quotes against the theoretical optimum, for different inventories">

</div>

A market maker constantly offers to buy and to sell, and earns the gap between the two prices. The risk is inventory: if it buys more than it sells, it's left holding a position that can lose money. So it has to keep adjusting its quotes, for example by selling more cheaply when it holds too much.

I trained an agent to do this with PPO, written from scratch in PyTorch, in a simulated market where **the best possible strategy is already known** (Cartea-Jaimungal). That gives an exact answer to check it against. The agent never sees the solution.

## Results

| Strategy | Score* | Profit | Average inventory held |
|---|:---:|:---:|:---:|
| Theoretical optimum | **138.6** | 143.0 | 1.6 |
| **PPO agent** | **137.4** | 143.6 | 1.8 |
| Constant spread | **104.1** | 146.2 | 4.5 |

<sub>*Score = profit minus penalties for holding inventory, which is what every strategy is judged on. Averages over 200 simulated episodes, with every strategy facing the same prices and random draws.</sub>

- **Within about 1% of the optimum**, in both training runs (1.1 and 1.6 points below). The gap is small but statistically significant.
- **About 33 points better than a constant spread.** The constant spread makes slightly more raw profit, but only by holding far more inventory.
- **The agent learned to control its risk.** In the chart, the more it holds, the further away it moves its buy quote and the closer it moves its sell quote, as the theory says it should.

**Where the remaining gap comes from:** the agent quotes slightly wider than optimal (fewer fills) and skews too little at large inventories (see the error heatmap under More charts). Inventory of |q| ≥ 6 is rare under a good policy, so the agent gets little training data there. Weighted by the inventories it actually visits, its worse quote is off by about 0.26 on average, and by less than 0.5 about 94% of the time.

## What went wrong

The first version learned almost nothing useful. Fixing it involved:

- **Penalty too small.** With $\phi = 0.01$, the optimal strategy beat a constant spread by about 2 per episode against about 19 of noise. The skew was unlearnable and invisible.
- **Action range too narrow.** Offsets were capped at 2, but the optimal quote is above 2 even at zero inventory.
- **Discounting.** $\gamma = 0.99$ gives an effective horizon of about 1 time unit out of 10, so the agent undercounted inventory costs and never saw the terminal penalty.
- **Noisy rewards.** Realised fills dominated the reward variance. Switching to the expected-reward mode fixed this.
- **Noisy model selection.** Choosing the best checkpoint on 10 episodes picked lucky ones: a checkpoint scored 139 on its selection seeds and 125 on fresh ones.

## Technical details

<details>
<summary><b>Market model</b></summary>

- **Mid price:** arithmetic Brownian motion, $dS_t = \sigma\, dW_t$, with $\sigma = 0.5$.
- **Quotes:** each step the agent posts a bid at $S - \delta^b$ and an ask at $S + \delta^a$.
- **Fills:** market orders arrive at rate $A e^{-\kappa \delta}$ on each side ($A = 10$, $\kappa = 0.5$), simulated as Bernoulli draws with probability $A e^{-\kappa\delta}\,dt$ per step. Unit size.
- **Horizon:** $T = 10$, split into 1000 steps of $dt = 0.01$.
- **Objective:**

$$\mathbb{E}\Big[X_T + q_T S_T - \alpha q_T^2 - \phi \int_0^T q_t^2\, dt\Big], \qquad \phi = \alpha = 0.1$$

where $X$ is cash and $q$ is inventory. The running penalty $\phi$ expresses aversion to holding inventory. The terminal penalty $\alpha$ is the cost of liquidating leftover inventory at $T$.

This is the Cartea-Jaimungal formulation (risk-neutral wealth plus inventory penalties), not the exponential-utility model of Avellaneda-Stoikov.

</details>

<details>
<summary><b>The theoretical optimum</b></summary>

With exponential fill intensities, the value function is $X + qS + h(t, q)$, and $h = \frac{1}{\kappa}\log\omega$ where $\omega$ solves a *linear* system of ODEs in time-to-go $\tau = T - t$:

$$\partial_\tau \omega = M\omega, \qquad M_{q,q} = -\kappa\phi q^2,\quad M_{q,q\pm1} = A/e, \qquad \omega(0, q) = e^{-\kappa\alpha q^2}$$

The optimal quotes are

$$\delta^b = \tfrac{1}{\kappa} - \big(h(q+1) - h(q)\big), \qquad \delta^a = \tfrac{1}{\kappa} - \big(h(q-1) - h(q)\big)$$

(Cartea, Jaimungal & Penalva, ch. 10). The quotes depend only on inventory and time remaining. `cj.py` solves this on an inventory grid. For numerical stability, $e^{M\,dt}$ is computed from a Taylor series of the non-negative matrix $M + cI$, so no terms cancel, and $\omega$ is renormalised every step.

**Sanity check:** the closed-form value from $q = 0$ is 138.72. Running the CJ policy in the simulator gives 138.56 ± 2.43 over 200 episodes.

</details>

<details>
<summary><b>Agent and PPO settings</b></summary>

- **Observation:** (inventory / 10, fraction of time remaining). Nothing else is relevant in this model, so cash and price level are left out.
- **Action:** two values in $[-1, 1]$, mapped linearly to $\delta^b, \delta^a \in [0, 6]$. The upper bound sits well above the largest optimal quote the agent ever needs.
- **Networks:** two-layer tanh MLPs (128 units, LayerNorm) for actor and critic. Gaussian policy with a tanh-squashed mean and a state-independent std.
- **PPO:** clip 0.2, GAE $\lambda = 0.95$, $\gamma = 1$ (the objective is undiscounted over a finite horizon, and time remaining is observed). 2048 steps per iteration, 2 epochs of minibatch 64, learning rate 3e-4 with linear decay, rewards scaled by 0.01.
- **Model selection:** every 25 iterations the deterministic policy is scored on 100 fixed seeds, and the best checkpoint is kept.

</details>

<details>
<summary><b>Reward modes</b></summary>

All three modes have the same expected return in this model:

| Mode | Per-step reward | Notes |
|---|---|---|
| `mtm` | change in mark-to-market wealth − $\phi q^2 dt$ | Highest variance |
| `spread` | realised fill edge − $\phi q^2 dt$ | Drops $q\,\Delta S$, which has zero mean because $q$ is fixed before $\Delta S$ is drawn and the mid is a martingale |
| `expected` | $\sum_{\text{sides}} A e^{-\kappa\delta}dt \cdot \delta$ − $\phi q^2 dt$ | Pays the expected fill edge. Inventory still moves on random fills. About 4× lower return std than the others |

The results use `expected`. With `spread`, the agent was still about 13 behind CJ after 300 iterations; with `expected`, it was within about 2. Both shortcuts are only valid while the mid is a martingale independent of order flow. With adverse selection, $q\,\Delta S$ carries signal and `mtm` is required.

</details>

<details>
<summary><b>Full evaluation and confidence intervals</b></summary>

All policies are run on the same 200 seeds. Prices and fills use separate random streams, and every step draws the same random numbers whatever the policy does, so each policy sees the same price path and fill draws. Differences are measured per seed (common random numbers), which makes the confidence intervals much tighter than comparing two independent samples.

Results for the committed checkpoint (training seed 0):

| Metric (mean over 200 episodes) | PPO agent | Cartea-Jaimungal | Constant $1/\kappa$ |
|---|---|---|---|
| Objective | 137.44 | 138.56 | 104.14 |
| PnL (mark-to-market) | 143.63 | 142.96 | 146.19 |
| Running inventory penalty | 5.57 | 3.97 | 35.45 |
| Terminal penalty | 0.63 | 0.44 | 6.60 |
| Fills | 66.7 | 71.0 | 73.3 |
| Mean \|q\| | 1.84 | 1.55 | 4.50 |
| Max drawdown | 2.02 | 1.68 | 4.57 |
| PnL mean / std | 7.78 | 8.09 | 7.95 |

Paired differences in objective, with 95% confidence intervals:

| | Seed 0 | Seed 1 |
|---|---|---|
| Agent − CJ | −1.12 [−1.92, −0.31] | −1.56 [−2.36, −0.76] |
| Agent − constant spread | +33.3 [+27.2, +39.5] | +32.9 [+26.7, +39.0] |

</details>

<details>
<summary><b>More charts</b></summary>

**Quotes at four points in the episode**

![Quotes over time](results/quotes_vs_cj.png)

**Largest quote error, by inventory and time remaining**

![Quote error](results/quote_error_heatmap.png)

</details>

## Getting started

```bash
pip install -r requirements.txt
python cj.py       # print the optimal quote table
python Eval.py     # evaluate the committed checkpoint (writes figures to results/)
python Agent.py    # retrain from scratch, about 15 minutes on one CPU core
```

`Agent.py` accepts `--iterations`, `--epochs`, `--reward-mode {mtm,spread,expected}`, `--seed` and `--out`. `Eval.py` accepts `--ckpt`, `--out` and `--episodes`. Model parameters are in `ENV_CONFIG` at the top of `Agent.py` and are saved with each checkpoint.

## Limitations and next steps

- In this model the closed form is optimal by construction, so "matching it" is the best possible outcome. The interesting work is where the closed form no longer applies: order flow that predicts price moves (adverse selection), self-exciting order flow, and regime shifts the agent has to infer.
- Fills are Bernoulli per step rather than continuous-time Poisson, and orders are unit size.
- The reported runs were trained on the *expected* profit from each quote, which uses the simulator's known fill rates. Training only on realised trades did worse (see Reward modes).
- Results are from two training seeds; more seeds would give a better picture of run-to-run variation.

## References

- Á. Cartea, S. Jaimungal & J. Penalva, *Algorithmic and High-Frequency Trading*, Cambridge University Press, 2015, ch. 10.
- M. Avellaneda & S. Stoikov, "High-frequency trading in a limit order book", *Quantitative Finance*, 2008.
- J. Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
- J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", ICLR 2016.