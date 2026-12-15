import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from Trading_env import Env, run_episode
from cj import CJSolution
from Agent import Actor, TablePolicy, CKPT_PATH, RESULTS_DIR   # safe: Agent's training is under __main__

"""
Paired-seed evaluation of the trained agent against the Cartea-Jaimungal optimum and a
constant symmetric 1/kappa spread. Every policy runs on the same seeds, so all of them see the
same price paths and fill uniforms; differences are compared per seed.
"""

N_EPISODES = 200

parser = argparse.ArgumentParser(description="Evaluate a trained agent against Cartea-Jaimungal on paired seeds.")
parser.add_argument("--ckpt", default=CKPT_PATH)
parser.add_argument("--out", default=RESULTS_DIR)
parser.add_argument("--episodes", type=int, default=N_EPISODES)
args = parser.parse_args()
CKPT_PATH, RESULTS_DIR, N_EPISODES = args.ckpt, args.out, args.episodes
torch.set_num_threads(1)
EVAL_SEED0 = 2_000_000          # disjoint from Agent.py's selection seeds
TAU_FRACS = [1.0, 0.5, 0.1, 0.01]
Q_PLOT = 10

os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------- Load checkpoint and rebuild the identical env ----------
if not os.path.exists(CKPT_PATH):
    raise FileNotFoundError(f"Could not find trained model at {CKPT_PATH}. Run Agent.py first.")
ckpt = torch.load(CKPT_PATH, weights_only=True)
env = Env(**ckpt["env_config"])
actor = Actor(env.obs_dim, ckpt["hidden"], 2)
actor.load_state_dict(ckpt["actor"])
actor.eval()
print(f"Loaded checkpoint from iteration {ckpt['iteration']} (selection score {ckpt['select_score']:.2f})")
print(f"Env config: {env.config()}\n")

cj = CJSolution.from_env(env)
agent = TablePolicy(actor, env)
naive_delta = 1.0 / env.kappa
policies = {
    "PPO agent": agent,
    "Cartea-Jaimungal": cj.policy,
    "Constant 1/kappa": lambda e: (naive_delta, naive_delta),
}

# ---------- Run paired episodes ----------
results = {name: [] for name in policies}
inv_samples = {name: [] for name in policies}
for i in range(N_EPISODES):
    seed = EVAL_SEED0 + i
    for name, pol in policies.items():
        r = run_episode(env, pol, seed, record=(i < 50))
        if "path" in r:
            inv_samples[name].append(r.pop("path")["q"])
        results[name].append(r)

def col(name, key):
    return np.array([r[key] for r in results[name]], dtype=float)

# ---------- Summary table ----------
metrics = [("objective", "Objective"), ("pnl", "PnL (MTM)"), ("edge", "Spread capture"),
           ("inv_pnl", "Inventory PnL"), ("running_penalty", "Running penalty"),
           ("terminal_penalty", "Terminal penalty"), ("fills", "Fills"),
           ("mean_abs_q", "Mean |q|"), ("max_abs_q", "Max |q|"), ("max_drawdown", "Max drawdown")]
names = list(policies)
w = 20
print(f"{'Metric (mean over ' + str(N_EPISODES) + ' eps)':<34}" + "".join(f"{n:>{w}}" for n in names))
for key, label in metrics:
    print(f"{label:<34}" + "".join(f"{col(n, key).mean():>{w}.3f}" for n in names))
print(f"{'PnL std':<34}" + "".join(f"{col(n, 'pnl').std(ddof=1):>{w}.3f}" for n in names))
print(f"{'PnL mean / std (per episode)':<34}" + "".join(f"{col(n, 'pnl').mean() / col(n, 'pnl').std(ddof=1):>{w}.3f}" for n in names))

print(f"\nCJ closed-form value from q=0: {cj.value(0):.3f}  "
      f"(Monte Carlo CJ objective {col('Cartea-Jaimungal', 'objective').mean():.3f} "
      f"+/- {1.96 * col('Cartea-Jaimungal', 'objective').std(ddof=1) / np.sqrt(N_EPISODES):.3f}; "
      f"these should agree, small dt bias aside)")
if cj.out_of_grid:
    print(f"WARNING: CJ policy left its inventory grid {cj.out_of_grid} times; raise q_max.")

# Paired differences with 95% confidence intervals
print("\nPaired differences (same seeds), mean and 95% CI:")
for other in ["Cartea-Jaimungal", "Constant 1/kappa"]:
    for key in ["objective", "pnl"]:
        d = col("PPO agent", key) - col(other, key)
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"  agent - {other:<18} {key:<10} {d.mean():+8.3f}  [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]")

# How much of CJ's quote surface lies outside the agent's action range (over visited states)
q_cj = np.concatenate(inv_samples["Cartea-Jaimungal"])
k_cj = np.tile(np.arange(env.n_steps), len(inv_samples["Cartea-Jaimungal"]))
b_cj, a_cj = cj.quotes(np.clip(q_cj, -cj.Q, cj.Q), env.n_steps - k_cj)
outside = np.mean((b_cj > env.delta_max) | (a_cj > env.delta_max) | (b_cj < env.delta_min) | (a_cj < env.delta_min))
print(f"\nFraction of CJ-visited states whose optimal quote lies outside "
      f"[{env.delta_min}, {env.delta_max}]: {outside:.4f}")

# ---------- Plot 1: quotes vs inventory at several times remaining, agent vs CJ ----------
qs = np.arange(-Q_PLOT, Q_PLOT + 1)
fig, axes = plt.subplots(1, len(TAU_FRACS), figsize=(4.2 * len(TAU_FRACS), 4), sharey=True)
for ax, frac in zip(axes, TAU_FRACS):
    m = max(1, int(round(frac * env.n_steps)))          # steps remaining
    k = env.n_steps - m                                 # step index
    ab, aa = agent.quotes(qs, k)
    cb, ca = cj.quotes(qs, m)
    ax.plot(qs, ab, "C0-", label="Agent bid")
    ax.plot(qs, aa, "C1-", label="Agent ask")
    ax.plot(qs, cb, "C0--", label="CJ bid")
    ax.plot(qs, ca, "C1--", label="CJ ask")
    ax.axhline(env.delta_max, color="grey", lw=0.8, ls=":")
    ax.set_title(f"T - t = {frac:g} T")
    ax.set_xlabel("Inventory q (before quoting)")
axes[0].set_ylabel("Offset from mid")
axes[0].legend(fontsize=8)
fig.suptitle("Learned quotes vs Cartea-Jaimungal optimum")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "quotes_vs_cj.png"), dpi=150)

# ---------- Plot 2: skew (ask - bid) heatmap, agent minus CJ ----------
Qh = 8
qh = np.arange(-Qh, Qh + 1)
ks = np.arange(env.n_steps)
Qg, Kg = np.meshgrid(qh, ks, indexing="ij")
ab, aa = agent.quotes(Qg, Kg)
cb, ca = cj.quotes(Qg, env.n_steps - Kg)
err = np.maximum(np.abs(ab - cb), np.abs(aa - ca))
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(err, aspect="auto", origin="lower", cmap="viridis",
               extent=[env.terminal_time, 0, -Qh - 0.5, Qh + 0.5])
ax.set_xlabel("Time remaining T - t")
ax.set_ylabel("Inventory q")
ax.set_title("Max |agent quote - CJ quote| over bid and ask")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "quote_error_heatmap.png"), dpi=150)

# ---------- Plot 3: objective and PnL distributions ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name in names:
    axes[0].hist(col(name, "objective"), bins=30, alpha=0.45, label=name)
    axes[1].hist(col(name, "pnl"), bins=30, alpha=0.45, label=name)
axes[0].set_title("Episode objective")
axes[1].set_title("Episode PnL (mark-to-market)")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "pnl_distribution.png"), dpi=150)

# ---------- Plot 4: inventory distribution over all steps ----------
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.arange(-20.5, 21.5, 1)
for name in names:
    ax.hist(np.concatenate(inv_samples[name]), bins=bins, alpha=0.45, density=True, label=name)
ax.set_xlabel("Inventory q")
ax.set_ylabel("Fraction of steps")
ax.set_title("Inventory distribution (first 50 eval episodes)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "inventory_distribution.png"), dpi=150)

print(f"\nPlots saved to {RESULTS_DIR}")
plt.show()
