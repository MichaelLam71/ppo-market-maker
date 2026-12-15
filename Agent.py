import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

from Trading_env import Env, run_episode

"""
PPO (Proximal Policy Optimization) for market making, benchmarked against Cartea-Jaimungal.
"""

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "NN_param")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CKPT_PATH = os.path.join(SAVE_DIR, "checkpoint.pth")

# ========== ENVIRONMENT CONFIG ==========
# phi = 0.01 makes the optimal skew too small to learn or to see (CJ beats a constant
# 1/kappa spread by ~2 per episode against ~19 of noise). phi = alpha = 0.1 gives a clear skew.
# Run `python cj.py` to see the optimal quotes and check delta_max sits well above them.
# reward_mode="expected" pays the expected fill edge instead of the realised one: same expected
# return, far lower variance (see Trading_env.py). With "spread" the agent was still 13 behind CJ
# after 300 iterations; with "expected" it was within ~2. Use "mtm" once adverse selection is added.
ENV_CONFIG = dict(phi=0.1, alpha=0.1, delta_min=0.0, delta_max=6.0, reward_mode="expected")

# ========== HYPERPARAMETERS ==========
HIDDEN = 128
actor_lr = 3e-4
critic_lr = 3e-4
steps = 2048              # ~2 episodes of 1000 steps per iteration
gamma = 1.0               # CJ objective is undiscounted; time remaining is in the observation
gae_lambda = 0.95
clip_eps = 0.2
num_epochs = 2
batch_size = 64
num_iterations = 1500
entropy_coef = 0.01
init_log_std = -1.0       # std ~0.37 in action units, ~1.1 in delta with the [0, 6] range
reward_scale = 0.01       # rewards are scaled for training only; episode returns are ~O(100)
eval_every = 25           # model selection on fixed seeds, deterministic policy
n_select_episodes = 100  # ~1 s per selection; 10 was noisy enough to pick lucky checkpoints
SELECT_SEED0 = 1_000_000  # selection seeds; Eval.py uses a disjoint range
TRAIN_SEED = 0


# ========== NEURAL NETWORKS ==========
class Actor(nn.Module):
    def __init__(self, inp, hidden, outp, init_log_std=0.0):
        super().__init__()
        self.fc1 = nn.Linear(inp, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, outp)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.tanh = nn.Tanh()
        self.log_std = nn.Parameter(torch.full((outp,), float(init_log_std)))

    def forward(self, state):
        x = self.tanh(self.norm1(self.fc1(state)))
        x = self.tanh(self.norm2(self.fc2(x)))
        mean = torch.tanh(self.fc3(x))
        return torch.distributions.Normal(mean, self.log_std.exp())


class Critic(nn.Module):
    def __init__(self, inp, hidden, outp):
        super().__init__()
        self.fc1 = nn.Linear(inp, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, outp)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.tanh = nn.Tanh()

    def forward(self, state):
        x = self.tanh(self.norm1(self.fc1(state)))
        x = self.tanh(self.norm2(self.fc2(x)))
        return self.fc3(x)


# ========== DETERMINISTIC POLICY AS A LOOKUP TABLE ==========
class TablePolicy:
    """The observation is a deterministic function of (q, step), so the deterministic policy can
    be evaluated once on the whole grid in a single batch. Identical to calling the actor each
    step, much faster, and the same table gives the quote-surface plots. Falls back to a forward
    pass if inventory leaves the grid."""

    def __init__(self, actor, env, q_max=40):
        self.actor, self.env, self.Q = actor, env, q_max
        qs = np.arange(-q_max, q_max + 1)
        ks = np.arange(env.n_steps)
        Qg, Kg = np.meshgrid(qs, ks, indexing="ij")
        obs = env.make_obs(Qg.ravel(), Kg.ravel())
        with torch.no_grad():
            mean = actor(torch.from_numpy(obs)).mean.numpy()
        bid, ask = env.action_to_offsets(mean)
        self.bid = bid.reshape(len(qs), env.n_steps)
        self.ask = ask.reshape(len(qs), env.n_steps)

    def quotes(self, q, step):
        return self.bid[np.asarray(q) + self.Q, step], self.ask[np.asarray(q) + self.Q, step]

    def __call__(self, env):
        q, k = env.inventory, env.step_count
        if abs(q) <= self.Q:
            return self.bid[q + self.Q, k], self.ask[q + self.Q, k]
        with torch.no_grad():
            mean = self.actor(torch.from_numpy(env.make_obs(q, k))).mean.numpy()
        return env.action_to_offsets(mean)


def select_score(actor, env_config):
    """Mean objective of the deterministic policy on fixed seeds (same seeds every time, so
    checkpoints are compared on identical price and fill paths)."""
    env = Env(**env_config)
    policy = TablePolicy(actor, env)
    return np.mean([run_episode(env, policy, SELECT_SEED0 + i)["objective"] for i in range(n_select_episodes)])


class Buffer:
    def __init__(self):
        self.clear()

    def store(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.states, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []


# ========== TRAINING ==========
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a PPO market maker.")
    parser.add_argument("--iterations", type=int, default=num_iterations)
    parser.add_argument("--epochs", type=int, default=num_epochs)
    parser.add_argument("--reward-mode", default=ENV_CONFIG["reward_mode"], choices=["mtm", "spread", "expected"])
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--out", default=None, help="output folder (default: NN_param/ and results/ next to this file)")
    args = parser.parse_args()
    num_iterations, num_epochs, TRAIN_SEED = args.iterations, args.epochs, args.seed
    ENV_CONFIG = dict(ENV_CONFIG, reward_mode=args.reward_mode)
    if args.out:
        SAVE_DIR = RESULTS_DIR = args.out
        CKPT_PATH = os.path.join(SAVE_DIR, "checkpoint.pth")

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.set_num_threads(1)     # small networks: one thread is fastest and leaves cores free
    torch.manual_seed(TRAIN_SEED)

    env = Env(seed=TRAIN_SEED, **ENV_CONFIG)
    actor = Actor(env.obs_dim, HIDDEN, 2, init_log_std)
    critic = Critic(env.obs_dim, HIDDEN, 1)
    buffer = Buffer()
    actor_optim = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_optim = torch.optim.Adam(critic.parameters(), lr=critic_lr)

    print("=== Starting Training ===")
    print(f"Env config: {env.config()}")
    """
    Training (num_iterations iterations)
    └── Each iteration:
        ├── Collect 2048 steps. The env persists across iterations (reset only on done),
        │   so each rollout continues the episode the previous one stopped in.
        ├── Compute advantages with GAE, bootstrapping from the true next observation
        ├── Train for num_epochs epochs of 32 mini-batches of 64
        └── Clear buffer
    """
    objective_history = []   # true CJ objective per completed (stochastic-policy) episode
    select_history = []      # (iteration, deterministic score on fixed seeds)
    best_score = -np.inf

    obs = env.reset()
    for iteration in range(num_iterations):
        frac = 1 - iteration / num_iterations
        for g in actor_optim.param_groups:
            g["lr"] = actor_lr * frac
        for g in critic_optim.param_groups:
            g["lr"] = critic_lr * frac

        # ----- Rollout -----
        for _ in range(steps):
            with torch.no_grad():
                obs_t = torch.from_numpy(obs)
                dist = actor(obs_t)
                sample = dist.sample()
                log_prob = dist.log_prob(sample).sum()
                value = critic(obs_t).squeeze()

            # Log-prob is of the unclipped sample; the env clips. Standard for Gaussian PPO.
            next_obs, reward, done, info = env.step(sample.numpy())
            buffer.store(state=obs, action=sample, log_prob=log_prob,
                         reward=reward * reward_scale, value=value.item(), done=done)
            if done:
                objective_history.append(env.stats["objective"])
                obs = env.reset()
            else:
                obs = next_obs

        # Bootstrap from the state AFTER the last stored step. If that step ended the episode,
        # obs is already a fresh reset state, so there is nothing to bootstrap.
        with torch.no_grad():
            last_value = 0.0 if buffer.dones[-1] else critic(torch.from_numpy(obs)).item()

        # ----- GAE -----
        # done at T is a genuine terminal (finite horizon, time is observed), so V = 0 beyond it.
        values = np.array(buffer.values, dtype=np.float64)
        rewards = np.array(buffer.rewards, dtype=np.float64)
        dones = np.array(buffer.dones, dtype=bool)
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for i in reversed(range(len(rewards))):
            if dones[i]:
                next_value, gae = 0.0, 0.0
            elif i == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[i + 1]
            delta = rewards[i] + gamma * next_value - values[i]
            gae = delta + gamma * gae_lambda * gae
            advantages[i] = gae

        returns = advantages + values
        explained_var = 1 - np.var(returns - values) / (np.var(returns) + 1e-12)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states = torch.from_numpy(np.array(buffer.states))
        actions = torch.stack(buffer.actions)
        old_log_probs = torch.stack(buffer.log_probs)
        dataset = TensorDataset(states, actions, old_log_probs,
                                torch.tensor(advantages, dtype=torch.float32),
                                torch.tensor(returns, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # ----- PPO update -----
        for epoch in range(num_epochs):
            for b_states, b_actions, b_logp, b_adv, b_ret in loader:
                new_dist = actor(b_states)
                new_logp = new_dist.log_prob(b_actions).sum(-1)
                ratio = torch.exp(new_logp - b_logp)
                clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
                actor_loss = -torch.min(ratio * b_adv, clipped * b_adv).mean()
                entropy = new_dist.entropy().sum(-1).mean()
                actor_loss = actor_loss - entropy_coef * entropy

                critic_loss = ((critic(b_states).squeeze(-1) - b_ret) ** 2).mean()

                actor_optim.zero_grad()
                critic_optim.zero_grad()
                actor_loss.backward()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=0.5)
                actor_optim.step()
                critic_optim.step()

        buffer.clear()

        # ----- Logging and model selection -----
        if iteration % 10 == 0:
            avg = np.mean(objective_history[-10:]) if objective_history else float("nan")
            print(f"Iter {iteration:4d} | objective (last 10 eps) {avg:8.2f} | "
                  f"log_std {actor.log_std.data.numpy().round(3)} | expl var {explained_var:.3f} | "
                  f"critic {critic_loss.item():.4f} | actor {actor_loss.item():.4f} | "
                  f"ratio {ratio.min().item():.3f}/{ratio.max().item():.3f}")

        if iteration % eval_every == 0 or iteration == num_iterations - 1:
            actor.eval()
            score = select_score(actor, env.config())
            actor.train()
            select_history.append((iteration, score))
            tag = ""
            if score > best_score:
                best_score = score
                torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(),
                                env_config=env.config(), hidden=HIDDEN,
                                iteration=iteration, select_score=float(score)), CKPT_PATH)
                tag = "  <- saved"
            print(f"   [select] iter {iteration} deterministic objective on fixed seeds: {score:.2f}{tag}")

    # ----- Training curve -----
    fig, ax = plt.subplots(figsize=(10, 5))
    window = 20
    if len(objective_history) >= window:
        smoothed = np.convolve(objective_history, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window - 1, len(objective_history)), smoothed, label=f"Stochastic policy ({window}-ep avg)")
    it, sc = zip(*select_history)
    ax.plot(np.array(it) * steps / env.n_steps, sc, "o-", ms=3, label="Deterministic policy, fixed seeds")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Objective (PnL - running - terminal penalty)")
    ax.set_title("PPO market maker: training")
    ax.legend()
    fig.savefig(os.path.join(RESULTS_DIR, "training_curve.png"), dpi=150, bbox_inches="tight")
    print(f"Best selection score {best_score:.2f}. Checkpoint: {CKPT_PATH}")
