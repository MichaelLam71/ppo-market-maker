import numpy as np
import gymnasium as gym


class Env:
    """
    Market-making environment (Cartea-Jaimungal setting).

    Dynamics
    - Mid price: arithmetic Brownian motion, dS = sigma dW.
    - Each step, each side fills independently with probability A * exp(-kappa * delta) * dt.
    - Unit order size. Optional inventory cap: at |q| = max_inventory the side that would
      push inventory further is not quoted.

    Objective (what CJ optimise, and what `objective` in the episode stats measures)
        X_T + q_T S_T - alpha q_T^2 - phi * integral(q_t^2 dt)

    Reward modes (all have the same EXPECTED return under these dynamics)
    - "mtm":      change in mark-to-market wealth - running penalty  (original reward)
    - "spread":   fill edge vs mid - running penalty. Drops q * dS, which has zero mean
                  because q is set before dS is drawn and the mid is a martingale.
    - "expected": expected fill edge A e^{-kappa delta} dt * delta - running penalty.
                  Lowest variance, but the most engineered.
    Use "mtm" as soon as you add drift or adverse selection: q * dS then carries signal.
    """

    def __init__(self, sigma=0.5, dt=0.01, A=10.0, kappa=0.5, n_steps=1000,
                 initial_price=100.0, phi=0.1, alpha=0.1,
                 delta_min=0.0, delta_max=6.0, max_inventory=None,
                 reward_mode="spread", q_scale=10.0, seed=None):
        assert sigma > 0 and dt > 0 and kappa > 0
        assert reward_mode in ("mtm", "spread", "expected")
        assert A * np.exp(-kappa * delta_min) * dt <= 1.0, "fill probability > 1: reduce dt or raise delta_min"

        self.sigma, self.dt, self.A, self.kappa = sigma, dt, A, kappa
        self.n_steps = n_steps
        self.terminal_time = n_steps * dt
        self.initial_price = initial_price
        self.phi, self.alpha = phi, alpha
        self.delta_min, self.delta_max = delta_min, delta_max
        self.max_inventory = max_inventory
        self.reward_mode = reward_mode
        self.q_scale = q_scale
        self._seed = seed
        self._seed_rng = np.random.default_rng(seed)  # draws episode seeds when none is given

        # Interface (gymnasium-style spaces)
        self.obs_dim = 2
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

        self.reset()

    def config(self):
        """Constructor arguments, saved with checkpoints so Eval rebuilds the identical env."""
        return dict(sigma=self.sigma, dt=self.dt, A=self.A, kappa=self.kappa, n_steps=self.n_steps,
                    initial_price=self.initial_price, phi=self.phi, alpha=self.alpha,
                    delta_min=self.delta_min, delta_max=self.delta_max,
                    max_inventory=self.max_inventory, reward_mode=self.reward_mode,
                    q_scale=self.q_scale)

    # ---------- observation and action mapping ----------

    def make_obs(self, q, step_count):
        """Optimal quotes depend only on (q, T - t) here, so that is all the agent sees.
        Works on scalars or numpy arrays."""
        q = np.asarray(q, dtype=np.float64)
        tau_frac = (self.n_steps - np.asarray(step_count, dtype=np.float64)) / self.n_steps
        q, tau_frac = np.broadcast_arrays(q, tau_frac)
        return np.stack([q / self.q_scale, tau_frac], axis=-1).astype(np.float32)

    def action_to_offsets(self, action):
        """Map action in [-1, 1]^2 to (bid_offset, ask_offset) in [delta_min, delta_max].
        Works on a single action or a batch (last axis = 2)."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d = self.delta_min + (a + 1.0) * 0.5 * (self.delta_max - self.delta_min)
        return d[..., 0], d[..., 1]

    # ---------- episode control ----------

    def reset(self, seed=None):
        if seed is None:
            seed = int(self._seed_rng.integers(0, 2**31 - 1))
        self.episode_seed = seed
        # Separate streams for prices and fills. Every step draws exactly one normal and two
        # uniforms whatever the policy does, so two policies run on the same seed see the same
        # price path and the same fill uniforms (common random numbers for paired comparisons).
        self.price_rng = np.random.default_rng([seed, 0])
        self.fill_rng = np.random.default_rng([seed, 1])

        self.S = float(self.initial_price)
        self.cash = 0.0
        self.inventory = 0
        self.step_count = 0
        self.done = False
        self.stats = dict(objective=0.0, edge=0.0, inv_pnl=0.0, running_penalty=0.0,
                          terminal_penalty=0.0, fills=0, train_reward=0.0)
        return self.make_obs(self.inventory, self.step_count)

    @property
    def time(self):
        return self.step_count * self.dt

    def step(self, action):
        bid_offset, ask_offset = self.action_to_offsets(action)
        return self.step_offsets(float(bid_offset), float(ask_offset))

    def step_offsets(self, bid_offset, ask_offset):
        """Step with raw offsets. Baselines (CJ, constant spread) call this directly so they are
        not constrained by the agent's action range."""
        assert not self.done, "call reset() before stepping a finished episode"
        S_old, q_old = self.S, self.inventory

        can_bid = self.max_inventory is None or q_old < self.max_inventory
        can_ask = self.max_inventory is None or q_old > -self.max_inventory
        p_bid = min(self.A * np.exp(-self.kappa * bid_offset) * self.dt, 1.0) if can_bid else 0.0
        p_ask = min(self.A * np.exp(-self.kappa * ask_offset) * self.dt, 1.0) if can_ask else 0.0

        u_bid, u_ask = self.fill_rng.random(2)
        bid_fill, ask_fill = u_bid < p_bid, u_ask < p_ask

        edge = 0.0
        if bid_fill:
            self.inventory += 1
            self.cash -= S_old - bid_offset
            edge += bid_offset
        if ask_fill:
            self.inventory -= 1
            self.cash += S_old + ask_offset
            edge += ask_offset

        Z = self.price_rng.standard_normal()
        self.S = S_old + self.sigma * np.sqrt(self.dt) * Z
        self.step_count += 1

        q = self.inventory
        inv_pnl = q * (self.S - S_old)
        running_penalty = self.phi * q**2 * self.dt

        if self.reward_mode == "mtm":
            reward = edge + inv_pnl - running_penalty
        elif self.reward_mode == "spread":
            reward = edge - running_penalty
        else:  # "expected"
            reward = p_bid * bid_offset + p_ask * ask_offset - running_penalty

        terminal_penalty = 0.0
        if self.step_count >= self.n_steps:
            terminal_penalty = self.alpha * q**2
            reward -= terminal_penalty
            self.done = True

        st = self.stats
        st["edge"] += edge
        st["inv_pnl"] += inv_pnl
        st["running_penalty"] += running_penalty
        st["terminal_penalty"] += terminal_penalty
        st["objective"] += edge + inv_pnl - running_penalty - terminal_penalty
        st["fills"] += int(bid_fill) + int(ask_fill)
        st["train_reward"] += reward

        obs = self.make_obs(q, self.step_count)
        info = dict(edge=edge, inv_pnl=inv_pnl, bid_fill=bid_fill, ask_fill=ask_fill)
        return obs, reward, self.done, info


def run_episode(env, policy, seed, record=False):
    """Run one full episode. policy(env) -> (bid_offset, ask_offset), reading env.inventory and
    env.step_count. Returns episode metrics, plus per-step paths if record=True."""
    env.reset(seed=seed)
    wealth, peak, max_dd = 0.0, 0.0, 0.0
    path = dict(q=[], step=[], bid=[], ask=[]) if record else None
    abs_q_sum, max_abs_q = 0.0, 0

    while not env.done:
        q_before, k = env.inventory, env.step_count
        bid, ask = policy(env)
        _, _, _, info = env.step_offsets(float(bid), float(ask))

        wealth += info["edge"] + info["inv_pnl"]       # mark-to-market PnL path
        peak = max(peak, wealth)
        max_dd = max(max_dd, peak - wealth)
        abs_q_sum += abs(env.inventory)
        max_abs_q = max(max_abs_q, abs(env.inventory))
        if record:
            path["q"].append(q_before); path["step"].append(k)
            path["bid"].append(bid); path["ask"].append(ask)

    out = dict(env.stats)
    out.update(pnl=out["edge"] + out["inv_pnl"],          # terminal MTM PnL, before penalties
               max_drawdown=max_dd, mean_abs_q=abs_q_sum / env.n_steps,
               max_abs_q=max_abs_q, q_T=env.inventory)
    if record:
        out["path"] = {k: np.array(v) for k, v in path.items()}
    return out
