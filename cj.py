import numpy as np


class CJSolution:
    """
    Cartea-Jaimungal optimal market making with running inventory penalty phi and terminal
    penalty alpha (Cartea, Jaimungal & Penalva, "Algorithmic and High-Frequency Trading", ch. 10).

    With fill intensity A exp(-kappa delta), the value function is X + qS + h(t, q), and
    h = (1/kappa) log(omega), where omega solves the LINEAR system

        d omega / d tau = M omega,   omega(tau=0, q) = exp(-kappa alpha q^2),   tau = T - t
        M[q, q]   = -kappa phi q^2
        M[q, q+1] = M[q, q-1] = A / e

    Optimal offsets:
        bid delta(tau, q) = 1/kappa - (h(q+1) - h(q))
        ask delta(tau, q) = 1/kappa - (h(q-1) - h(q))

    The inventory grid [-Q, Q] is exact for an inventory cap of Q (the side that would leave the
    grid is not quoted). Without a cap, pick Q large enough that the boundary is never reached.

    Numerics: omega is propagated one env step at a time with P = exp(M dt). M + cI is entrywise
    non-negative, so P is computed from a Taylor series with only non-negative terms (no
    cancellation, accurate even where omega is tiny), and omega is renormalised every step.
    """

    def __init__(self, A, kappa, phi, alpha, dt, n_steps, q_max=40):
        self.A, self.kappa, self.phi, self.alpha = A, kappa, phi, alpha
        self.dt, self.n_steps, self.Q = dt, n_steps, q_max
        qs = np.arange(-q_max, q_max + 1)
        self.qs = qs
        n = len(qs)

        M = np.diag(-kappa * phi * qs.astype(float) ** 2)
        M += (A / np.e) * (np.eye(n, k=1) + np.eye(n, k=-1))
        c = -M.diagonal().min()
        B = (M + c * np.eye(n)) * dt                      # entrywise non-negative
        P, term = np.eye(n), np.eye(n)
        for k in range(1, 60):
            term = term @ B / k
            P += term
            if term.max() < 1e-18 * P.max():
                break
        P *= np.exp(-c * dt)

        # h_tab[m, i] = h at m steps remaining (tau = m dt), inventory qs[i], up to an additive
        # constant per m that cancels in quote differences; log_scale restores it for the value.
        omega = np.exp(-kappa * alpha * qs.astype(float) ** 2)
        log_scale = 0.0
        h_tab = np.empty((n_steps + 1, n))
        h_tab[0] = -alpha * qs.astype(float) ** 2        # exact; log(omega) underflows for large alpha*q^2
        for m in range(1, n_steps + 1):
            omega = P @ omega
            s = omega.max()
            omega /= s
            log_scale += np.log(s)
            omega = np.maximum(omega, np.finfo(float).tiny)  # floor: only far, unreachable inventories underflow
            h_tab[m] = (np.log(omega) + log_scale) / kappa
        self.h = h_tab

        dh_up = np.full_like(h_tab, -np.inf)              # h(q+1) - h(q); -inf at q = Q (no bid)
        dh_dn = np.full_like(h_tab, -np.inf)              # h(q-1) - h(q); -inf at q = -Q (no ask)
        dh_up[:, :-1] = h_tab[:, 1:] - h_tab[:, :-1]
        dh_dn[:, 1:] = h_tab[:, :-1] - h_tab[:, 1:]
        self.bid = 1.0 / kappa - dh_up                    # +inf where that side is not quoted
        self.ask = 1.0 / kappa - dh_dn
        self.out_of_grid = 0

    @classmethod
    def from_env(cls, env, q_max=40):
        if env.max_inventory is not None:
            q_max = env.max_inventory
        return cls(env.A, env.kappa, env.phi, env.alpha, env.dt, env.n_steps, q_max)

    def value(self, q=0):
        """Expected objective (excluding initial cash and q S) from t = 0 with inventory q."""
        return self.h[self.n_steps, q + self.Q]

    def quotes(self, q, steps_remaining):
        """Optimal (bid_offset, ask_offset); q and steps_remaining may be numpy arrays."""
        i = np.asarray(q) + self.Q
        m = np.asarray(steps_remaining)
        return self.bid[m, i], self.ask[m, i]

    def policy(self, env):
        """Policy interface for run_episode: reads the env's state before the step."""
        q = env.inventory
        if abs(q) > self.Q:
            self.out_of_grid += 1
            q = int(np.clip(q, -self.Q, self.Q))
        return self.quotes(q, env.n_steps - env.step_count)


if __name__ == "__main__":
    # Print the optimal quote table for the default env parameters.
    from Trading_env import Env
    env = Env()
    cj = CJSolution.from_env(env)
    print(f"phi={env.phi}, alpha={env.alpha}, A={env.A}, kappa={env.kappa}, T={env.terminal_time}")
    print(f"Value from q=0: {cj.value(0):.3f}")
    for frac in [1.0, 0.5, 0.1, 0.01]:
        m = int(round(frac * env.n_steps))
        row = "  ".join(f"q={q:+d}: {cj.quotes(q, m)[0]:.2f}/{cj.quotes(q, m)[1]:.2f}" for q in [-6, -3, 0, 3, 6])
        print(f"T-t = {frac:>4} T  (bid/ask)  {row}")
