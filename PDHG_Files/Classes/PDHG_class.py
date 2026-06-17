import time

import jax
import jax.numpy as jnp

class PDHG:
    def __init__(self, c2, A2, C2, b2, d2, xl2, xu2, c0, alpha):
        self.n_Vars = 5
        self.c2 = jnp.asarray(c2)
        self.A2 = jnp.asarray(A2)
        self.C2 = jnp.asarray(C2)
        self.b2 = jnp.asarray(b2).reshape(-1)
        self.d2 = jnp.asarray(d2).reshape(-1)
        self.xl2 = jnp.asarray(xl2).reshape(-1)
        self.xu2 = jnp.asarray(xu2).reshape(-1)
        self.x = jnp.zeros_like(self.c2)
        self.lam = jnp.zeros((self.A2.shape[0],), dtype=self.c2.dtype)
        self.mu = jnp.zeros((self.C2.shape[0],), dtype=self.c2.dtype)
        self.mu1 = jnp.zeros_like(self.c2)
        self.mu2 = jnp.zeros_like(self.c2)
        self.mu3 = 0
        self.etar = 0.05
        self.etap = 0.05
        self.etad = 0.05
        self.n_its = 70000
        self.pr_hist = jnp.zeros((self.n_its,), dtype=self.c2.dtype)
        self.L_hist = jnp.zeros((self.n_its,), dtype=self.c2.dtype)
        self.D_hist = jnp.zeros((self.n_its,), dtype=self.c2.dtype)
        self.PV_hist = jnp.zeros((self.x.shape[0], self.n_its), dtype=self.c2.dtype)
        self.DV_1_hist = jnp.zeros((self.lam.shape[0], self.n_its), dtype=self.c2.dtype)
        self.ones = jnp.ones_like(self.xu2)
        self.c0 = c0
        self.alpha = alpha


    @staticmethod
    def _run_solver(problem_data, n_its, n_vars, fixed_count=6):
        c2, A2, C2, b2, d2, xl2, xu2, alpha, etar0, etap0, etad0 = problem_data
        c2 = jnp.asarray(c2)
        A2 = jnp.asarray(A2)
        C2 = jnp.asarray(C2)
        b2 = jnp.asarray(b2).reshape(-1)
        d2 = jnp.asarray(d2).reshape(-1)
        xl2 = jnp.asarray(xl2).reshape(-1)
        xu2 = jnp.asarray(xu2).reshape(-1)
        alpha = jnp.asarray(alpha, dtype=c2.dtype)
        x0 = jnp.zeros_like(c2)
        lam0 = jnp.zeros((A2.shape[0],), dtype=c2.dtype)
        mu0 = jnp.zeros((C2.shape[0],), dtype=c2.dtype)
        mu10 = jnp.zeros_like(c2)
        mu20 = jnp.zeros_like(c2)

        def scan_step(carry, _):
            x, lam, mu, mu1, mu2, etar, etap, etad = carry

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2
            primal_residual = A2 @ x - b2
            x = x - etap * gradient - etar * (2.0 * (A2.T @ primal_residual))
            x = jnp.clip(x, xl2, xu2)
            constrained_prefix = min(fixed_count, b2.shape[0], x.shape[0])
            x = x.at[:constrained_prefix].set(b2[:constrained_prefix])

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2
            lam = lam + etad * (A2 @ x - b2) - etar * 2.0 * (A2 @ gradient)
            mu = mu + etad * (C2 @ x - d2) - etar * 2.0 * (C2 @ gradient)
            mu = jnp.maximum(mu, 0.0)

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2
            mu1 = mu1 + etad * (xl2 - x) + etar * 2.0 * gradient
            mu1 = jnp.maximum(mu1, 0.0)

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2
            mu2 = mu2 + etad * (x - xu2) - etar * 2.0 * gradient
            mu2 = jnp.maximum(mu2, 0.0)

            inequality_residual = jnp.maximum(C2 @ x - d2, 0.0)
            pr = jnp.linalg.norm(A2 @ x - b2) + jnp.linalg.norm(inequality_residual)
            dual_gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2

            term0 = -lam @ b2
            term1 = -mu @ d2
            term2 = mu1 @ xl2
            term3 = -mu2 @ xu2
            term4 = -etad * jnp.linalg.norm(dual_gradient, ord=2) ** 2

            metrics = (
                pr,
                (c2 @ x) / alpha,
                (term0 + term1 + term2 + term3 + term4) / alpha,
                x,
                lam,
            )

            decay = 1.0 - 1e-6
            next_carry = (x, lam, mu, mu1, mu2, etar * decay, etap * decay, etad * decay)
            return next_carry, metrics

        initial_state = (
            x0,
            lam0,
            mu0,
            mu10,
            mu20,
            jnp.asarray(etar0, dtype=c2.dtype),
            jnp.asarray(etap0, dtype=c2.dtype),
            jnp.asarray(etad0, dtype=c2.dtype),
        )
        final_state, history = jax.lax.scan(scan_step, initial_state, None, length=n_its)
        x, lam, mu, mu1, mu2, etar, etap, etad = final_state
        pr_hist, L_hist, D_hist, pv_hist, dv_1_hist = history
        idx = jnp.linspace(0, x.shape[0] - 1, n_vars, dtype=jnp.int32)
        return x, lam, mu, mu1, mu2, etar, etap, etad, pr_hist, L_hist, D_hist, pv_hist.T, dv_1_hist.T, idx

    def solve(self,):
        t_pdhg_start = time.perf_counter()
        result = self._run_solver(
            (
                self.c2,
                self.A2,
                self.C2,
                self.b2,
                self.d2,
                self.xl2,
                self.xu2,
                self.alpha,
                self.etar,
                self.etap,
                self.etad,
            ),
            self.n_its,
            self.n_Vars,
        )
        (
            self.x,
            self.lam,
            self.mu,
            self.mu1,
            self.mu2,
            self.etar,
            self.etap,
            self.etad,
            self.pr_hist,
            self.L_hist,
            self.D_hist,
            self.PV_hist,
            self.DV_1_hist,
            self.idx,
        ) = result

        # Choose representative primal variable indices for plotting trajectories.
        jax.block_until_ready((self.x, self.pr_hist, self.L_hist, self.D_hist, self.PV_hist, self.DV_1_hist))
        n_iters_run = self.n_its

        t_pdhg_end = time.perf_counter()
        t_pdhg = t_pdhg_end - t_pdhg_start
        print(f"\nPDHG wall time: {t_pdhg:.4f} s")
        return self.x, self.L_hist, self.D_hist, self.PV_hist, self.DV_1_hist, self.pr_hist, t_pdhg, self.n_its, self.idx, n_iters_run
    
    @staticmethod
    def _run_solver_final(problem_data, n_its, fixed_count=6):
        c2, A2, C2, b2, d2, xl2, xu2, alpha, etar0, etap0, etad0 = problem_data
        c2 = jnp.asarray(c2)
        g2 = jnp.zeros_like(c2)
        g2 = g2.at[27:30].set(1)
        A2 = jnp.asarray(A2)
        C2 = jnp.asarray(C2)
        b2 = jnp.asarray(b2).reshape(-1)
        d2 = jnp.asarray(d2).reshape(-1)
        xl2 = jnp.asarray(xl2).reshape(-1)
        xu2 = jnp.asarray(xu2).reshape(-1)

        x0 = jnp.zeros_like(c2)
        lam0 = jnp.zeros((A2.shape[0],), dtype=c2.dtype)
        mu0 = jnp.zeros((C2.shape[0],), dtype=c2.dtype)
        mu10 = jnp.zeros_like(c2)
        mu20 = jnp.zeros_like(c2)
        mu30 = 0

        def step(_, state):
            x, lam, mu, mu1, mu2, mu3, etar, etap, etad = state

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2 #+ mu3*g2
            primal_residual = A2 @ x - b2
            
            x = x - etap * gradient - etar * (2.0 * (A2.T @ primal_residual))
            x = jnp.clip(x, xl2, xu2)
            constrained_prefix = min(fixed_count, b2.shape[0], x.shape[0])
            x = x.at[:constrained_prefix].set(b2[:constrained_prefix])

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2 #+ mu3*g2
            lam = lam + etad * (A2 @ x - b2) - etar * 2.0 * (A2 @ gradient)
            mu = mu + etad * (C2 @ x - d2) - etar * 2.0 * (C2 @ gradient)
            mu = jnp.maximum(mu, 0.0)

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2 #+ mu3*g2
            mu1 = mu1 + etad * (xl2 - x) + etar * 2.0 * gradient
            mu1 = jnp.maximum(mu1, 0.0)

            gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2 #+ mu3*g2
            mu2 = mu2 + etad * (x - xu2) - etar * 2.0 * gradient
            mu2 = jnp.maximum(mu2, 0.0)
            
            # gradient = c2 + A2.T @ lam + C2.T @ mu - mu1 + mu2 + mu3*g2
            # mu3 = mu3 + etad * (g2.T @ x + 13.9559) - etar * 2.0 * (g2.T @ gradient)
            # mu3 = jnp.maximum(mu3, 0.0)
            
            decay = 1.0 - 1e-6
            return (x, lam, mu, mu1, mu2, mu3, etar * decay, etap * decay, etad * decay)

        final_state = jax.lax.fori_loop(
            0,
            n_its,
            step,
            (
                x0,
                lam0,
                mu0,
                mu10,
                mu20,
                mu30,
                jnp.asarray(etar0, dtype=c2.dtype),
                jnp.asarray(etap0, dtype=c2.dtype),
                jnp.asarray(etad0, dtype=c2.dtype),
            ),
        )
        x, *_ = final_state
        return x

    @staticmethod
    def solve_batch(c2, A2, C2, b2, d2, xl2, xu2, alpha, n_its=70000, n_vars=5, etar=0.05, etap=0.05, etad=0.05):
        alpha = jnp.asarray(alpha)
        batch_size = c2.shape[0]
        etar = jnp.broadcast_to(jnp.asarray(etar, dtype=alpha.dtype), (batch_size,))
        etap = jnp.broadcast_to(jnp.asarray(etap, dtype=alpha.dtype), (batch_size,))
        etad = jnp.broadcast_to(jnp.asarray(etad, dtype=alpha.dtype), (batch_size,))
        problem_batch = (c2, A2, C2, b2, d2, xl2, xu2, alpha, etar, etap, etad)
        return jax.vmap(lambda args: PDHG._run_solver(args, n_its, n_vars))(problem_batch)

    @staticmethod
    def solve_batch_final(c2, A2, C2, b2, d2, xl2, xu2, alpha, n_its=70000, etar=0.05, etap=0.05, etad=0.05):
        alpha = jnp.asarray(alpha)
        batch_size = c2.shape[0]
        etar = jnp.broadcast_to(jnp.asarray(etar, dtype=alpha.dtype), (batch_size,))
        etap = jnp.broadcast_to(jnp.asarray(etap, dtype=alpha.dtype), (batch_size,))
        etad = jnp.broadcast_to(jnp.asarray(etad, dtype=alpha.dtype), (batch_size,))
        problem_batch = (c2, A2, C2, b2, d2, xl2, xu2, alpha, etar, etap, etad)
        return jax.vmap(lambda args: PDHG._run_solver_final(args, n_its))(problem_batch)