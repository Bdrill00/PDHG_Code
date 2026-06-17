import jax.numpy as jnp

from Scripts.Test_solvers import solve_lp


def preconditioner(c, c0, A, b, C, d, g, h, xl, xu):
    c = jnp.asarray(c).reshape(-1)
    A = jnp.asarray(A)
    b = jnp.asarray(b).reshape(-1)
    C = jnp.asarray(C)
    d = jnp.asarray(d).reshape(-1)
    g = jnp.asarray(g).reshape(-1)
    h = jnp.asarray(h).reshape(-1)
    xl = jnp.asarray(xl).reshape(-1)
    xu = jnp.asarray(xu).reshape(-1)

    # Three part preconditioning: 1) scale the bounds on x to -1 < x < +1
    mu_x = 0.5 * (xu + xl)
    Ms_x = jnp.diag(0.5 * (xu - xl))

    c0 = jnp.dot(c, mu_x)
    c1 = Ms_x @ c
    A1 = A @ Ms_x
    b1 = b - A @ mu_x

    if g is not None:
        g = jnp.asarray(g).reshape(-1)
        if g.shape[0] != c.shape[0]:
            raise ValueError(
                f"g length mismatch: expected {c.shape[0]}, got {g.shape[0]}"
            )
        h = jnp.asarray(h, dtype=c.dtype).reshape(())
        C_aug = jnp.vstack([C, g[None, :]])
        d_aug = jnp.concatenate([d, jnp.asarray([-h], dtype=d.dtype)])
    else:
        C_aug = C
        d_aug = d

    C1 = C_aug @ Ms_x
    d1 = d_aug - C_aug @ mu_x

    xl1 = -jnp.ones_like(xl)
    xu1 = jnp.ones_like(xl)
    # obj1,xsol = solve_lp(c1, c0, A1, b1, C1, d1, xl1, xu1)

    # 2) Do a left-diagonal scaling of all constraint matrices
    # 3) Also, scale the objective function vector to 1
    alpha = 1.0 / jnp.max(c1)
    Da = jnp.diag(1.0 / jnp.max(jnp.abs(A1), axis=1))
    Dc = jnp.diag(1.0 / jnp.max(jnp.abs(C1), axis=1))

    c2 = c1 * alpha
    A2 = Da@A1
    b2 = Da@b1   
    C2 = Dc@C1
    d2 = Dc@d1
    xl2 = xl1
    xu2 = xu1
    return c2, c0, A2, b2, C2, d2, xl2, xu2, alpha