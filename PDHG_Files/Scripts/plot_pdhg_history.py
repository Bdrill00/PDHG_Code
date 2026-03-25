import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Plots")


def _safe_array(history, key):
    if key not in history:
        return np.array([])
    return np.asarray(history[key])


def _plot_scalar_series(iterations, values, title, y_label, output_path):
    if len(values) == 0:
        return
    plt.figure(figsize=(9, 5))
    plt.plot(iterations, values, linewidth=1.7)
    plt.xlabel("Iteration")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _plot_vector_component(iterations, vectors, component, title, y_label, output_path):
    vec_arr = np.asarray(vectors)
    if vec_arr.ndim != 2 or vec_arr.shape[1] <= component:
        return

    plt.figure(figsize=(9, 5))
    plt.plot(iterations, vec_arr[:, component], linewidth=1.7)
    plt.xlabel("Iteration")
    plt.ylabel(y_label)
    plt.title(f"{title} (component {component})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_pdhg_history(history, output_dir=DEFAULT_OUTPUT_DIR, primal_component=0, dual_component=0):
    """Plot PDHG iteration history stored as list-based dictionary entries."""
    if not history:
        print("plot_pdhg_history: history is empty; skipping plots.")
        return

    if not os.path.isabs(output_dir):
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_dir)

    os.makedirs(output_dir, exist_ok=True)

    iterations = _safe_array(history, "iteration")
    if iterations.size == 0:
        iterations = np.arange(len(history.get("lagrangian", [])))

    lagrangian = _safe_array(history, "lagrangian")
    eq_residual = _safe_array(history, "eq_residual")
    ineq_violation = _safe_array(history, "ineq_violation")
    step_norm = _safe_array(history, "step_norm")

    _plot_scalar_series(
        iterations,
        lagrangian,
        "Lagrangian per Iteration",
        "Lagrangian",
        os.path.join(output_dir, "history_lagrangian.png"),
    )
    _plot_scalar_series(
        iterations,
        eq_residual,
        "Equality Residual per Iteration",
        "||Ax - b||",
        os.path.join(output_dir, "history_eq_residual.png"),
    )
    _plot_scalar_series(
        iterations,
        ineq_violation,
        "Inequality Violation per Iteration",
        "max(0, Ahat x - bhat)",
        os.path.join(output_dir, "history_ineq_violation.png"),
    )
    _plot_scalar_series(
        iterations,
        step_norm,
        "Primal Step Norm per Iteration",
        "||x(k+1)-x(k)||",
        os.path.join(output_dir, "history_step_norm.png"),
    )

    _plot_vector_component(
        iterations,
        history.get("primal_x", []),
        primal_component,
        "Primal Variable Trajectory",
        "x",
        os.path.join(output_dir, f"history_primal_x_{primal_component}.png"),
    )
    _plot_vector_component(
        iterations,
        history.get("dual_lambda", []),
        dual_component,
        "Dual Lambda Trajectory",
        "lambda",
        os.path.join(output_dir, f"history_dual_lambda_{dual_component}.png"),
    )
    _plot_vector_component(
        iterations,
        history.get("dual_mew", []),
        dual_component,
        "Dual Mew Trajectory",
        "mew",
        os.path.join(output_dir, f"history_dual_mew_{dual_component}.png"),
    )

    print(f"Saved PDHG history plots to: {output_dir}")
