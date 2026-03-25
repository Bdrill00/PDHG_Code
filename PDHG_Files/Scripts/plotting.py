import matplotlib.pyplot as plt
import numpy as np
import os


def plot_convergence(stp):
    output_dir = "PDHG_Files/Plots"
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(stp["Lagrangian"]) + 1),
        np.array(stp["Lagrangian"]),
        marker="o",
        linestyle="-",
    )
    plt.xlabel("Iteration")
    plt.ylabel("Lagrangian Value")
    plt.title("Convergence of Lagrangian")
    plt.ticklabel_format(style="plain", axis="both")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lagrangian_output.png"))  # save figure to file
    print("Convergence plot saved as 'lagrangian_output.png'")

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(0, stp["del_lam"].shape[0]),
        np.array(stp["del_lam"]),
        marker="o",
        linestyle="-",
    )
    plt.xlabel("Iteration")
    plt.ylabel("Change in Lambda")
    plt.title("Convergence of Lambda")
    plt.ticklabel_format(style="plain", axis="both")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "Delta_Lambda.png"))  # save figure to file
    print("Convergence plot saved as 'Delta_Lambda.png'")

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(0, stp["del_mew"].shape[0]),
        np.array(stp["del_mew"]),
        marker="o",
        linestyle="-",
    )
    plt.xlabel("Iteration")
    plt.ylabel("Change in Mew")
    plt.title("Convergence of Mu")
    plt.ticklabel_format(style="plain", axis="both")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "Delta_Mew.png"))  # save figure to file
    print("Convergence plot saved as 'Delta_Mew.png'")

    plt.figure(figsize=(8, 5))
    # plt.plot(range(1, len(x_value)+1), np.array(x_value), marker='o', linestyle='-', label='optimal Zra')
    plt.plot(
        range(1, stp["x_value"].shape[0]),
        np.array(stp["x_value"]),
        marker="x",
        linestyle="-",
        label="tighter Lb",
    )
    # plt.plot(range(1,len(lowerzr)+1), lowerzr, marker='x', linestyle='-', label='lb on Zra')
    plt.xlabel("Iteration")
    plt.ylabel("Value of Zra")
    plt.title("Solution of X per iteration")
    ax = plt.gca()
    ax.ticklabel_format(style="plain", axis="y")
    ax.yaxis.get_major_formatter().set_useOffset(False)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    print(stp["x_value"].shape[0] - 1)

    # print(Lag)
    plt.savefig(os.path.join(output_dir, "better_x.png"))  # save figure to file
