import argparse
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# This script reads miluphcuda HDF5 output and plots 2D slices of the numerical operator and its pointwise error
# , along with computing L2 and Linf norms for all, bulk, and boundary particles.
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Plot 2D error slices and compute L2/Linf norms from miluphcuda HDF5 output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-f", "--file", type=str, required=True,
                   help="Path to miluphcuda HDF5 file (e.g. patch.0001.h5).")
    p.add_argument("--mode", choices=["divv", "gradp", "div_sigma"], default="divv",
                   help="Operator to evaluate: divv (-drhodt/rho), gradp (-rho*a), or div_sigma (+rho*a).")
    p.add_argument("--target_divv", type=float, default=0.0,
                   help="Exact analytical divergence for --mode divv.")
    p.add_argument("--target_vec", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("GX", "GY", "GZ"),
                   help="Exact analytical vector for --mode gradp or div_sigma.")

    s = p.add_argument_group("slice & bulk filtering")
    s.add_argument("--axis", choices=["x", "y", "z"], default="z",
                   help="Normal axis of the 2D slice plane (z -> xy-slice).")
    s.add_argument("--slice_method", choices=["auto", "index", "slab"], default="auto",
                   help="'index' uses cubic grid layer IDs (best for jittered cubes), 'slab' uses |coord - pos| <= tol.")
    s.add_argument("--slice_pos", type=float, default=None,
                   help="Coordinate position for 'slab' slice (defaults to domain center).")
    s.add_argument("--slab_tol", type=float, default=None,
                   help="Half-thickness for 'slab' slice (defaults to 0.55 * estimated dx).")
    s.add_argument("--bulk_margin", type=float, default=None,
                   help="Distance from boundary to separate bulk vs. boundary norms (defaults to 2.5 * estimated dx).")

    o = p.add_argument_group("plotting")
    o.add_argument("-o", "--output", type=str, default="error_slice.png",
                   help="Output image filename (.png or .pdf).")
    o.add_argument("--title", type=str, default=None,
                   help="Custom figure suptitle.")
    p.add_argument("--log_error", action="store_true",
                   help="Use logarithmic color scale for the error panel (ideal to see 1e-15 vs 1e-1).")
    p.add_argument("--point_size", type=float, default=45.0,
                   help="Marker size in scatter plots.")
    p.add_argument("--show", action="store_true",
                   help="Open interactive matplotlib window.")
    p.add_argument("--label_fontsize", type=int, default=12,
                   help="Font size for axis labels and colorbars.")
    p.add_argument("--title_fontsize", type=int, default=15,
                   help="Font size for figure suptitle.")
    p.add_argument("--tick_fontsize", type=int, default=10,
                   help="Font size for tick labels.")
    p.add_argument("--dpi", type=int, default=300,
                   help="DPI for saved figure.")
    p.add_argument("--tick_heatmap_fontsize", type=int, default=10,
                   help="Font size for heatmap tick labels.")
    p.add_argument("--heatmap_fontsize", type=int, default=12,
                   help="Font size for heatmap colorbar labels.")
    return p.parse_args(argv)


def select_slice(pos, axis, method, slice_pos, slab_tol):
    n_total = len(pos)
    ax_map = {"x": 0, "y": 1, "z": 2}
    plane_map = {"x": (1, 2, "Y (m)", "Z (m)"),
                 "y": (0, 2, "X (m)", "Z (m)"),
                 "z": (0, 1, "X (m)", "Y (m)")}
    ax_idx = ax_map[axis]
    ix_h, ix_v, xlabel, ylabel = plane_map[axis]

    n_side = round(n_total ** (1.0 / 3.0))
    is_perfect_cube = (n_side ** 3 == n_total)

    # Estimate mean particle spacing dx from bounding box volume
    spans = pos.max(axis=0) - pos.min(axis=0)
    dx_est = float(np.prod(np.maximum(spans, 1e-12)) ** (1.0 / 3.0) / max(n_side - 1, 1))

    use_index = (method == "index") or (method == "auto" and is_perfect_cube)
    if use_index:
        if not is_perfect_cube:
            raise ValueError(f"N={n_total} is not a cubic number; use --slice_method slab.")
        idx = np.arange(n_total)
        mid = n_side // 2
        if axis == "x":
            mask = (idx // (n_side * n_side)) == mid
        elif axis == "y":
            mask = ((idx // n_side) % n_side) == mid
        else:
            mask = (idx % n_side) == mid
        slice_info = f"{axis}-layer index {mid}/{n_side - 1} ({axis} ≈ {pos[mask, ax_idx].mean():.3f} m)"
    else:
        c = pos[:, ax_idx]
        c0 = 0.5 * (c.min() + c.max()) if slice_pos is None else slice_pos
        tol = 0.55 * dx_est if slab_tol is None else slab_tol
        mask = np.abs(c - c0) <= tol
        slice_info = f"|{axis} - {c0:.3f}| <= {tol:.3g} m ({mask.sum()} particles)"

    return mask, ix_h, ix_v, xlabel, ylabel, dx_est, slice_info


def compute_norms(err):
    if len(err) == 0:
        return np.nan, np.nan
    l2 = float(np.sqrt(np.mean(err ** 2)))
    linf = float(np.max(err))
    return l2, linf


def main():
    args = parse_args()

    with h5py.File(args.file, "r") as f:
        pos = f["x"][:]
        rho = f["rho"][:].ravel()

        if args.mode == "divv":
            if "drhodt" not in f:
                raise KeyError("Dataset '/drhodt' missing in HDF5 file (compile with INTEGRATE_DENSITY 1).")
            drhodt = f["drhodt"][:].ravel()
            num_field = -drhodt / rho
            err = np.abs(num_field - args.target_divv)
            val_plot = num_field
            val_label = r"Numerical $\langle \nabla \cdot \mathbf{v} \rangle$ (1/s)"
            err_label = r"Absolute error $|\langle \nabla \cdot \mathbf{v} \rangle - \nabla \cdot \mathbf{v}_{\mathrm{exact}}|$"
        else:
            acc = f["a"][:]
            sign = -1.0 if args.mode == "gradp" else 1.0
            num_vec = sign * rho[:, None] * acc
            target = np.asarray(args.target_vec, dtype=float)[None, :]
            diff = num_vec - target
            err = np.linalg.norm(diff, axis=1)
            val_plot = np.linalg.norm(num_vec, axis=1)
            op_sym = r"\nabla p" if args.mode == "gradp" else r"\nabla \cdot \boldsymbol{\sigma}"
            val_label = rf"Numerical $\|\langle {op_sym} \rangle\|_2$"
            err_label = rf"Error $\|\langle {op_sym} \rangle - ({op_sym})_{{\mathrm{{exact}}}}\|_2$"

    mask, ix_h, ix_v, xlabel, ylabel, dx_est, slice_info = select_slice(
        pos, args.axis, args.slice_method, args.slice_pos, args.slab_tol
    )

    # Separate bulk vs. boundary particles using bounding-box margin
    margin = 2.5 * dx_est if args.bulk_margin is None else args.bulk_margin
    pmin, pmax = pos.min(axis=0), pos.max(axis=0)
    bulk_mask = np.all((pos >= pmin + margin) & (pos <= pmax - margin), axis=1)
    bnd_mask = ~bulk_mask

    l2_all, linf_all = compute_norms(err)
    l2_bulk, linf_bulk = compute_norms(err[bulk_mask])
    l2_bnd, linf_bnd = compute_norms(err[bnd_mask])

    print(f"=== Error Summary for '{args.file}' (mode: {args.mode}) ===")
    print(f"  All      (N={len(err):6d}):  L2 = {l2_all:.3e}   L_inf = {linf_all:.3e}")
    print(f"  Bulk     (N={bulk_mask.sum():6d}):  L2 = {l2_bulk:.3e}   L_inf = {linf_bulk:.3e}  (margin={margin:.3g} m)")
    print(f"  Boundary (N={bnd_mask.sum():6d}):  L2 = {l2_bnd:.3e}   L_inf = {linf_bnd:.3e}")

    u = pos[mask, ix_h]
    v = pos[mask, ix_v]
    val_s = val_plot[mask]
    err_s = err[mask]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    # Panel 1: Numerical operator value
    sc0 = axes[0].scatter(u, v, c=val_s, cmap="viridis", s=args.point_size)
    axes[0].set_title("Numerical Field", fontsize=args.title_fontsize)
    cb0 = fig.colorbar(sc0, ax=axes[0], pad=0.02)
    cb0.set_label(val_label, fontsize=args.heatmap_fontsize)
    cb0.ax.tick_params(labelsize=args.tick_heatmap_fontsize)

    # Panel 2: Pointwise error
    if args.log_error:
        err_floor = np.maximum(err_s, 1e-16)
        vmin = max(1e-16, float(err_floor.min()))
        vmax = max(vmin * 10.0, float(err_floor.max()))
        sc1 = axes[1].scatter(u, v, c=err_floor, cmap="magma", s=args.point_size,
                              norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        sc1 = axes[1].scatter(u, v, c=err_s, cmap="magma", s=args.point_size)
    axes[1].set_title(fr"Pointwise Error (Bulk $L_2$={l2_bulk:.2e})", fontsize=args.title_fontsize)
    cb1 = fig.colorbar(sc1, ax=axes[1], pad=0.02)
    cb1.set_label(err_label, fontsize=args.heatmap_fontsize)
    cb1.ax.tick_params(labelsize=args.tick_heatmap_fontsize)

    # Formatting both panels equally
    umin, umax = float(u.min()), float(u.max())
    vmin_c, vmax_c = float(v.min()), float(v.max())
    uc, vc = 0.5 * (umin + umax), 0.5 * (vmin_c + vmax_c)
    half = 0.5 * max(umax - umin, vmax_c - vmin_c, 1e-12) * 1.08

    for ax in axes:
        ax.tick_params(axis='both', which='major', labelsize=args.tick_fontsize)
        ax.tick_params(axis='both', which='major', labelsize=args.tick_fontsize)
        ax.set_xlabel(xlabel, fontsize=args.label_fontsize)
        ax.set_ylabel(ylabel, fontsize=args.label_fontsize)
        ax.set_xlim(uc - half, uc + half)
        ax.set_ylim(vc - half, vc + half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=args.tick_fontsize)

    suptitle = args.title or f"{os.path.basename(args.file)} — Slice: {slice_info}"
    fig.suptitle(suptitle, fontsize=args.title_fontsize)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved slice plot to '{args.output}'")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()