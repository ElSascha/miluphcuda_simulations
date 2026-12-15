import argparse
import csv
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# Reads miluphcuda HDF5 output, plots 2D slices of the numerical operator and its pointwise error,
# computes L2 and Linf norms for all / bulk / boundary / interface particles, and optionally logs to CSV.
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Plot 2D error slices and compute L2/Linf norms from miluphcuda HDF5 output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-f", "--file", type=str, required=True,
                   help="Path to miluphcuda HDF5 file (e.g. patch.0001.h5).")
    p.add_argument("--mode", choices=["divv", "gradp", "div_sigma", "dSdt"], default="divv",
                   help="Operator: divv (-drhodt/rho), gradp (-rho*a), div_sigma (+rho*a), or dSdt (deviatoric_stress_dt).")
    p.add_argument("--target_divv", type=float, default=0.0,
                   help="Exact analytical divergence for --mode divv.")
    p.add_argument("--target_vec", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("GX", "GY", "GZ"),
                   help="Exact analytical vector for --mode gradp or div_sigma.")
    p.add_argument("--target_dSdt", type=float, nargs=9, default=[0.0] * 9,
                   help="Exact 9-component row-major 3x3 dS/dt tensor for --mode dSdt.")

    s = p.add_argument_group("slice, bulk & interface filtering")
    s.add_argument("--axis", choices=["x", "y", "z"], default="z",
                   help="Normal axis of the 2D slice plane (z -> xy-slice).")
    s.add_argument("--slice_method", choices=["auto", "index", "slab"], default="auto",
                   help="'index' uses cubic grid layer IDs (best for regular/jittered cubes), "
                        "'slab' uses |coord - pos| <= tol (required for B-relaxed or mass-matched distributions).")
    s.add_argument("--slice_pos", type=float, default=None,
                   help="Coordinate position for 'slab' slice (defaults to domain center).")
    s.add_argument("--slab_tol", type=float, default=None,
                   help="Half-thickness for 'slab' slice (defaults to 0.55 * estimated dx).")
    s.add_argument("--bulk_margin", type=float, default=None,
                   help="Distance from outer boundary to separate bulk vs. boundary norms "
                        "(defaults to 2.05 * max(sml) from HDF5, or 5.0 * dx_est, so neighbor B_j effects are excluded).")
    s.add_argument("--interface_axis", choices=["none", "x", "y", "z"], default="none",
                   help="Optional planar material/density interface normal axis to compute interface-band norms and draw a guide line.")
    s.add_argument("--interface_pos", type=float, default=None,
                   help="Position of the planar interface (defaults to domain center along --interface_axis).")
    s.add_argument("--interface_width", type=float, default=None,
                   help="Half-width of the interface evaluation band (defaults to 2.0 * max(sml) or 4.8 * dx_est).")

    o = p.add_argument_group("plotting & CSV export")
    o.add_argument("-o", "--output", type=str, default="error_slice.png",
                   help="Output image filename (.png or .pdf).")
    o.add_argument("--title", type=str, default=None,
                   help="Custom figure suptitle.")
    o.add_argument("--log_error", action="store_true",
                   help="Use logarithmic color scale for the error panel (ideal to see 1e-15 vs 1e-1).")
    o.add_argument("--err_vmin", type=float, default=None,
                   help="Optional fixed lower limit for the error colorbar (for consistent cross-method comparison).")
    o.add_argument("--err_vmax", type=float, default=None,
                   help="Optional fixed upper limit for the error colorbar (for consistent cross-method comparison).")
    o.add_argument("--point_size", type=float, default=45.0,
                   help="Marker size in scatter plots.")
    o.add_argument("--show", action="store_true",
                   help="Open interactive matplotlib window.")
    o.add_argument("--label_fontsize", type=int, default=12,
                   help="Font size for axis labels and colorbars.")
    o.add_argument("--title_fontsize", type=int, default=15,
                   help="Font size for figure suptitle.")
    o.add_argument("--tick_fontsize", type=int, default=10,
                   help="Font size for tick labels.")
    o.add_argument("--dpi", type=int, default=300,
                   help="DPI for saved figure.")
    o.add_argument("--tick_heatmap_fontsize", type=int, default=10,
                   help="Font size for heatmap tick labels.")
    o.add_argument("--heatmap_fontsize", type=int, default=12,
                   help="Font size for heatmap colorbar labels.")
    o.add_argument("--csv_out", type=str, default=None,
                   help="Optional path to append a summary CSV row (header created automatically if missing).")
    o.add_argument("--meta_method", type=str, default="",
                   help="Method label stored in CSV output.")
    o.add_argument("--meta_dist", type=str, default="",
                   help="Distribution label stored in CSV output.")
    o.add_argument("--meta_field", type=str, default="",
                   help="Field label stored in CSV output.")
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
    if use_index and not is_perfect_cube:
        print(f"Warning: N={n_total} is not a perfect cube; falling back from 'index' to 'slab' slicing.")
        use_index = False

    if use_index:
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


def append_csv(csv_path, row_dict):
    fieldnames = [
        "method", "dist", "field", "mode", "file",
        "n_all", "l2_all", "linf_all",
        "n_bulk", "l2_bulk", "linf_bulk",
        "n_bnd", "l2_bnd", "linf_bnd",
        "n_iface", "l2_iface", "linf_iface",
    ]
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_header = (not os.path.exists(csv_path)) or (os.path.getsize(csv_path) == 0)
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row_dict)


def main():
    args = parse_args()

    with h5py.File(args.file, "r") as f:
        pos = f["x"][:]
        rho = f["rho"][:].ravel()

        sml_max = None
        for key in ("sml", "sml_initial"):
            if key in f:
                sml_vals = f[key][:].ravel()
                if len(sml_vals) > 0:
                    sml_max = float(np.max(sml_vals))
                break

        if args.mode == "divv":
            if "drhodt" not in f:
                raise KeyError("Dataset '/drhodt' missing in HDF5 file (compile with INTEGRATE_DENSITY 1).")
            drhodt = f["drhodt"][:].ravel()
            num_field = -drhodt / rho
            err = np.abs(num_field - args.target_divv)
            val_plot = num_field
            val_label = r"Numerical $\langle \nabla \cdot \mathbf{v} \rangle$ (1/s)"
            err_label = r"Absolute error $|\langle \nabla \cdot \mathbf{v} \rangle - \nabla \cdot \mathbf{v}_{\mathrm{exact}}|$"
        elif args.mode == "dSdt":
            if "deviatoric_stress_dt" not in f:
                raise KeyError("Dataset '/deviatoric_stress_dt' missing in HDF5 file (compile with SOLID 1).")
            dsdt = f["deviatoric_stress_dt"][:]
            target = np.asarray(args.target_dSdt, dtype=float)[None, :]
            diff = dsdt - target
            err = np.linalg.norm(diff, axis=1)
            val_plot = np.linalg.norm(dsdt, axis=1)
            val_label = r"Numerical $\|\mathrm{d}\mathbf{S}/\mathrm{d}t\|_F$ (Pa/s)"
            err_label = r"Error $\|\mathrm{d}\mathbf{S}/\mathrm{d}t - (\mathrm{d}\mathbf{S}/\mathrm{d}t)_{\mathrm{exact}}\|_F$ (Pa/s)"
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

    # Separate bulk vs. boundary particles using >= 2*sml so boundary-affected neighbor B_j matrices are excluded
    if args.bulk_margin is not None:
        margin = args.bulk_margin
        margin_src = "user"
    elif sml_max is not None and sml_max > 0.0:
        margin = 2.05 * sml_max
        margin_src = f"2.05*sml (sml_max={sml_max:.4g})"
    else:
        margin = 5.0 * dx_est
        margin_src = f"5.0*dx_est (dx_est={dx_est:.4g})"

    pmin, pmax = pos.min(axis=0), pos.max(axis=0)
    bulk_mask = np.all((pos >= pmin + margin) & (pos <= pmax - margin), axis=1)
    bnd_mask = ~bulk_mask
    if bulk_mask.sum() == 0:
        print(f"Warning: Bulk mask is empty with margin={margin:.4g} m! Use a larger cube or smaller --bulk_margin.")

    # Optional interface band inside the bulk
    ax_map = {"x": 0, "y": 1, "z": 2}
    has_iface = args.interface_axis != "none"
    iface_mask = np.zeros(len(pos), dtype=bool)
    iface_pos = None
    if has_iface:
        iax = ax_map[args.interface_axis]
        iface_pos = 0.5 * (pmin[iax] + pmax[iax]) if args.interface_pos is None else args.interface_pos
        if args.interface_width is not None:
            iface_w = args.interface_width
        elif sml_max is not None and sml_max > 0.0:
            iface_w = 2.0 * sml_max
        else:
            iface_w = 4.8 * dx_est
        iface_mask = bulk_mask & (np.abs(pos[:, iax] - iface_pos) <= iface_w)

    l2_all, linf_all = compute_norms(err)
    l2_bulk, linf_bulk = compute_norms(err[bulk_mask])
    l2_bnd, linf_bnd = compute_norms(err[bnd_mask])
    l2_iface, linf_iface = compute_norms(err[iface_mask]) if has_iface else (np.nan, np.nan)

    print(f"=== Error Summary for '{args.file}' (mode: {args.mode}) ===")
    print(f"  All      (N={len(err):6d}):  L2 = {l2_all:.3e}   L_inf = {linf_all:.3e}")
    print(f"  Bulk     (N={bulk_mask.sum():6d}):  L2 = {l2_bulk:.3e}   L_inf = {linf_bulk:.3e}  (margin={margin:.3g} m, {margin_src})")
    print(f"  Boundary (N={bnd_mask.sum():6d}):  L2 = {l2_bnd:.3e}   L_inf = {linf_bnd:.3e}")
    if has_iface:
        print(f"  Iface    (N={iface_mask.sum():6d}):  L2 = {l2_iface:.3e}   L_inf = {linf_iface:.3e}  ({args.interface_axis}={iface_pos:.3g} ± {iface_w:.3g} m)")

    if args.csv_out:
        append_csv(args.csv_out, {
            "method": args.meta_method,
            "dist": args.meta_dist,
            "field": args.meta_field,
            "mode": args.mode,
            "file": os.path.basename(args.file),
            "n_all": len(err),
            "l2_all": f"{l2_all:.6e}",
            "linf_all": f"{linf_all:.6e}",
            "n_bulk": int(bulk_mask.sum()),
            "l2_bulk": f"{l2_bulk:.6e}",
            "linf_bulk": f"{linf_bulk:.6e}",
            "n_bnd": int(bnd_mask.sum()),
            "l2_bnd": f"{l2_bnd:.6e}",
            "linf_bnd": f"{linf_bnd:.6e}",
            "n_iface": int(iface_mask.sum()) if has_iface else 0,
            "l2_iface": f"{l2_iface:.6e}" if has_iface else "",
            "linf_iface": f"{linf_iface:.6e}" if has_iface else "",
        })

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
        vmin = max(1e-16, float(err_floor.min())) if args.err_vmin is None else max(1e-16, args.err_vmin)
        vmax = max(vmin * 10.0, float(err_floor.max())) if args.err_vmax is None else max(vmin * 10.0, args.err_vmax)
        sc1 = axes[1].scatter(u, v, c=err_floor, cmap="magma", s=args.point_size,
                              norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        sc1 = axes[1].scatter(u, v, c=err_s, cmap="magma", s=args.point_size,
                              vmin=args.err_vmin, vmax=args.err_vmax)

    err_title = fr"Pointwise Error (Bulk $L_2$={l2_bulk:.2e}"
    if has_iface and iface_mask.sum() > 0:
        err_title += fr", Iface $L_2$={l2_iface:.2e}"
    err_title += ")"
    axes[1].set_title(err_title, fontsize=args.title_fontsize)
    cb1 = fig.colorbar(sc1, ax=axes[1], pad=0.02)
    cb1.set_label(err_label, fontsize=args.heatmap_fontsize)
    cb1.ax.tick_params(labelsize=args.tick_heatmap_fontsize)

    # Formatting both panels equally
    umin, umax = float(u.min()), float(u.max())
    vmin_c, vmax_c = float(v.min()), float(v.max())
    uc, vc = 0.5 * (umin + umax), 0.5 * (vmin_c + vmax_c)
    half = 0.5 * max(umax - umin, vmax_c - vmin_c, 1e-12) * 1.08

    for ax in axes:
        ax.tick_params(axis="both", which="major", labelsize=args.tick_fontsize)
        ax.set_xlabel(xlabel, fontsize=args.label_fontsize)
        ax.set_ylabel(ylabel, fontsize=args.label_fontsize)
        ax.set_xlim(uc - half, uc + half)
        ax.set_ylim(vc - half, vc + half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        if has_iface:
            iax = ax_map[args.interface_axis]
            if iax == ix_h:
                ax.axvline(iface_pos, color="cyan", linestyle="--", linewidth=1.4, alpha=0.85)
            elif iax == ix_v:
                ax.axhline(iface_pos, color="cyan", linestyle="--", linewidth=1.4, alpha=0.85)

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
