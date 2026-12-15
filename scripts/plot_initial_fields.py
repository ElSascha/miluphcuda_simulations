import argparse
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Plot 2D slices and 1D line profiles of initial fields (rho and v_x / p / S_xy) from miluphcuda HDF5 output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-f", "--file", type=str, required=True,
                   help="Path to miluphcuda HDF5 file (use *.0001.h5 from a -n 0 run so EOS pressure /p is populated).")
    p.add_argument("--kind", choices=["vel", "pressure", "stress"], default="pressure",
                   help="Primary initial field to plot alongside density: 'vel' (v_x), 'pressure' (p), or 'stress' (S_xy).")

    s = p.add_argument_group("slice & 1D profile selection")
    s.add_argument("--axis", choices=["x", "y", "z"], default="z",
                   help="Normal axis of the 2D slice plane (z -> xy-slice).")
    s.add_argument("--slice_method", choices=["auto", "index", "slab"], default="auto",
                   help="'index' uses cubic grid layer IDs, 'slab' uses |coord - pos| <= tol.")
    s.add_argument("--slice_pos", type=float, default=None,
                   help="Coordinate position for 'slab' slice (defaults to domain center).")
    s.add_argument("--slab_tol", type=float, default=None,
                   help="Half-thickness for 'slab' slice (defaults to 0.55 * estimated dx).")
    s.add_argument("--profile_axis", choices=["x", "y"], default="x",
                   help="Axis along which the 1D profile is taken inside the 2D slice ('x' -> along horizontal, 'y' -> along vertical).")
    s.add_argument("--profile_pos", type=float, default=None,
                   help="Transverse coordinate for the 1D profile (defaults to slice center).")
    s.add_argument("--profile_tol", type=float, default=None,
                   help="Half-width of the 1D profile band in slab mode (defaults to 0.60 * estimated dx).")
    s.add_argument("--interface_axis", choices=["none", "x", "y", "z"], default="none",
                   help="Optional planar material/density interface normal axis to draw a dashed guide line.")
    s.add_argument("--interface_pos", type=float, default=None,
                   help="Position of the planar interface (defaults to domain center along --interface_axis).")

    o = p.add_argument_group("plotting (font sizes match run_rhs_matrix.sh)")
    o.add_argument("-o", "--output", type=str, default="initial_fields.png",
                   help="Output image filename (.png or .pdf).")
    o.add_argument("--title", type=str, default=None,
                   help="Custom figure suptitle.")
    o.add_argument("--point_size", type=float, default=45.0,
                   help="Marker size in 2D scatter plots.")
    o.add_argument("--show", action="store_true",
                   help="Open interactive matplotlib window.")
    o.add_argument("--label_fontsize", type=int, default=18,
                   help="Font size for axis labels.")
    o.add_argument("--title_fontsize", type=int, default=20,
                   help="Font size for titles and suptitle.")
    o.add_argument("--tick_fontsize", type=int, default=15,
                   help="Font size for axis tick labels.")
    o.add_argument("--heatmap_fontsize", type=int, default=18,
                   help="Font size for colorbar labels.")
    o.add_argument("--tick_heatmap_fontsize", type=int, default=15,
                   help="Font size for colorbar tick labels.")
    o.add_argument("--dpi", type=int, default=300,
                   help="DPI for saved figure.")
    return p.parse_args(argv)


def select_slice_and_profile(pos, axis, method, slice_pos, slab_tol, profile_axis, profile_pos, profile_tol):
    n_total = len(pos)
    ax_map = {"x": 0, "y": 1, "z": 2}
    plane_map = {
        "x": (1, 2, "Y (m)", "Z (m)"),
        "y": (0, 2, "X (m)", "Z (m)"),
        "z": (0, 1, "X (m)", "Y (m)"),
    }
    ax_idx = ax_map[axis]
    ix_h, ix_v, xlabel, ylabel = plane_map[axis]

    n_side = round(n_total ** (1.0 / 3.0))
    is_perfect_cube = (n_side ** 3 == n_total)
    spans = pos.max(axis=0) - pos.min(axis=0)
    dx_est = float(np.prod(np.maximum(spans, 1e-12)) ** (1.0 / 3.0) / max(n_side - 1, 1))

    use_index = (method == "index") or (method == "auto" and is_perfect_cube)
    if use_index and not is_perfect_cube:
        print(f"Warning: N={n_total} is not a perfect cube; falling back from 'index' to 'slab' slicing.")
        use_index = False

    if use_index:
        idx = np.arange(n_total)
        mid = n_side // 2
        ix_grid = idx // (n_side * n_side)
        iy_grid = (idx // n_side) % n_side
        iz_grid = idx % n_side
        grid_coords = (ix_grid, iy_grid, iz_grid)

        slice_mask = grid_coords[ax_idx] == mid
        slice_info = f"{axis}-layer {mid}/{n_side - 1} ({axis} ≈ {pos[slice_mask, ax_idx].mean():.3f} m)"

        if profile_axis == "x":
            prof_coord_idx, perp_idx = ix_h, ix_v
            prof_xlabel = xlabel
            perp_name = ylabel.split()[0]
        else:
            prof_coord_idx, perp_idx = ix_v, ix_h
            prof_xlabel = ylabel
            perp_name = xlabel.split()[0]

        if profile_pos is None:
            prof_mask = slice_mask & (grid_coords[perp_idx] == mid)
            prof_info = f"{perp_name} ≈ {pos[prof_mask, perp_idx].mean():.3f} m"
        else:
            ptol = 0.60 * dx_est if profile_tol is None else profile_tol
            prof_mask = slice_mask & (np.abs(pos[:, perp_idx] - profile_pos) <= ptol)
            prof_info = f"|{perp_name} - {profile_pos:.3f}| <= {ptol:.3g} m"
    else:
        c = pos[:, ax_idx]
        c0 = 0.5 * (c.min() + c.max()) if slice_pos is None else slice_pos
        tol = 0.55 * dx_est if slab_tol is None else slab_tol
        slice_mask = np.abs(c - c0) <= tol
        slice_info = f"|{axis} - {c0:.3f}| <= {tol:.3g} m ({slice_mask.sum()} particles)"

        if profile_axis == "x":
            prof_coord_idx, perp_idx = ix_h, ix_v
            prof_xlabel = xlabel
            perp_name = ylabel.split()[0]
        else:
            prof_coord_idx, perp_idx = ix_v, ix_h
            prof_xlabel = ylabel
            perp_name = xlabel.split()[0]

        p_vals = pos[slice_mask, perp_idx]
        p0 = 0.5 * (p_vals.min() + p_vals.max()) if profile_pos is None else profile_pos
        ptol = 0.60 * dx_est if profile_tol is None else profile_tol
        prof_mask = slice_mask & (np.abs(pos[:, perp_idx] - p0) <= ptol)
        prof_info = f"|{perp_name} - {p0:.3f}| <= {ptol:.3g} m"

    return (
        slice_mask,
        prof_mask,
        ix_h,
        ix_v,
        prof_coord_idx,
        xlabel,
        ylabel,
        prof_xlabel,
        slice_info,
        prof_info,
    )


def main():
    args = parse_args()

    with h5py.File(args.file, "r") as f:
        pos = f["x"][:]
        rho = f["rho"][:].ravel()
        mat_ids = f["material_type"][:].ravel() if "material_type" in f else None

        if args.kind == "vel":
            vel = f["v"][:]
            field_b = vel[:, 0]
            b_title = r"Initial Velocity $v_x$"
            b_label = r"$v_x$ (m/s)"
        elif args.kind == "pressure":
            if "p" not in f:
                raise KeyError("Dataset '/p' missing in HDF5 file.")
            field_b = f["p"][:].ravel()
            b_title = r"Initial Pressure $p$"
            b_label = r"$p$ (Pa)"
        else:
            if "deviatoric_stress" not in f:
                raise KeyError("Dataset '/deviatoric_stress' missing in HDF5 file (compile with SOLID 1).")
            stress = f["deviatoric_stress"][:]
            field_b = stress[:, 1]  # S_xy
            b_title = r"Initial Shear Stress $S_{xy}$"
            b_label = r"$S_{xy}$ (Pa)"

    # Print compact sanity-check summary
    print(f"=== Initial Field Summary for '{args.file}' (kind: {args.kind}) ===")
    print(f"  rho   : min={rho.min():.6e}  max={rho.max():.6e} kg/m^3")
    print(f"  field : min={field_b.min():.6e}  max={field_b.max():.6e} ({args.kind})")
    if mat_ids is not None:
        for mid in np.unique(mat_ids):
            m = mat_ids == mid
            print(
                f"  mat {int(mid)} (N={m.sum():5d}): "
                f"rho=[{rho[m].min():.4e}, {rho[m].max():.4e}]  "
                f"{args.kind}=[{field_b[m].min():.4e}, {field_b[m].max():.4e}]"
            )

    (
        slice_mask,
        prof_mask,
        ix_h,
        ix_v,
        prof_coord_idx,
        xlabel,
        ylabel,
        prof_xlabel,
        slice_info,
        prof_info,
    ) = select_slice_and_profile(
        pos,
        args.axis,
        args.slice_method,
        args.slice_pos,
        args.slab_tol,
        args.profile_axis,
        args.profile_pos,
        args.profile_tol,
    )

    ax_map = {"x": 0, "y": 1, "z": 2}
    has_iface = args.interface_axis != "none"
    iface_pos = None
    if has_iface:
        iax = ax_map[args.interface_axis]
        pmin, pmax = pos.min(axis=0), pos.max(axis=0)
        iface_pos = 0.5 * (pmin[iax] + pmax[iax]) if args.interface_pos is None else args.interface_pos

    u = pos[slice_mask, ix_h]
    v = pos[slice_mask, ix_v]
    rho_s = rho[slice_mask]
    fb_s = field_b[slice_mask]

    # Sort 1D profile points along profile coordinate
    xp = pos[prof_mask, prof_coord_idx]
    order = np.argsort(xp)
    xp = xp[order]
    rho_p = rho[prof_mask][order]
    fb_p = field_b[prof_mask][order]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    # Top-left: 2D density slice
    sc0 = axes[0, 0].scatter(u, v, c=rho_s, cmap="viridis", s=args.point_size)
    axes[0, 0].set_title(r"Initial Density $\rho$", fontsize=args.title_fontsize)
    cb0 = fig.colorbar(sc0, ax=axes[0, 0], pad=0.02)
    cb0.set_label(r"$\rho$ (kg/m$^3$)", fontsize=args.heatmap_fontsize)
    cb0.ax.tick_params(labelsize=args.tick_heatmap_fontsize)

    # Top-right: 2D primary field slice
    sc1 = axes[0, 1].scatter(u, v, c=fb_s, cmap="viridis", s=args.point_size)
    axes[0, 1].set_title(b_title, fontsize=args.title_fontsize)
    cb1 = fig.colorbar(sc1, ax=axes[0, 1], pad=0.02)
    cb1.set_label(b_label, fontsize=args.heatmap_fontsize)
    cb1.ax.tick_params(labelsize=args.tick_heatmap_fontsize)

    # Format top row (2D slices)
    umin, umax = float(u.min()), float(u.max())
    vmin_c, vmax_c = float(v.min()), float(v.max())
    uc, vc = 0.5 * (umin + umax), 0.5 * (vmin_c + vmax_c)
    half = 0.5 * max(umax - umin, vmax_c - vmin_c, 1e-12) * 1.08

    for ax in axes[0, :]:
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
                ax.axvline(iface_pos, color="cyan", linestyle="--", linewidth=1.6, alpha=0.9)
            elif iax == ix_v:
                ax.axhline(iface_pos, color="cyan", linestyle="--", linewidth=1.6, alpha=0.9)

    # Bottom-left: 1D density profile
    axes[1, 0].plot(xp, rho_p, "o-", markersize=5, linewidth=1.4, color="#1E3A5F")
    axes[1, 0].set_title(fr"1D Profile of $\rho$ ({prof_info})", fontsize=args.title_fontsize)
    axes[1, 0].set_xlabel(prof_xlabel, fontsize=args.label_fontsize)
    axes[1, 0].set_ylabel(r"$\rho$ (kg/m$^3$)", fontsize=args.label_fontsize)

    # Bottom-right: 1D primary field profile
    axes[1, 1].plot(xp, fb_p, "o-", markersize=5, linewidth=1.4, color="#B45309")
    axes[1, 1].set_title(f"1D Profile of {b_title} ({prof_info})", fontsize=args.title_fontsize)
    axes[1, 1].set_xlabel(prof_xlabel, fontsize=args.label_fontsize)
    axes[1, 1].set_ylabel(b_label, fontsize=args.label_fontsize)

    # Format bottom row (1D profiles)
    for ax in axes[1, :]:
        ax.tick_params(axis="both", which="major", labelsize=args.tick_fontsize)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(args.tick_fontsize)
        ax.grid(True, alpha=0.35)
        if has_iface and ax_map[args.interface_axis] == prof_coord_idx:
            ax.axvline(iface_pos, color="crimson", linestyle="--", linewidth=1.6, alpha=0.85, label="Interface")
            ax.legend(fontsize=args.tick_fontsize, loc="best")

    suptitle = args.title or f"Initial fields: {os.path.basename(args.file)} — Slice: {slice_info}"
    fig.suptitle(suptitle, fontsize=args.title_fontsize)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved initial-field plot to '{args.output}'")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
