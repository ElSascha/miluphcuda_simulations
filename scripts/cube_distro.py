import argparse
import os
import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Create a 3D cubic particle distribution for miluphcuda patch & interface tests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Linear div(v):   python cube_distro.py -n 21 -L 1.0 --vel_mode linear --v_grad 2.0 -3.0 0.0 --solid -f divv_lin.0000\n"
            "  Linear div(S):   python cube_distro.py -n 21 -L 1.0 --rho 2700 --solid --s_xy0 1e6 --s_xy_grad 0 1e6 0 -f div_sigma_lin.0000\n"
            "  2-mat interface: python cube_distro.py -n 20 -L 1.0 --rho 2800 --interface_axis x --rho2 1037.45 --solid -f twomat_gradp_const.0000"
        ),
    )

    g = p.add_argument_group("geometry")
    g.add_argument("-n", "--n_particles_per_side", type=int, default=21,
                   help="Number of particles along each side of the cube (for mass_match: side 1).")
    g.add_argument("-L", "--size", type=float, default=1.0,
                   help="Side length of the cube.")
    g.add_argument("--jitter", type=float, default=0.0,
                   help="Max random jitter as a fraction of spacing (e.g. 0.20).")
    g.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducible jittering.")
    g.add_argument("--sml_factor", type=float, default=2.4,
                   help="Smoothing length as multiple of particle spacing (miluphcuda support radius).")

    m = p.add_argument_group("physics (material 1 / global)")
    m.add_argument("--rho", type=float, default=2700.0,
                   help="Reference bulk density at cube center (material 1).")
    m.add_argument("--rho_grad", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("DRHO_DX", "DRHO_DY", "DRHO_DZ"),
                   help="Optional linear density gradient (useful for grad(p) and m_j/rho_i vs m_j/rho_j tests).")
    m.add_argument("--energy", type=float, default=0.0,
                   help="Initial specific internal energy (material 1).")
    m.add_argument("--material_type", type=int, default=0,
                   help="Material type ID for region 1 (integer).")
    m.add_argument("--vel_mode", choices=["zero", "rotate", "constant", "linear"], default="zero",
                   help="Velocity field type.")
    m.add_argument("--omega", type=float, default=1.0,
                   help="Angular velocity around z-axis (rad/s) for --vel_mode rotate.")
    m.add_argument("--v0", type=float, nargs=3, default=[1.0, 0.0, 0.0],
                   metavar=("VX0", "VY0", "VZ0"),
                   help="Base velocity vector for --vel_mode constant or linear.")
    m.add_argument("--v_grad", type=float, nargs=3, default=[1.0, 0.0, 0.0],
                   metavar=("A", "B", "C"),
                   help="Diagonal linear velocity gradient: vx=v0x+A*dx, vy=v0y+B*dy, vz=v0z+C*dz (div v = A+B+C).")
    m.add_argument("--v_shear_xy", type=float, default=0.0,
                   help="Optional off-diagonal shear added to vx: vx += v_shear_xy * dy (for --vel_mode linear).")
    m.add_argument("--s_xy0", type=float, default=0.0,
                   help="Constant shear stress S_xy = S_yx (Pa, requires --solid).")
    m.add_argument("--s_xy_grad", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("DSXY_DX", "DSXY_DY", "DSXY_DZ"),
                   help="Linear gradient of S_xy = S_yx (Pa/m): div(S) = (dSxy/dy, dSxy/dx, 0) (requires --solid).")

    iface = p.add_argument_group("two-material / density interface (optional)")
    iface.add_argument("--interface_axis", choices=["none", "x", "y", "z"], default="none",
                       help="Split the cube along this axis into two regions (coord < pos: mat 1, coord >= pos: mat 2).")
    iface.add_argument("--interface_pos", type=float, default=None,
                       help="Position of the planar interface (defaults to 0.5 * L).")
    iface.add_argument("--interface_mode", choices=["volume_match", "mass_match"], default="volume_match",
                       help="'volume_match': same lattice spacing across interface (different masses); "
                            "'mass_match': scaled spacing on side 2 for equal particle masses.")
    iface.add_argument("--material_type2", type=int, default=1,
                       help="Material type ID for region 2 (set equal to --material_type for pure density jump).")
    iface.add_argument("--rho2", type=float, default=None,
                       help="Reference density at cube center for region 2 (defaults to --rho).")
    iface.add_argument("--rho_grad2", type=float, nargs=3, default=None,
                       metavar=("DRHO2_DX", "DRHO2_DY", "DRHO2_DZ"),
                       help="Optional linear density gradient for region 2 (defaults to --rho_grad).")
    iface.add_argument("--energy2", type=float, default=None,
                       help="Initial specific internal energy for region 2 (defaults to --energy).")
    iface.add_argument("--v_shear_xy2", type=float, default=None,
                       help="Optional shear v_shear_xy for region 2 (defaults to --v_shear_xy; tests local(grad v)).")

    o = p.add_argument_group("output columns (match miluphcuda -Y)")
    o.add_argument("-f", "--filename", type=str, default="particles.0000",
                   help="Output filename.")
    o.add_argument("--no_density_col", action="store_true",
                   help="Omit density column (if INTEGRATE_DENSITY 0).")
    o.add_argument("--energy_col", action="store_true",
                   help="Include energy column (if INTEGRATE_ENERGY 1).")
    o.add_argument("--no_sml_col", action="store_true",
                   help="Omit smoothing length column (if READ_INITIAL_SML_FROM_PARTICLE_FILE 0).")
    o.add_argument("--solid", action="store_true",
                   help="Append 9 components of 3x3 deviatoric stress tensor (if SOLID 1).")
    return p.parse_args(argv)


def _build_region_grid(bounds, spacing):
    """Build a cell-centered 3D lattice inside bounds=[(x0,x1),(y0,y1),(z0,z1)] with given spacing."""
    axes = []
    for lo, hi in bounds:
        length = hi - lo
        count = max(1, int(round(length / spacing)))
        dx_eff = length / count
        axes.append(lo + (np.arange(count) + 0.5) * dx_eff)
    x, y, z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pos = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    cell_vol = np.prod([(hi - lo) / max(1, int(round((hi - lo) / spacing))) for lo, hi in bounds])
    dx_mean = cell_vol ** (1.0 / 3.0)
    return pos, cell_vol, dx_mean


def create_cube_distribution(args):
    n = args.n_particles_per_side
    spacing = args.size / n
    ax_map = {"x": 0, "y": 1, "z": 2}
    has_iface = args.interface_axis != "none"
    iface_idx = ax_map[args.interface_axis] if has_iface else None
    iface_pos = (0.5 * args.size) if args.interface_pos is None else args.interface_pos

    rho1_ref = args.rho
    rho2_ref = args.rho if args.rho2 is None else args.rho2
    rho_grad1 = np.asarray(args.rho_grad, dtype=float)
    rho_grad2 = rho_grad1 if args.rho_grad2 is None else np.asarray(args.rho_grad2, dtype=float)
    energy1 = args.energy
    energy2 = args.energy if args.energy2 is None else args.energy2

    rng = np.random.default_rng(args.seed)

    if has_iface and args.interface_mode == "mass_match":
        if not (0.0 < iface_pos < args.size):
            raise ValueError(f"--interface_pos ({iface_pos}) must lie strictly inside (0, L={args.size}).")
        spacing2 = spacing * (rho1_ref / rho2_ref) ** (1.0 / 3.0)

        bounds1 = [(0.0, args.size)] * 3
        bounds2 = [(0.0, args.size)] * 3
        bounds1[iface_idx] = (0.0, iface_pos)
        bounds2[iface_idx] = (iface_pos, args.size)

        pos1, vol1, dx1 = _build_region_grid(bounds1, spacing)
        pos2, vol2, dx2 = _build_region_grid(bounds2, spacing2)

        if args.jitter > 0.0:
            pos1 = pos1 + rng.uniform(-args.jitter * dx1, args.jitter * dx1, size=pos1.shape)
            pos2 = pos2 + rng.uniform(-args.jitter * dx2, args.jitter * dx2, size=pos2.shape)
            # Keep jittered particles on their own side of the interface
            pos1[:, iface_idx] = np.minimum(pos1[:, iface_idx], iface_pos - 1e-9 * dx1)
            pos2[:, iface_idx] = np.maximum(pos2[:, iface_idx], iface_pos + 1e-9 * dx2)

        positions = np.vstack([pos1, pos2])
        is_mat2 = np.concatenate([np.zeros(len(pos1), dtype=bool), np.ones(len(pos2), dtype=bool)])
        cell_volumes = np.concatenate([np.full(len(pos1), vol1), np.full(len(pos2), vol2)])
        smls = np.concatenate([np.full(len(pos1), dx1 * args.sml_factor),
                               np.full(len(pos2), dx2 * args.sml_factor)])
    else:
        coords = (np.arange(n) + 0.5) * spacing
        x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
        grid_positions = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

        # Classify interface on the unjittered grid so jitter never creates a zig-zag material boundary
        if has_iface:
            is_mat2 = grid_positions[:, iface_idx] >= (iface_pos - 1e-12)
            if np.any(np.abs(grid_positions[:, iface_idx] - iface_pos) < 1e-12):
                print(
                    f"Note: With n={n} (odd), the middle layer sits directly on {args.interface_axis}={iface_pos:.4g} "
                    f"and is assigned to region 2. Use an even n for symmetric region counts."
                )
        else:
            is_mat2 = np.zeros(len(grid_positions), dtype=bool)

        positions = grid_positions.copy()
        if args.jitter > 0.0:
            jitter_amount = args.jitter * spacing
            positions += rng.uniform(-jitter_amount, jitter_amount, size=positions.shape)

        cell_volumes = np.full(len(positions), spacing ** 3)
        smls = np.full(len(positions), spacing * args.sml_factor)

    n_particles = len(positions)
    center = np.full(3, 0.5 * args.size)
    rel = positions - center  # (dx, dy, dz) relative to cube center

    # Density, mass, energy, material ID
    density = rho1_ref + rel @ rho_grad1
    if has_iface:
        density[is_mat2] = rho2_ref + rel[is_mat2] @ rho_grad2
    if np.any(density <= 0.0):
        raise ValueError("Density became <= 0! Reduce --rho_grad/--rho_grad2 or increase --rho/--rho2.")

    mass = density * cell_volumes
    energies = np.full(n_particles, energy1, dtype=float)
    mat_ids = np.full(n_particles, args.material_type, dtype=int)
    if has_iface:
        energies[is_mat2] = energy2
        mat_ids[is_mat2] = args.material_type2

    # Velocity field
    velocities = np.zeros((n_particles, 3))
    if args.vel_mode == "rotate":
        velocities[:, 0] = -args.omega * rel[:, 1]
        velocities[:, 1] = args.omega * rel[:, 0]
        velocities[:, 2] = 0.0
    elif args.vel_mode == "constant":
        velocities[:] = np.asarray(args.v0, dtype=float)
    elif args.vel_mode == "linear":
        v0 = np.asarray(args.v0, dtype=float)
        a, b, c = args.v_grad
        velocities[:, 0] = v0[0] + a * rel[:, 0] + args.v_shear_xy * rel[:, 1]
        velocities[:, 1] = v0[1] + b * rel[:, 1]
        velocities[:, 2] = v0[2] + c * rel[:, 2]
        if has_iface and args.v_shear_xy2 is not None:
            velocities[is_mat2, 0] = v0[0] + a * rel[is_mat2, 0] + args.v_shear_xy2 * rel[is_mat2, 1]
        print(f"Analytical div(v) = {a + b + c:.6g}")

    print(
        f"Mean velocity: vx={velocities[:, 0].mean():.2e}, "
        f"vy={velocities[:, 1].mean():.2e}, vz={velocities[:, 2].mean():.2e}"
    )

    # Deviatoric stress tensor S (row-major 3x3: xx, xy, xz, yx, yy, yz, zx, zy, zz)
    s_xy_grad = np.asarray(args.s_xy_grad, dtype=float)
    stress = np.zeros((n_particles, 9))
    if args.solid and (args.s_xy0 != 0.0 or np.any(s_xy_grad != 0.0)):
        s_xy = args.s_xy0 + rel @ s_xy_grad
        stress[:, 1] = s_xy  # S_xy
        stress[:, 3] = s_xy  # S_yx (symmetric, traceless)
        print(
            f"Analytical div(S) = ({s_xy_grad[1]:.6g}, {s_xy_grad[0]:.6g}, 0) Pa/m "
            f"(with S_xy0={args.s_xy0:.4g} Pa)"
        )
    elif not args.solid and (args.s_xy0 != 0.0 or np.any(s_xy_grad != 0.0)):
        print("Warning: --s_xy0 / --s_xy_grad ignored because --solid was not set.")

    # Assemble columns & matching format specifiers (material_type MUST be integer for atoi)
    cols = [positions, velocities, mass]
    fmts = ["%.16e"] * 7

    if not args.no_density_col:
        cols.append(density)
        fmts.append("%.16e")
    if args.energy_col:
        cols.append(energies)
        fmts.append("%.16e")
    if not args.no_sml_col:
        cols.append(smls)
        fmts.append("%.16e")

    cols.append(mat_ids)
    fmts.append("%d")

    if args.solid:
        cols.append(stress)
        fmts.extend(["%.16e"] * 9)

    data = np.column_stack(cols)

    out_dir = os.path.dirname(args.filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savetxt(args.filename, data, fmt=fmts)

    if has_iface:
        n2 = int(is_mat2.sum())
        n1 = n_particles - n2
        print(
            f"Created 2-region cube ({args.interface_mode}, {args.interface_axis}={iface_pos:.4g}): "
            f"N1={n1} (mat={args.material_type}, rho1={rho1_ref:g}), "
            f"N2={n2} (mat={args.material_type2}, rho2={rho2_ref:g}), total N={n_particles} in '{args.filename}'"
        )
    else:
        print(
            f"Created cube ({n}^3 = {n_particles} particles, dx={spacing:.4g}, "
            f"sml={spacing * args.sml_factor:.4g}) in '{args.filename}'"
        )


if __name__ == "__main__":
    create_cube_distribution(parse_args())
