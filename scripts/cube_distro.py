import argparse
import os
import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Create a 3D cubic particle distribution for miluphcuda patch tests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example: python cube_distro.py -n 20 -L 1.0 --jitter 0.2 --seed 42 "
            "--vel_mode linear --v_grad 2.0 -3.0 0.0 --sml_factor 2.4 -f patch.0000"
        ),
    )

    g = p.add_argument_group("geometry")
    g.add_argument("-n", "--n_particles_per_side", type=int, default=10,
                   help="Number of particles along each side of the cube.")
    g.add_argument("-L", "--size", type=float, default=1.0,
                   help="Side length of the cube.")
    g.add_argument("--jitter", type=float, default=0.0,
                   help="Max random jitter as a fraction of spacing (e.g. 0.25).")
    g.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducible jittering.")
    g.add_argument("--sml_factor", type=float, default=2.4,
                   help="Smoothing length as multiple of particle spacing (miluphcuda support radius).")

    m = p.add_argument_group("physics")
    m.add_argument("--rho", type=float, default=2000.0,
                   help="Reference bulk density at cube center.")
    m.add_argument("--rho_grad", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   metavar=("DRHO_DX", "DRHO_DY", "DRHO_DZ"),
                   help="Optional linear density gradient (useful for m_j/rho_i vs m_j/rho_j tests).")
    m.add_argument("--energy", type=float, default=0.0,
                   help="Initial specific internal energy.")
    m.add_argument("--material_type", type=int, default=0,
                   help="Material type ID (integer).")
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
                   help="Append 9 zeros for 3x3 deviatoric stress tensor (if SOLID 1).")
    return p.parse_args(argv)


def create_cube_distribution(args):
    n = args.n_particles_per_side
    spacing = args.size / n
    coords = (np.arange(n) + 0.5) * spacing
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    positions = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    n_particles = len(positions)

    # Apply reproducible jitter
    if args.jitter > 0.0:
        rng = np.random.default_rng(args.seed)
        jitter_amount = args.jitter * spacing
        positions += rng.uniform(-jitter_amount, jitter_amount, size=positions.shape)

    center = np.full(3, 0.5 * args.size)
    rel = positions - center  # (dx, dy, dz) relative to cube center

    # Density & mass
    rho_grad = np.asarray(args.rho_grad, dtype=float)
    density = args.rho + rel @ rho_grad
    if np.any(density <= 0.0):
        raise ValueError("Density became <= 0! Reduce --rho_grad or increase --rho.")
    mass = density * spacing**3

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
        velocities[:, 0] = v0[0] + a * rel[:, 0]
        velocities[:, 1] = v0[1] + b * rel[:, 1]
        velocities[:, 2] = v0[2] + c * rel[:, 2]
        print(f"Analytical div(v) = {a + b + c:.6g}")

    print(
        f"Mean velocity: vx={velocities[:,0].mean():.2e}, "
        f"vy={velocities[:,1].mean():.2e}, vz={velocities[:,2].mean():.2e}"
    )

    # Assemble columns & matching format specifiers (material_type MUST be integer for atoi)
    cols = [positions, velocities, mass]
    fmts = ["%.16e"] * 7

    if not args.no_density_col:
        cols.append(density)
        fmts.append("%.16e")
    if args.energy_col:
        cols.append(np.full(n_particles, args.energy))
        fmts.append("%.16e")
    if not args.no_sml_col:
        cols.append(np.full(n_particles, spacing * args.sml_factor))
        fmts.append("%.16e")

    cols.append(np.full(n_particles, args.material_type))
    fmts.append("%d")

    if args.solid:
        cols.append(np.zeros((n_particles, 9)))
        fmts.extend(["%.16e"] * 9)

    data = np.column_stack(cols)

    out_dir = os.path.dirname(args.filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savetxt(args.filename, data, fmt=fmts)
    print(f"Created cube ({n}^3 = {n_particles} particles, dx={spacing:.4g}, sml={spacing*args.sml_factor:.4g}) in '{args.filename}'")


if __name__ == "__main__":
    create_cube_distribution(parse_args())