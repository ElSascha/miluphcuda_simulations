#!/bin/bash
# CPU-only input generator for runs/01_rhs_consistency/inputs/{grid,jitter}
# Läuft lokal oder auf dem Login-Knoten (keine GPU nötig).
#
# Verwendung:
#   ./scripts/generate_rhs_inputs.sh           # erzeugt nur fehlende *.0000 Dateien
#   ./scripts/generate_rhs_inputs.sh --force   # überschreibt alle grid/jitter *.0000 Dateien
#
# Hinweis: Die 'brelax'-Inputs entstehen erst nach der B-Relaxation (Kapitel 2).

set -euo pipefail

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
    FORCE=1
elif [[ -n "${1:-}" ]]; then
    echo "Usage: $0 [--force]" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${WORKSPACE:-$(cd "$SCRIPT_DIR/.." && pwd)}"
GEN="$SCRIPT_DIR/cube_distro.py"
IN_BASE="$BASE/runs/01_rhs_consistency/inputs"

# --- Globale Parameter (müssen zu run_rhs_matrix.sh & parameter.h passen!) ---
N_SINGLE=21          # ungerade -> mittlere z-Schicht liegt exakt auf z = 0.5*L
N_TWOMAT=20          # gerade   -> sauberer 50/50-Split an x = 0.5*L (kein Zickzack bei Jitter)
SIZE=1.0
SML_FACTOR=2.4
JITTER_VAL=0.25
SEED=42

# Spalten-Flags passend zur miluphcuda parameter.h (bei INTEGRATE_ENERGY 1 -> --energy_col ergänzen)
COL_ARGS=(--solid)

# --- Zielwerte (identisch zu scripts/run_rhs_matrix.sh!) ---
# Single-Material (Basalt Murnaghan, n=1, rho_0=2700, K_0=26.7e9):
RHO0_BASALT=2700.0
RHO_PRESS_BASALT=2800.0            # P_0 = 26.7e9 * (2800/2700 - 1) = 9.88888889e8 Pa
RHO_GRAD_BASALT=(10.0 -20.0 0.0)   # grad(P) = (9.88888889e7, -1.97777778e8, 0) Pa/m

# Two-Material (two_materials_linear.cfg: Iron mat 0 + Ice mat 1, beide linear n=1):
#   Iron: rho_0=7680, K_0=113.5e9, mu=105.0e9
#   Ice:  rho_0= 910, K_0=  9.47e9, mu=  2.8e9  (Dichteverhältnis ~ 8.4 : 1)
RHO0_IRON=7680.0
RHO0_ICE=910.0
RHO_PRESS_IRON=7693.533039647577   # P_0 = 2.0e8 Pa (200 MPa)
RHO_PRESS_ICE=929.2185850052798    # exakt gleiches P_0 = 2.0e8 Pa (Verhältnis 8.28 : 1)
# Exakt gleiches grad(P) = (1.0e8, -2.0e8, 0.0) Pa/m auf beiden Seiten (P > 0 überall):
RHO_GRAD_IRON=(6.766519823788546 -13.533039647577093 0.0)
RHO_GRAD_ICE=(9.609292502639916 -19.218585005279830 0.0)

# Geschwindigkeit & Scherspannung:
V0_CONST=(1.0 0.0 0.0)
V_GRAD_LIN=(2.0 -3.0 0.0)          # div(v) = -1.0
S_XY0=1.0e6                        # Pa
S_XY_GRAD=(0.0 1.0e6 0.0)          # div(S) = (1.0e6, 0, 0) Pa/m

run_gen() {
    local out_file="$1"
    shift
    if [[ -f "$out_file" && "$FORCE" -eq 0 ]]; then
        echo "[SKIP] $out_file (exists; use --force to overwrite)"
        return 0
    fi
    echo "[GEN ] $out_file"
    python3 "$GEN" "$@" "${COL_ARGS[@]}" -f "$out_file"
}

for dist in grid jitter; do
    OUT_DIR="$IN_BASE/$dist"
    mkdir -p "$OUT_DIR"

    if [[ "$dist" == "jitter" ]]; then
        JITTER_ARGS=(--jitter "$JITTER_VAL" --seed "$SEED")
    else
        JITTER_ARGS=(--jitter 0.0)
    fi

    COMMON_SINGLE=(-n "$N_SINGLE" -L "$SIZE" --sml_factor "$SML_FACTOR" "${JITTER_ARGS[@]}")
    COMMON_TWOMAT=(-n "$N_TWOMAT" -L "$SIZE" --sml_factor "$SML_FACTOR" "${JITTER_ARGS[@]}" \
                   --interface_axis x --interface_mode volume_match --material_type 0 --material_type2 1)

    # --- 1) Single-Material Felder (basalt_murnaghan.cfg) ---
    run_gen "$OUT_DIR/divv_const.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO0_BASALT" \
        --vel_mode constant --v0 "${V0_CONST[@]}"

    run_gen "$OUT_DIR/divv_lin.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO0_BASALT" \
        --vel_mode linear --v0 0.0 0.0 0.0 --v_grad "${V_GRAD_LIN[@]}"

    run_gen "$OUT_DIR/gradp_const.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO_PRESS_BASALT" \
        --vel_mode zero

    run_gen "$OUT_DIR/gradp_lin.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO_PRESS_BASALT" --rho_grad "${RHO_GRAD_BASALT[@]}" \
        --vel_mode zero

    run_gen "$OUT_DIR/div_sigma_const.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO0_BASALT" \
        --vel_mode zero --s_xy0 "$S_XY0"

    run_gen "$OUT_DIR/div_sigma_lin.0000" \
        "${COMMON_SINGLE[@]}" --rho "$RHO0_BASALT" \
        --vel_mode zero --s_xy0 "$S_XY0" --s_xy_grad "${S_XY_GRAD[@]}"

    # --- 2) Two-Material Interface Felder (Iron/Ice, two_materials_linear.cfg, Volume-Match) ---
    run_gen "$OUT_DIR/twomat_divv_const.0000" \
        "${COMMON_TWOMAT[@]}" --rho "$RHO0_IRON" --rho2 "$RHO0_ICE" \
        --vel_mode constant --v0 "${V0_CONST[@]}"

    run_gen "$OUT_DIR/twomat_divv_lin.0000" \
        "${COMMON_TWOMAT[@]}" --rho "$RHO0_IRON" --rho2 "$RHO0_ICE" \
        --vel_mode linear --v0 0.0 0.0 0.0 --v_grad "${V_GRAD_LIN[@]}"

    run_gen "$OUT_DIR/twomat_gradp_const.0000" \
        "${COMMON_TWOMAT[@]}" --rho "$RHO_PRESS_IRON" --rho2 "$RHO_PRESS_ICE" \
        --vel_mode zero

    run_gen "$OUT_DIR/twomat_gradp_lin.0000" \
        "${COMMON_TWOMAT[@]}" \
        --rho "$RHO_PRESS_IRON" --rho_grad "${RHO_GRAD_IRON[@]}" \
        --rho2 "$RHO_PRESS_ICE" --rho_grad2 "${RHO_GRAD_ICE[@]}" \
        --vel_mode zero

    run_gen "$OUT_DIR/twomat_div_sigma_const.0000" \
        "${COMMON_TWOMAT[@]}" --rho "$RHO0_IRON" --rho2 "$RHO0_ICE" \
        --vel_mode zero --s_xy0 "$S_XY0"

    run_gen "$OUT_DIR/twomat_div_sigma_lin.0000" \
        "${COMMON_TWOMAT[@]}" --rho "$RHO0_IRON" --rho2 "$RHO0_ICE" \
        --vel_mode zero --s_xy0 "$S_XY0" --s_xy_grad "${S_XY_GRAD[@]}"
done

echo "Done! All grid & jitter inputs checked/generated in '$IN_BASE'."
