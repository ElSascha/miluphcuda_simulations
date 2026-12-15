#!/bin/bash
#SBATCH --job-name=rhs_matrix
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

# Cluster-Module (passend zur funktionierenden run.sh)
module load devel/cuda/12.6
module load lib/hdf5/1.12-gnu-11.4
module load devel/miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate miluphcuda

# Wichtig für Matplotlib auf Slurm-Knoten ohne Display:
export MPLBACKEND=Agg

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${WORKSPACE:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
PLOT_SCRIPT="$BASE/scripts/plot_error_slice.py"
INIT_PLOT_SCRIPT="$BASE/scripts/plot_initial_fields.py"
RUN_DIR="$BASE/runs/01_rhs_consistency"
INIT_PLT_BASE="$RUN_DIR/plots/initial_fields"
CFG_SINGLE="$BASE/configs/basalt_murnaghan.cfg"
CFG_TWOMAT="$BASE/configs/two_materials_linear.cfg"
SUMMARY_FILE="$RUN_DIR/plots/all_error_summaries.txt"
SUMMARY_CSV="$RUN_DIR/plots/summary.csv"

# Expliziter SPH-Kernel für alle Methoden (z.B. cubic_spline oder wendlandc2)
KERNEL="${KERNEL:-cubic_spline}"

mkdir -p "$RUN_DIR/plots"
: > "$SUMMARY_FILE"
: > "$SUMMARY_CSV"

# --- Analytische Zielwerte (passend zu deinen *.0000 Inputs anpassen!) ---
# Beispiel: --v_grad 2.0 -3.0 0.0  => div(v) = -1.0
DIVV_LIN_TARGET="-1.0"
# Single-Material Basalt: K=26.7e9, rho_0=2700, --rho_grad 10.0 -20.0 0.0 => (K/rho_0)*g
GRADP_LIN_TARGET=("9.88888889e7" "-1.97777778e8" "0.0")
# Two-Material Iron/Ice (two_materials_linear.cfg): exakt grad(P) = (1.0e8, -2.0e8, 0.0) Pa/m
TWOMAT_GRADP_LIN_TARGET=("1.0e8" "-2.0e8" "0.0")
# Beispiel: S_xy = tau_0 + g * (y - y_c) mit g = 1.0e6 => div(sigma) = (g, 0, 0)
DIVSIGMA_LIN_TARGET=("1.0e6" "0.0" "0.0")

# Methoden, Verteilungen und Felder (fehlende Binaries/Inputs werden sauber übersprungen)
METHODS=("no_corr" "skgc_rhoj" "skgc_rhoi" "rkgc" "fsisph" "fsisph_rkgc")
DISTS=("grid" "jitter" "brelax")
FIELDS=(
    "divv_const" "divv_lin"
    "gradp_const" "gradp_lin"
    "div_sigma_const" "div_sigma_lin"
    "twomat_divv_const" "twomat_divv_lin"
    "twomat_gradp_const" "twomat_gradp_lin"
    "twomat_div_sigma_const" "twomat_div_sigma_lin"
)

# Lesbare Namen für automatische Plot-Titel
declare -A METHOD_LABEL=(
    ["no_corr"]="No correction"
    ["skgc_rhoj"]="SKGC (m_j/rho_j)"
    ["skgc_rhoi"]="SKGC (m_j/rho_i)"
    ["rkgc"]="RKGC"
    ["fsisph"]="FSISPH"
    ["fsisph_rkgc"]="FSISPH + RKGC"
)
declare -A DIST_LABEL=(
    ["grid"]="regular grid"
    ["jitter"]="jittered distribution"
    ["brelax"]="B-relaxed distribution"
)
declare -A FIELD_LABEL=(
    ["divv_const"]="constant velocity field"
    ["divv_lin"]="linear velocity field"
    ["gradp_const"]="constant pressure field"
    ["gradp_lin"]="linear pressure field"
    ["div_sigma_const"]="constant shear stress field"
    ["div_sigma_lin"]="linear shear stress field"
    ["twomat_divv_const"]="Iron/Ice constant velocity field"
    ["twomat_divv_lin"]="Iron/Ice linear velocity field"
    ["twomat_gradp_const"]="Iron/Ice constant pressure field"
    ["twomat_gradp_lin"]="Iron/Ice linear pressure field"
    ["twomat_div_sigma_const"]="Iron/Ice constant shear stress field"
    ["twomat_div_sigma_lin"]="Iron/Ice linear shear stress field"
)

# Einheitlicher Plot-Style für die Masterarbeit (optional --err_vmin 1e-16 --err_vmax 1e1 ergänzen)
FONT_STYLE=(
    --label_fontsize 18
    --title_fontsize 20
    --tick_fontsize 15
    --heatmap_fontsize 18
    --tick_heatmap_fontsize 15
)
PLOT_STYLE=(
    --log_error
    "${FONT_STYLE[@]}"
)

# Merkt sich, für welche (dist:field)-Kombination das Anfangsfeld schon geplottet wurde (nur 1x nötig)
declare -A INIT_PLOTTED=()

for method in "${METHODS[@]}"; do
    BIN="$BASE/binaries/$method/miluphcuda"
    [[ -x "$BIN" ]] || { echo "[SKIP] $method (binary missing: $BIN)"; continue; }

    for dist in "${DISTS[@]}"; do
        OUT_DIR="$RUN_DIR/results/$method/$dist"
        PLT_DIR="$RUN_DIR/plots/$method/$dist"
        mkdir -p "$OUT_DIR" "$PLT_DIR"

        # Bei B-Relaxation können Partikel aus der ursprünglichen z-Schicht driften -> slab-Slicing
        if [[ "$dist" == "brelax" ]]; then
            SLICE_METHOD="slab"
        else
            SLICE_METHOD="auto"
        fi

        for field in "${FIELDS[@]}"; do
            SRC_INPUT="$RUN_DIR/inputs/$dist/${field}.0000"
            [[ -f "$SRC_INPUT" ]] || { echo "[SKIP] $SRC_INPUT missing"; continue; }

            # Material-Config & Interface-Option je nach Einzel- vs. Zwei-Material-Test wählen
            if [[ "$field" == twomat_* ]]; then
                CFG="$CFG_TWOMAT"
                IFACE_ARGS=(--interface_axis "x")
            else
                CFG="$CFG_SINGLE"
                IFACE_ARGS=()
            fi

            # 1) RHS-Run auf der GPU (genau 1 RHS-Call mit -n 0)
            ln -sf "$SRC_INPUT" "$OUT_DIR/${field}.0000"
            if ! (
                cd "$OUT_DIR"
                "$BIN" -n 0 -H -A -k "$KERNEL" \
                    -f "${field}.0000" \
                    -m "$CFG" \
                    -c "${field}_conserved.log" \
                    > "${field}.log" 2>&1
            ); then
                echo "[ERROR] miluphcuda failed for method=$method dist=$dist field=$field (see $OUT_DIR/${field}.log)" >&2
                exit 1
            fi

            H5_FILE="$OUT_DIR/${field}.0001.h5"
            PNG_FILE="$PLT_DIR/${field}_${dist}_xy_plane_error.png"
            TITLE="2D slice of a ${FIELD_LABEL[$field]} (${DIST_LABEL[$dist]}, ${METHOD_LABEL[$method]})"

            # 2) Passenden Modus & Sollwert je Feld wählen
            case "$field" in
                divv_const|twomat_divv_const)
                    MODE_ARGS=(--mode "divv" --target_divv 0.0)
                    INIT_ARGS=(--kind "vel" --profile_axis "x")
                    ;;
                divv_lin|twomat_divv_lin)
                    MODE_ARGS=(--mode "divv" --target_divv "$DIVV_LIN_TARGET")
                    INIT_ARGS=(--kind "vel" --profile_axis "x")
                    ;;
                gradp_const|twomat_gradp_const)
                    MODE_ARGS=(--mode "gradp" --target_vec 0.0 0.0 0.0)
                    INIT_ARGS=(--kind "pressure" --profile_axis "x")
                    ;;
                gradp_lin)
                    MODE_ARGS=(--mode "gradp" --target_vec "${GRADP_LIN_TARGET[@]}")
                    INIT_ARGS=(--kind "pressure" --profile_axis "x")
                    ;;
                twomat_gradp_lin)
                    MODE_ARGS=(--mode "gradp" --target_vec "${TWOMAT_GRADP_LIN_TARGET[@]}")
                    INIT_ARGS=(--kind "pressure" --profile_axis "x")
                    ;;
                div_sigma_const|div_sigma_lin)
                    if [[ "$field" == "div_sigma_const" ]]; then
                        MODE_ARGS=(--mode "div_sigma" --target_vec 0.0 0.0 0.0)
                    else
                        MODE_ARGS=(--mode "div_sigma" --target_vec "${DIVSIGMA_LIN_TARGET[@]}")
                    fi
                    INIT_ARGS=(--kind "stress" --profile_axis "y")
                    ;;
                twomat_div_sigma_const|twomat_div_sigma_lin)
                    if [[ "$field" == "twomat_div_sigma_const" ]]; then
                        MODE_ARGS=(--mode "div_sigma" --target_vec 0.0 0.0 0.0)
                    else
                        MODE_ARGS=(--mode "div_sigma" --target_vec "${DIVSIGMA_LIN_TARGET[@]}")
                    fi
                    INIT_ARGS=(--kind "stress" --profile_axis "x")
                    ;;
            esac

            # 2b) Anfangsfelder einmalig pro (dist, field) plotten (aus *.0001.h5, damit EOS-/p gefüllt ist)
            INIT_KEY="${dist}:${field}"
            if [[ -z "${INIT_PLOTTED[$INIT_KEY]+x}" && -f "$INIT_PLOT_SCRIPT" ]]; then
                INIT_DIR="$INIT_PLT_BASE/$dist"
                mkdir -p "$INIT_DIR"
                INIT_PNG="$INIT_DIR/${field}_${dist}_initial_fields.png"
                INIT_TITLE="Initial fields: ${FIELD_LABEL[$field]} (${DIST_LABEL[$dist]})"
                python3 "$INIT_PLOT_SCRIPT" \
                    -f "$H5_FILE" \
                    --slice_method "$SLICE_METHOD" \
                    "${INIT_ARGS[@]}" \
                    "${IFACE_ARGS[@]}" \
                    "${FONT_STYLE[@]}" \
                    --title "$INIT_TITLE" \
                    -o "$INIT_PNG"
                INIT_PLOTTED["$INIT_KEY"]=1
            fi

            # 3) Plot erstellen & L2/L_inf-Zusammenfassung in TXT + CSV mitloggen
            {
                echo "------------------------------------------------------------"
                echo "RUN: method=$method | dist=$dist | field=$field | kernel=$KERNEL"
                python3 "$PLOT_SCRIPT" \
                    -f "$H5_FILE" \
                    --slice_method "$SLICE_METHOD" \
                    "${MODE_ARGS[@]}" \
                    "${IFACE_ARGS[@]}" \
                    "${PLOT_STYLE[@]}" \
                    --title "$TITLE" \
                    --csv_out "$SUMMARY_CSV" \
                    --meta_method "$method" \
                    --meta_dist "$dist" \
                    --meta_field "$field" \
                    -o "$PNG_FILE"
            } | tee -a "$SUMMARY_FILE"

        done
    done
done

echo "Done! All plots, '$SUMMARY_FILE' and '$SUMMARY_CSV' generated."
