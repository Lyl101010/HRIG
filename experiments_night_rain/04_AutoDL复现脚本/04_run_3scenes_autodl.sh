#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-/root/autodl-tmp/hrig_exp}"
ENV_NAME="${ENV_NAME:-hrig}"
HRIG_LOGDIR="${HRIG_LOGDIR:-}"
HRIG_CKPT="${HRIG_CKPT:-last}"
GDM_CKPT="${GDM_CKPT:-}"
SEED="${SEED:-42}"
STEPS="${STEPS:-50}"

usage() {
    printf 'Usage: HRIG_LOGDIR=/path/to/hrig-run [GDM_CKPT=/path/to/gdm.ckpt] bash %q [--prepare-only | --infer-only]\n' "$0" >&2
    printf 'GDM_CKPT is required for preparation.\n' >&2
    exit 2
}

mode="${1:-}"
[[ "$#" -le 1 ]] || usage
if [[ "$#" -eq 1 ]]; then
    case "$mode" in
        --prepare-only|--infer-only) ;;
        *) usage ;;
    esac
fi
[[ -n "$HRIG_LOGDIR" && ( "$mode" == --infer-only || -n "$GDM_CKPT" ) ]] || usage
SCRIPTS_DIR="${SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
[[ "$EXP_ROOT" == /* ]] || EXP_ROOT="$PWD/$EXP_ROOT"
[[ "$HRIG_LOGDIR" == /* ]] || HRIG_LOGDIR="$PWD/$HRIG_LOGDIR"
if [[ -n "$GDM_CKPT" && "$GDM_CKPT" != /* ]]; then
    GDM_CKPT="$PWD/$GDM_CKPT"
fi

if ! command -v conda >/dev/null 2>&1; then
    for conda_bin in /opt/conda/bin /root/miniconda3/bin; do
        if [[ -d "$conda_bin" ]]; then
            export PATH="$conda_bin:$PATH"
        fi
    done
fi
ENV_PREFIX="${ENV_PREFIX:-$EXP_ROOT/conda_envs/$ENV_NAME}"
[[ "$ENV_PREFIX" == /* ]] || ENV_PREFIX="$PWD/$ENV_PREFIX"
if [[ -x "$ENV_PREFIX/bin/python" ]]; then
    run_py=("$ENV_PREFIX/bin/python")
elif [[ -d "$ENV_PREFIX" ]]; then
    run_py=(conda run --no-capture-output -p "$ENV_PREFIX" python)
else
    run_py=(conda run --no-capture-output -n "$ENV_NAME" python)
fi
hrig="$EXP_ROOT/HRIG/HRIGNet"
data="$EXP_ROOT/phase1_3scenes"
configs="$HRIG_LOGDIR/configs"
pred_config=pred_bdd_night_resize.yaml
vq_ckpt="$hrig/models/first_stage_models/vq-f4/model.ckpt"

if [[ "$mode" != --infer-only ]]; then
    "${run_py[@]}" "$SCRIPTS_DIR/02_prepare_phase1_data.py" \
        --input-images-dir "$SCRIPTS_DIR/phase1_inputs/inputs" \
        --rain-streaks-dir "$EXP_ROOT/data/hri_rain_streaks/masks" \
        --num-clear 3 --masks-per-level 1 --seed "$SEED" --output-dir "$data"

    config=''
    for candidate in "$configs"/*.yaml; do
        base="${candidate##*/}"
        [[ -f "$candidate" && "$base" != pred_*.yaml && "$base" != *-lightning.yaml ]] || continue
        config="$candidate"
        break
    done
    if [[ -z "$config" ]]; then
        printf 'No model YAML (excluding pred_*.yaml and *-lightning.yaml) found in %s\n' "$configs" >&2
        exit 1
    fi
    cp -- "$data/$pred_config" "$configs/"
    "${run_py[@]}" "$SCRIPTS_DIR/03_phase1_patch_and_grid.py" patch-hrig \
        --predict-real "$hrig/predict_real.py" --rain-real "$hrig/hrig_blender/data/rainReal.py" \
        --config "$config" --gdm-ckpt "$GDM_CKPT" --vq-ckpt "$vq_ckpt"
fi

if [[ "$mode" == --prepare-only ]]; then
    (
        cd "$hrig"
        CUDA_VISIBLE_DEVICES='' "${run_py[@]}" - \
            "$HRIG_LOGDIR" "$HRIG_CKPT" "$GDM_CKPT" "$vq_ckpt" "$config" "$configs/$pred_config" <<'PY'
import sys
from pathlib import Path

from omegaconf import OmegaConf
from hrig_blender.data.rainReal import RainBlenderReal

def check_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise SystemExit(f"Missing or empty checkpoint: {checkpoint}")


logdir, hrig_ckpt, gdm_ckpt, vq_ckpt, config, pred_config = sys.argv[1:]
for checkpoint in (
    Path(logdir) / "checkpoints" / (hrig_ckpt + ".ckpt"),
    gdm_ckpt,
    vq_ckpt,
):
    check_checkpoint(checkpoint)

model = OmegaConf.load(config).model.params
for checkpoint in (
    model.gdm_config.params.ckpt_path,
    model.first_stage_config.params.ckpt_path,
    model.gdm_config.params.first_stage_config.params.ckpt_path,
):
    check_checkpoint(checkpoint)

pred_cfg = OmegaConf.load(pred_config)
ds = RainBlenderReal(**pred_cfg.data.params.validation.params)
assert len(ds) >= 1, "RainBlenderReal dataset is empty"
sample = ds[0]
required_keys = {"background", "rain_layer", "background_path", "rain_layer_path", "intensity", "wind"}
missing_keys = required_keys.difference(sample)
assert not missing_keys, f"RainBlenderReal sample is missing keys: {sorted(missing_keys)}"
print(f"Dataset length: {len(ds)}")
print("PREFLIGHT_OK")
PY
    )
    exit 0
fi

if [[ "$mode" == --infer-only ]]; then
    for prepared_file in "$data/infer_manifest.json" "$configs/$pred_config"; do
        if [[ ! -f "$prepared_file" ]]; then
            printf 'Missing prepared file: %s. Run --prepare-only first.\n' "$prepared_file" >&2
            exit 1
        fi
    done
    if ! "${run_py[@]}" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'; then
        printf 'GPU/CUDA is not available in the inference environment. Start the AutoDL instance in GPU mode.\n' >&2
        exit 1
    fi
fi

(
    cd "$hrig"
    "${run_py[@]}" predict_real.py -r "$HRIG_LOGDIR" -c "$HRIG_CKPT" \
        --pred "$pred_config" --useResize True --steps "$STEPS" --seed "$SEED" --pred_name 3scenes
)

"${run_py[@]}" "$SCRIPTS_DIR/03_phase1_patch_and_grid.py" make-grid \
    --manifest "$data/infer_manifest.json" --data-root "$data" \
    --pred-dir "$HRIG_LOGDIR/results-real-$HRIG_CKPT-3scenes" \
    --baseline-dir "$SCRIPTS_DIR/phase1_inputs/baseline_intrinsic_weather" --output-dir "$data/grids"
