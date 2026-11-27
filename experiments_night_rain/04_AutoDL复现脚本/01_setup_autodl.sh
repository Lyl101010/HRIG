#!/usr/bin/env bash
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-/root/autodl-tmp/hrig_exp}"
HRIG_REPO_URL="${HRIG_REPO_URL:-https://github.com/Lyl101010/HRIG.git}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ENV_NAME="${ENV_NAME:-hrig}"
MAX_MASKS_PER_DIR="${MAX_MASKS_PER_DIR:-30}"
KEEP_RAIN_ARCHIVE="${KEEP_RAIN_ARCHIVE:-0}"
FORCE_REINSTALL="${FORCE_REINSTALL:-0}"
[[ "$MAX_MASKS_PER_DIR" =~ ^[0-9]+$ ]] || { printf 'MAX_MASKS_PER_DIR must be a non-negative integer\n' >&2; exit 2; }
[[ "$KEEP_RAIN_ARCHIVE" == 0 || "$KEEP_RAIN_ARCHIVE" == 1 ]] || { printf 'KEEP_RAIN_ARCHIVE must be 0 or 1\n' >&2; exit 2; }
[[ "$FORCE_REINSTALL" == 0 || "$FORCE_REINSTALL" == 1 ]] || { printf 'FORCE_REINSTALL must be 0 or 1\n' >&2; exit 2; }
if [[ -f /etc/network_turbo ]]; then
    set +u
    source /etc/network_turbo
    set -euo pipefail
fi
export HF_ENDPOINT

if ! command -v conda >/dev/null 2>&1; then
    for conda_bin in /opt/conda/bin /root/miniconda3/bin; do
        if [[ -d "$conda_bin" ]]; then
            export PATH="$conda_bin:$PATH"
        fi
    done
fi

mkdir -p "$EXP_ROOT"
EXP_ROOT="$(cd "$EXP_ROOT" && pwd)"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$EXP_ROOT/.conda_pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$EXP_ROOT/.pip_cache}"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
ENV_PREFIX="${ENV_PREFIX:-$EXP_ROOT/conda_envs/$ENV_NAME}"
repo="$EXP_ROOT/HRIG"
if [[ ! -d "$repo" ]]; then
    git clone "$HRIG_REPO_URL" "$repo"
fi
hrig="$repo/HRIGNet"
[[ -f "$hrig/predict_real.py" ]] || { printf 'Missing HRIGNet checkout: %s\n' "$hrig" >&2; exit 1; }

if [[ -d /root/autodl-pub ]]; then
    bdd="$(find /root/autodl-pub -type d -iname bdd -print -quit)"
    printf 'AutoDL public BDD: %s\n' "${bdd:-no bdd directory found}"
else
    printf 'AutoDL public mount not found: /root/autodl-pub\n'
fi
mkdir -p "$hrig/logs"
printf 'Use AutoPanel Baidu Netdisk to upload the GDM and HRIGNet checkpoints.\n'
printf 'Place each checkpoint under %s/<run>/checkpoints/; place the HRIGNet config under %s/<hrig-run>/configs/.\n' "$hrig/logs" "$hrig/logs"

run=(conda run --no-capture-output -p "$ENV_PREFIX")
import_check='import torch, torchvision, pytorch_lightning, omegaconf, cv2, PIL, einops, kornia, clip, taming, huggingface_hub'
scratch="$(mktemp -d "$EXP_ROOT/.phase1-XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
if [[ "$FORCE_REINSTALL" == 0 && -x "$ENV_PREFIX/bin/python" ]] &&
    CUDA_VISIBLE_DEVICES='' "$ENV_PREFIX/bin/python" -c "$import_check" >/dev/null 2>&1; then
    printf 'Using existing environment: %s\n' "$ENV_PREFIX"
else
    packages=(python=3.8.5 pip=20.3 'pytorch=1.11.0=*cuda11.3*' torchvision=0.12.0 cudatoolkit=11.3 numpy=1.19.2)
    if [[ -f "$ENV_PREFIX/conda-meta/history" ]]; then
        conda install -y -p "$ENV_PREFIX" -c pytorch -c defaults "${packages[@]}"
    else
        conda create -y -p "$ENV_PREFIX" -c pytorch -c defaults "${packages[@]}"
    fi

    cat > "$scratch/constraints.txt" <<'EOF'
numpy==1.19.2
torch==1.11.0
torchvision==0.12.0
opencv-python-headless==4.5.5.64
scipy==1.7.3
scikit-image==0.19.3
pandas==1.4.4
altair==4.2.2
EOF
    "${run[@]}" python -m pip install --constraint "$scratch/constraints.txt" \
        albumentations==0.4.3 diffusers==0.16.1 opencv-python==4.1.2.30 \
        pudb==2019.2 invisible-watermark==0.1.5 imageio==2.9.0 imageio-ffmpeg==0.4.2 \
        pytorch-lightning==1.4.2 omegaconf==2.1.1 'test-tube>=0.7.5' \
        streamlit==1.12.2 einops==0.3.0 torch-fidelity==0.3.0 \
        transformers==4.19.2 torchmetrics==0.6.0 kornia==0.6 \
        Pillow==9.5.0 ipdb huggingface_hub==0.25.2 \
        --src "$EXP_ROOT/pip-src" \
        -e 'git+https://github.com/CompVis/taming-transformers.git@master#egg=taming-transformers' \
        -e 'git+https://github.com/openai/CLIP.git@main#egg=clip'
fi

vq="$hrig/models/first_stage_models/vq-f4"
mkdir -p "$vq"
if [[ ! -s "$vq/model.ckpt" ]]; then
    curl --fail --location --retry 3 \
        https://ommer-lab.com/files/latent-diffusion/vq-f4.zip -o "$scratch/vq-f4.zip"
    unzip -p "$scratch/vq-f4.zip" model.ckpt > "$scratch/model.ckpt"
    test -s "$scratch/model.ckpt"
    mv -- "$scratch/model.ckpt" "$vq/model.ckpt"
fi

rain_dir="$EXP_ROOT/data/hri_rain_streaks"
HF_HOME="$scratch/hf_cache" HF_HUB_CACHE="$scratch/hf_cache" \
    "${run[@]}" python - "$rain_dir" "$scratch/hf_cache" "$MAX_MASKS_PER_DIR" "$KEEP_RAIN_ARCHIVE" <<'PY'
import os
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

root = Path(sys.argv[1])
cache_dir = sys.argv[2]
limit = int(sys.argv[3])
keep_archive = sys.argv[4] == "1"
masks = root / "masks"
if masks.is_dir() and any(masks.iterdir()):
    sys.exit(0)

filename = "Rain streak database/rain-mask-wind.tar.gz"
retained = root / filename
archive = retained
if not retained.is_file():
    from huggingface_hub import hf_hub_download

    archive = Path(hf_hub_download(
        repo_id="Ian824/High-Resolution-Rainy-Image",
        repo_type="dataset",
        filename=filename,
        cache_dir=cache_dir,
        token=False,
    ))

root.mkdir(parents=True, exist_ok=True)
counts = Counter()
with TemporaryDirectory(prefix=".masks-", dir=root) as temporary:
    staged = Path(temporary) / "masks"
    staged.mkdir()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("Unsafe archive path: " + member.name)
            if limit and counts[name.parent] >= limit:
                continue
            destination = staged.joinpath(*name.parts)
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
            counts[name.parent] += 1
    if not counts:
        raise ValueError("No mask images in " + str(archive))
    if keep_archive and archive != retained:
        retained.parent.mkdir(parents=True, exist_ok=True)
        os.replace(archive.resolve(), retained)
    os.replace(staged, masks)
PY
CUDA_VISIBLE_DEVICES='' "${run[@]}" python -c "$import_check"
printf 'ENV_PREFIX: %s\nVQ checkpoint: %s\nRain masks for --rain-streaks-dir: %s\n' \
    "$ENV_PREFIX" "$vq/model.ckpt" "$rain_dir/masks"
