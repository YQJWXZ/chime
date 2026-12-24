#!/usr/bin/env bash
# Installs the runtime model packs used by the Linux CPU backend (rerank, voice, rewrite).
#
# Usage:
#   packaging/linux/install-models.sh [--set all|rerank|voice|rewrite] [--force]
#
# Models are installed under ${CHIME_DATA_DIR:-${XDG_DATA_HOME:-~/.local/share}/chime}:
#   neural/                v0.30.0 text reranker bundle (~145 MB zip)
#   models/voice/          v0.23.0 Qwen3-ASR 0.6B standard voice pack (~478 MB zip)
#   models/rewrite/        Qwen3-1.7B-4bit base (~923 MB safetensors) + v0.40.0 rewrite LoRA
#
# Requires curl, unzip, and sha256sum. Override the Hugging Face endpoint with CHIME_HF_ENDPOINT.
set -euo pipefail

set_name="all"
force=0
while [ $# -gt 0 ]; do
    case "$1" in
        --set)
            set_name="${2:-}"
            shift 2
            ;;
        --set=*)
            set_name="${1#*=}"
            shift
            ;;
        --force)
            force=1
            shift
            ;;
        -h|--help)
            sed -n '2,17p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "$set_name" in
    all|rerank|voice|rewrite) ;;
    *)
        echo "ERROR: --set must be one of all, rerank, voice, rewrite" >&2
        exit 2
        ;;
esac

for tool in curl unzip sha256sum; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: required tool '$tool' is not installed" >&2
        exit 2
    fi
done

data_root="${CHIME_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/chime}"
hf_endpoint="${CHIME_HF_ENDPOINT:-https://huggingface.co}"
tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/chime-models.XXXXXX")"
trap 'rm -rf "$tmp_root"' EXIT

download_zip() {
    local url="$1" sha="$2" out="$3" label="$4"
    echo "==> Downloading $label"
    curl -fL --retry 5 --retry-all-errors --retry-delay 2 --progress-bar -o "$out" "$url"
    local actual
    actual="$(sha256sum "$out" | awk '{print $1}')"
    if [ "$actual" != "$sha" ]; then
        echo "ERROR: checksum mismatch for $label: got $actual, expected $sha" >&2
        exit 1
    fi
}

install_rerank() {
    local target="$data_root/neural"
    if [ "$force" -eq 0 ] && [ -f "$target/config.json" ] && [ -f "$target/model.safetensors" ]; then
        echo "==> Rerank bundle already present at $target (use --force to replace)"
        return
    fi
    local zip="$tmp_root/rerank.zip" extract="$tmp_root/rerank"
    download_zip \
        "https://github.com/tyrchen/chime/releases/download/v0.30.0/chime-base-model-v0.30.0.zip" \
        "8134fbb6fcf728a60bccc3b6ab51629b36e6e3351704adccf8d544f82f864378" \
        "$zip" "rerank bundle v0.30.0"
    mkdir -p "$extract"
    unzip -q "$zip" -d "$extract"
    mkdir -p "$data_root"
    rm -rf "$target"
    mv "$extract/neural" "$target"
    echo "==> Installed rerank bundle to $target"
}

install_voice() {
    local target="$data_root/models/voice"
    if [ "$force" -eq 0 ] && [ -f "$target/voice_config.json" ] && [ -f "$target/model.safetensors" ]; then
        echo "==> Voice pack already present at $target (use --force to replace)"
        return
    fi
    local zip="$tmp_root/voice.zip" extract="$tmp_root/voice"
    download_zip \
        "https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip" \
        "5de82510d1fd05757320e4f14eb38f5862c5ef6acf1cffc8504e40c02ea685bf" \
        "$zip" "voice pack qwen3-asr-0.6b-a4e8d4-g64"
    mkdir -p "$extract"
    unzip -q "$zip" -d "$extract"
    mkdir -p "$target"
    cp -a "$extract/qwen3-asr-0.6b-a4e8d4-g64/." "$target/"
    echo "==> Installed voice pack to $target"
}

install_rewrite() {
    local target="$data_root/models/rewrite"
    mkdir -p "$target"

    local lora_zip="$tmp_root/rewrite-lora.zip" lora_extract="$tmp_root/rewrite-lora"
    if [ "$force" -eq 1 ] || [ ! -f "$target/rewrite_lora.safetensors" ] || [ ! -f "$target/rewrite_lora_config.json" ]; then
        download_zip \
            "https://github.com/tyrchen/chime/releases/download/v0.40.0/chime-rewrite-lora-qwen3-1.7b-r16-v16.zip" \
            "d91812a70716e7d8af3dc476118b9e50d0657876e3223b14b7c06c5b21ad5c66" \
            "$lora_zip" "rewrite LoRA v0.40.0"
        mkdir -p "$lora_extract"
        unzip -q "$lora_zip" -d "$lora_extract"
        cp -a "$lora_extract/rewrite_lora.safetensors" "$lora_extract/rewrite_lora_config.json" "$target/"
    else
        echo "==> Rewrite LoRA already present at $target"
    fi

    local base_files=(
        config.json model.safetensors tokenizer.json tokenizer_config.json
        vocab.json merges.txt added_tokens.json special_tokens_map.json
    )
    local need_base=0
    for f in "${base_files[@]}"; do
        if [ "$force" -eq 1 ] || [ ! -s "$target/$f" ]; then
            need_base=1
            break
        fi
    done
    if [ "$need_base" -eq 0 ]; then
        echo "==> Rewrite base model already present at $target"
        return
    fi

    echo "==> Downloading Qwen3-1.7B-4bit base files from Hugging Face"
    for f in "${base_files[@]}"; do
        echo "    $f"
        curl -fL --retry 5 --retry-all-errors --retry-delay 2 -sS -o "$target/$f.tmp" \
            "$hf_endpoint/mlx-community/Qwen3-1.7B-4bit/resolve/main/$f"
        mv "$target/$f.tmp" "$target/$f"
    done
    echo "==> Installed rewrite model and LoRA to $target"
}

mkdir -p "$data_root/models"
case "$set_name" in
    rerank) install_rerank ;;
    voice) install_voice ;;
    rewrite) install_rewrite ;;
    all)
        install_rerank
        install_voice
        install_rewrite
        ;;
esac
echo "Model installation complete under $data_root"
