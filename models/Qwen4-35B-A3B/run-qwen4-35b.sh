#!/usr/bin/env bash
# Start Qwen4-35B-A3B on one or two AMD Radeon AI PRO R9700s.
#   bash run-qwen4-35b.sh [--gpu N|A,B] [--cache DIR] [--port P] [--listen ADDR] [--image REF] [--dry-run] [entrypoint options]
# Entrypoint options (see --help): --weights 3bit|4bit|3bit-lowrefusal|4bit-lowrefusal, --kv fp8|bf16,
# --max-model-len N, --max-num-seqs N, --thinking off|on, --api-key KEY,
# --weights-dir DIR (a folder you downloaded yourself, mounted read-only).
# --dry-run prints the docker command and starts nothing.
# --listen ADDR is the host address the API port is published on: 127.0.0.1 (default) answers only this machine;
# --listen 0.0.0.0 publishes it on every interface (then set --api-key).
# --gpu N picks the N-th R9700 (0 = the first by PCI address); the card is found by its PCI ids, not a fixed name.
# --gpu A,B starts one server on two R9700s (3bit and 4bit; the other mode flags are refused there).
set -euo pipefail
IMAGE=${PAITON_Q4_IMAGE:-ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261222-r2.6}
GPU=0 CACHE=${HOME}/paiton-models/qwen4-35b PORT=8000 LISTEN=127.0.0.1 DRY=0 ARGS=() MOUNTS=()
while (($#)); do
  case $1 in
    --gpu) GPU=$2; shift 2;; --cache) CACHE=$2; shift 2;; --port) PORT=$2; shift 2;; --listen) LISTEN=$2; shift 2;;
    --image) IMAGE=$2; shift 2;; --dry-run) DRY=1; shift;;
    --weights-dir) MOUNTS+=(-v "$(realpath "$2"):/weights:ro"); ARGS+=(--weights-dir /weights); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done

# R9700 = vendor 0x1002, device 0x7551; any other AMD GPU is refused (this release is measured on the R9700 only)
cards=()
for d in /sys/class/drm/renderD*; do
  [[ $(cat "$d/device/vendor" 2>/dev/null) == 0x1002 && $(cat "$d/device/device" 2>/dev/null) == 0x7551 ]] || continue
  cards+=("$(basename "$(readlink -f "$d/device")") /dev/dri/$(basename "$d")")
done
((${#cards[@]})) || { echo 'No AMD Radeon AI PRO R9700 found (PCI 1002:7551).' >&2; exit 1; }
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort)
# --gpu A,B starts one server on two cards (the image's --tp 2)
GPU2=; [[ $GPU == *,* ]] && { GPU2=${GPU#*,}; GPU=${GPU%%,*}; }
for g in $GPU $GPU2; do
  [[ $g =~ ^[0-9]+$ ]] && ((g < ${#cards[@]})) || { echo "--gpu $g: only ${#cards[@]} R9700 found" >&2; exit 1; }
done
[[ $GPU != "$GPU2" ]] || { echo "--gpu $GPU,$GPU2: name two different cards" >&2; exit 1; }
RENDER=${cards[$GPU]#* }
TP=(); [[ -n $GPU2 ]] && { TP=(--device "${cards[$GPU2]#* }"); ARGS+=(--tp 2); }

TTY=(); [[ -t 0 ]] && TTY=(-it)
CMD=(docker run --rm "${TTY[@]}" --name "paiton-qwen4-35b-$PORT" --device /dev/kfd --device "$RENDER" "${TP[@]}"
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$RENDER")" --ipc host
  -p "$LISTEN:$PORT:8000" -v "$CACHE:/models/cache" "${MOUNTS[@]}" "$IMAGE" "${ARGS[@]}")
echo "GPU: ${cards[$GPU]}${GPU2:+ + ${cards[$GPU2]}}"
if ((DRY)); then printf '%q ' "${CMD[@]}"; echo; exit 0; fi  # dry run: print the command, start no container
mkdir -p "$CACHE"
exec "${CMD[@]}"
