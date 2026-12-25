#!/usr/bin/env bash
# Start Muse-Glimmer-1.5-30B on one AMD Radeon AI PRO R9700.
#   bash run-muse-glimmer.sh [--gpu N] [--cache DIR] [--port P] [--listen ADDR] [--image REF] [--dry-run] [options]
# Options of the server (see --help): --weights 3bit|4bit, --kv fp8|bf16, --max-model-len N, --max-num-seqs N, --no-prefix-cache, --fix-date, --metrics,
# --api-key KEY, --weights-dir DIR and --draft-dir DIR (folders you downloaded yourself, mounted read-only).
# --dry-run prints the docker command and starts nothing.
# --listen ADDR is the host address the API port is published on: 127.0.0.1 (default) answers only this machine;
# --listen 0.0.0.0 publishes it on every interface (then set --api-key).
# --gpu N picks the N-th R9700 (0 = the first by PCI address); the card is found by its PCI ids, not a fixed name.
set -euo pipefail
IMAGE=${PAITON_GLIMMER_IMAGE:-ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261225-r1.1}
KEY=() GPU=0 CACHE=${HOME}/paiton-models/muse-glimmer-1.5-30b PORT=8000 LISTEN=127.0.0.1 DRY=0 ARGS=() MOUNTS=()
while (($#)); do
  case $1 in
    --gpu) GPU=$2; shift 2;; --cache) CACHE=$2; shift 2;; --port) PORT=$2; shift 2;; --listen) LISTEN=$2; shift 2;;
    --api-key) export VLLM_API_KEY=$2; KEY=(-e VLLM_API_KEY); shift 2;;  # by name: docker's command line does not show the key
    --image) IMAGE=$2; shift 2;; --dry-run) DRY=1; shift;;
    --weights-dir) MOUNTS+=(-v "$(realpath "$2"):/weights:ro"); ARGS+=(--weights-dir /weights); shift 2;;
    --draft-dir) MOUNTS+=(-v "$(realpath "$2"):/draft:ro"); ARGS+=(--draft-dir /draft); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done

# R9700 = vendor 0x1002, device 0x7551; any other GPU is refused (this release is measured on the R9700 only)
cards=()
for d in "${PAITON_SYSFS:-/sys}"/class/drm/renderD*; do
  [[ $(cat "$d/device/vendor" 2>/dev/null) == 0x1002 && $(cat "$d/device/device" 2>/dev/null) == 0x7551 ]] || continue
  cards+=("$(basename "$(readlink -f "$d/device")") /dev/dri/$(basename "$d")")
done
((${#cards[@]})) || { echo 'No AMD Radeon AI PRO R9700 found (PCI 1002:7551).' >&2; exit 1; }
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort)
[[ $GPU != *,* ]] || { echo "--gpu $GPU: not in this version; it runs on one card" >&2; exit 1; }
[[ $GPU =~ ^[0-9]+$ ]] && ((GPU < ${#cards[@]})) || { echo "--gpu $GPU: only ${#cards[@]} R9700 found" >&2; exit 1; }
RENDER=${cards[$GPU]#* }

TTY=(); [[ -t 0 ]] && TTY=(-it)
CMD=(docker run --rm "${TTY[@]}" --name "paiton-muse-glimmer-$PORT" --device /dev/kfd --device "$RENDER"
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$RENDER")" --ipc host --ulimit core=0
  "${KEY[@]}" -p "$LISTEN:$PORT:8000" -v "$CACHE:/models/cache" "${MOUNTS[@]}" "$IMAGE" "${ARGS[@]}")
echo "GPU: ${cards[$GPU]}"
if ((DRY)); then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
[[ $IMAGE != TBD ]] || { echo 'No image is pinned yet: pass --image REF.' >&2; exit 1; }
mkdir -p "$CACHE"
exec "${CMD[@]}"
