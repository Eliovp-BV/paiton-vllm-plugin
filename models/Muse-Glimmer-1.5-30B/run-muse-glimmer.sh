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
IMAGE=${PAITON_GLIMMER_IMAGE:-ghcr.io/eliovp/paiton-vllm-plugin:muse-glimmer-1.5-30b-rocm10-vllm033-20261228-r2}
KEY=() GPU=0 CACHE=${HOME}/paiton-models/muse-glimmer-1.5-30b PORT=8000 LISTEN=127.0.0.1 DRY=0 ARGS=() MOUNTS=()
stop() { echo "$1" >&2; exit 1; }
paiton_banner() { # $1 = what starts, e.g. "Muse-Glimmer-1.5-30B | 3-bit weights". To stderr, only in a terminal, so scripts and logs stay as they are
  [ -t 2 ] || return 0
  local y='' z=''
  if [ -z "${NO_COLOR:-}" ] && [ "${TERM:-dumb}" != dumb ]; then y=$'\033[1;33m' z=$'\033[0m'; fi
  printf '%s' "$y" >&2
  cat >&2 <<'LOGO'

██████   █████  ██ ████████  ██████  ███    ██
██   ██ ██   ██ ██    ██    ██    ██ ████   ██
██████  ███████ ██    ██    ██    ██ ██ ██  ██
██      ██   ██ ██    ██    ██    ██ ██  ██ ██
██      ██   ██ ██    ██     ██████  ██   ████
                                     by Eliovp
LOGO
  printf '%s\n%s\n\n' "$z" "$1" >&2
}
while (($#)); do
  case $1 in --gpu=*|--cache=*|--port=*|--listen=*|--api-key=*|--image=*|--weights-dir=*|--draft-dir=*) set -- "${1%%=*}" "${1#*=}" "${@:2}";; esac
  case $1 in --gpu|--cache|--port|--listen|--api-key|--image|--weights-dir|--draft-dir) [[ -n ${2-} && $2 != --* ]] || stop "$1 needs a value behind it";; esac
  case $1 in --cache|--weights-dir|--draft-dir) [[ $2 != '~' && $2 != '~/'* ]] || set -- "$1" "$HOME${2:1}" "${@:3}";; esac  # the shell leaves the ~ of --cache=~/x alone
  case $1 in --weights-dir|--draft-dir) [[ -d $2 ]] || stop "$1 $2: no such folder";; esac  # docker would make an empty one that belongs to root
  case $1 in
    --gpu) GPU=$2; shift 2;; --cache) CACHE=$(realpath -m "$2"); shift 2;; --port) PORT=$2; shift 2;; --listen) LISTEN=$2; shift 2;;
    --api-key) export VLLM_API_KEY=$2; KEY=(-e VLLM_API_KEY); shift 2;;  # by name: docker's command line does not show the key
    --image) IMAGE=$2; shift 2;; --dry-run) DRY=1; shift;;
    --weights-dir) MOUNTS+=(-v "$(realpath "$2"):/weights:ro"); ARGS+=(--weights-dir /weights); shift 2;;
    --draft-dir) MOUNTS+=(-v "$(realpath "$2"):/draft:ro"); ARGS+=(--draft-dir /draft); shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done

[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && ((PORT < 65536)) || stop "--port $PORT: a number from 1 to 65535"

# R9700 = vendor 0x1002, device 0x7551; any other GPU is refused (this release is measured on the R9700 only)
cards=()
for d in "${PAITON_SYSFS:-/sys}"/class/drm/renderD*; do
  [[ $(cat "$d/device/vendor" 2>/dev/null) == 0x1002 && $(cat "$d/device/device" 2>/dev/null) == 0x7551 ]] || continue
  cards+=("$(basename "$(readlink -f "$d/device")") /dev/dri/$(basename "$d")")
done
((${#cards[@]})) || { echo 'No AMD Radeon AI PRO R9700 found (PCI 1002:7551).' >&2; exit 1; }
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort)
[[ $GPU != *,* ]] || { echo "--gpu $GPU: not in this version; it runs on one card" >&2; exit 1; }
[[ $GPU =~ ^(0|[1-9][0-9]?)$ ]] || stop "--gpu $GPU: a number, 0 is the first R9700"
((GPU < ${#cards[@]})) || stop "--gpu $GPU: only ${#cards[@]} R9700 found, 0 is the first"
RENDER=${cards[$GPU]#* }

TTY=(); [[ -t 0 ]] && TTY=(-it)
CMD=(docker run --rm "${TTY[@]}" --name "paiton-muse-glimmer-$PORT" --device /dev/kfd --device "$RENDER"
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$RENDER")" --ipc host --ulimit core=0
  "${KEY[@]}" -p "$LISTEN:$PORT:8000" -v "$CACHE:/models/cache" "${MOUNTS[@]}" "$IMAGE" "${ARGS[@]}")
echo "GPU: ${cards[$GPU]}"
if ((DRY)); then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
[[ $IMAGE != TBD ]] || { echo 'No image is pinned yet: pass --image REF.' >&2; exit 1; }
mkdir -p "$CACHE"
START=3bit
for ((i = 0; i < ${#ARGS[@]}; i++)); do  # which weights start; empty: this call starts no server, so no logo
  case ${ARGS[i]} in --weights) START=${ARGS[i+1]-};; --weights=*) START=${ARGS[i]#*=};; -h|--help|--download-only) START=; break;; esac
done
case $START in 3bit|3bit-r[12]|4bit|4bit-r[12]) paiton_banner "Muse-Glimmer-1.5-30B | ${START:0:1}-bit weights | eliovp.com" || :;; esac
exec "${CMD[@]}"
