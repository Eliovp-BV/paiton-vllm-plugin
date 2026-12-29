#!/usr/bin/env bash
# Start DeepSeek-V4.1-Flash-1214 on two AMD Radeon AI PRO R9700s.
#   bash run-ds41.sh [--models-dir DIR] [--port P] [--host ADDR] [--memory SIZE] [--image REF | --long-prompt-shortcut] [--dry-run] [entrypoint options]
# --models-dir DIR is the parent folder: the weights go into DIR/ds41-1214.
# Entrypoint options: --max-model-len N (65600), --pin auto|1|0 (auto), --split-balance auto|1|0 (auto),
# --offline (use only the weights in --models-dir).
# --host ADDR is the host address the API port is published on: 127.0.0.1 (default) answers only this machine.
# --dry-run prints the docker command and starts nothing.
# --long-prompt-shortcut reads prompts over 8,192 tokens faster by computing less of them (another image, off by default; see README).
set -euo pipefail
DEFAULT_IMAGE='ghcr.io/eliovp/paiton-vllm-plugin:deepseek-v41-flash-1214-rdna4-rocm10-vllm029-20261228-r3'   # a '}' inside ${VAR:-...} would end the expansion early
IMAGE=${PAITON_DS41_IMAGE:-$DEFAULT_IMAGE}
MODELS=${HOME}/paiton-models PORT=8000 HOST=127.0.0.1 MEM= DRY=0 SHORT=0 OWN=${PAITON_DS41_IMAGE:+PAITON_DS41_IMAGE} ARGS=()
while (($#)); do
  [[ $1 != --@(dry-run|offline|long-prompt-shortcut|help)=* ]] || { echo "${1%%=*} takes no value." >&2; exit 1; }
  [[ $1 != --*=* ]] || set -- "${1%%=*}" "${1#*=}" "${@:2}"   # --port=8001 is read like --port 8001
  case $1 in
    --models-dir|--port|--host|--memory|--image) [[ -n ${2:-} && $2 != -* ]] || { echo "$1 needs a value." >&2; exit 1; };;
  esac
  case $1 in
    -h|--help) sed -n '2,9s/^# //p' "$0"; exit 0;;
    --long-prompt-shortcut) SHORT=1; shift;;
    --models-dir) [[ $2 != '~'* ]] || { echo "--models-dir: the shell didn't expand ~ here, write \$HOME instead." >&2; exit 1; }
      MODELS=$(realpath -m "$2"); shift 2;; --port) PORT=$2; shift 2;; --host) HOST=$2; shift 2;;
    --memory) MEM=$2; shift 2;; --image) IMAGE=$2 OWN=--image; shift 2;; --dry-run) DRY=1; shift;;
    *) ARGS+=("$1"); shift;;
  esac
done
if ((SHORT)); then
  [[ -z $OWN ]] || { echo "--long-prompt-shortcut picks its own image: leave out $OWN." >&2; exit 1; }
  IMAGE=$DEFAULT_IMAGE-long-prompt-shortcut
fi

# R9700 = vendor 0x1002, device 0x7551; this release needs two of them
cards=()
for d in /sys/class/drm/renderD*; do
  [[ $(cat "$d/device/vendor" 2>/dev/null) == 0x1002 && $(cat "$d/device/device" 2>/dev/null) == 0x7551 ]] || continue
  cards+=("$(basename "$(readlink -f "$d/device")") /dev/dri/$(basename "$d")")
done
((${#cards[@]} >= 2)) || { echo "Two AMD Radeon AI PRO R9700 (PCI 1002:7551) needed, found ${#cards[@]}." >&2; exit 1; }
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort | head -2)
DEVS=(--device /dev/kfd); GROUPS_=(--group-add "$(stat -c %g /dev/kfd)")
for c in "${cards[@]}"; do DEVS+=(--device "${c#* }"); GROUPS_+=(--group-add "$(stat -c %g "${c#* }")"); done
grep -q avx2 /proc/cpuinfo || { echo 'This release needs a CPU with AVX2.' >&2; exit 1; }
# default container limit (pkg24): the whole expert set + 24 GB engine + headroom, or all RAM. The set is read from the
# downloaded index, as the entrypoint and pkg26 size it; before the first download, the shipped pack's size (179 GB).
# A stopped download leaves files out: then the shipped size counts too.
if [[ -z $MEM ]]; then
  s=179; ix=$MODELS/ds41-1214/DSQ_G1.idx
  if [[ -r $ix ]] && n=$(cd "${ix%/*}" && awk '{print $4}' DSQ_G1.idx | xargs stat -L -c %s 2>/dev/null | awk '{t += $1} END {printf "%d", t / 1e9 + 1}'); then s=$(( n > s ? n : s )); fi
  r=$(awk '/^MemTotal/ {print int($2 / 1048576)}' /proc/meminfo); n=$((s + 24)); m=$(( r < n ? r : n ))
  h=$(( m / 8 > 16 ? m / 8 : 16 )); MEM=$(( r < n + h ? r : n + h ))g
fi

TTY=(); [[ -t 0 ]] && TTY=(-it)
CMD=(docker run --rm "${TTY[@]}" --name paiton-ds41 "${DEVS[@]}" "${GROUPS_[@]}" --ipc host
  --cap-add SYS_NICE --ulimit memlock=-1 --ulimit core=0 --memory "$MEM" --memory-swap "$MEM"
  -e PAITON_HOST_PORT="$PORT" -e DS41_TIER_SCAN -e DS41_TP2_TIMEOUT_S -e HSA_USERPTR_FOR_PAGED_MEM="${HSA_USERPTR_FOR_PAGED_MEM:-0}" -p "$HOST:$PORT:8000" -v "$MODELS:/models" "$IMAGE" "${ARGS[@]}")
printf 'GPU: %s\n' "${cards[@]}"
if ((DRY)); then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$MODELS"
exec "${CMD[@]}"
