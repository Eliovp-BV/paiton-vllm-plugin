# Troubleshooting

Problems users have reported, with the cause and the fix where we know them. Each entry links its issue thread, which
has the full logs and discussion. If your problem is not here, [open an issue](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/new/choose).

Before anything else, run the launcher with `--dry-run` if it has one (Qwen3.8 27B, Flash Next and Inkling 2 Mini). On
Flash Next it checks RAM, the GTT limit, the GPU links and the disk, and prints what your host is missing.

## Two cards do not start together (Flash Next)

Symptom: Flash Next loads on each card but dies at start-up, before any request. The native worker stops with
`FnExecError: fnexec_init: E_PEER (-9): tp-collective rank_export rc 1`. The torch worker stops inside RCCL with
`NCCL error: unhandled cuda error` and `HIP failure: 'invalid argument'` on both ranks. The launcher's own checks pass.

Cause, as far as we know: `rc 1` is `hipErrorInvalidValue` from `hipIpcGetMemHandle`. Each rank fails while it exports a
handle to its own VRAM, before any data goes to the other card. RCCL calls the same function, which is most likely why
the torch worker fails too. The one report so far is an AM4 board (X570) with both cards at x8/x8, kernel 7.0 and ROCm
7.2.4 on the host (their amdgpu driver version is not in the thread yet). Our two-card machine runs kernel 6.17.0 with
amdgpu-dkms 7.1.3 and starts with the same image, so the host kernel driver is the main difference we see. Slot width
itself should not matter: the collective needs peer access over PCIe, not a given link width or a shared root complex.

Fix: none yet. `NCCL_P2P_DISABLE=1` lets RCCL start, but the model needs the native all-reduce, which has no such
switch. If you see this, run the check script from the issue in the same image and post its output with `uname -r`,
`modinfo -F version amdgpu`, `grep . /sys/class/drm/card*/device/fw_version/mes_fw_version` and, right after a failed
start, `sudo dmesg | grep -i -E 'amdgpu|kfd' | tail -n 60`.
[Issue 33](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/33) (open).

## The 4-bit native worker fails to load after raising the GTT limit (Flash Next)

Symptom: on a host with less than 196 GB of RAM and a raised GTT limit, `--mode 4bit --fn-worker native` stops on
rank 1 in `load_model` with `fnexec_load: E_HIP (-3): hipHostMalloc tier.host_experts ...: out of memory`, or with a
segfault in `fnexec_load`. `dmesg` shows `GTT size has been set as ... but TTM size has been set as ...`. With the
default GTT limit the launcher refuses the mode instead.

Cause: the native worker pins about 92 GiB of host memory (the per-layer embedding tables and the expert host tier).
The kernel's TTM limit is half of RAM by default. `amdgpu.gttsize` raises the GTT size but not the TTM limit. With the
ROCm (DKMS) driver, amdgpu uses the `amdttm` module, so `ttm.pages_limit` alone has no effect there.

Workaround: on a host with enough RAM (the report had 184 GiB), add
`amdttm.pages_limit=31457280 ttm.pages_limit=31457280 amdgpu.gttsize=122880` (120 GiB each) to the kernel command line,
update the initramfs and reboot. The kernel uses `amdttm.pages_limit` with the DKMS driver and `ttm.pages_limit` with
the in-tree driver; the launcher's memory check reads `ttm.pages_limit`, so set both. This line follows from the thread
and the launcher code; it is untested on hosts under 196 GB. Without kernel changes, the torch worker runs on such a
host: the reporter ran `--mode 4bit-cache` there.
[Issue 26](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/26).

## Long agent sessions slow down (Flash Next, two cards)

Symptom: a long coding-agent session gets slower and slower, down to 0.1 to 3 tok/s, while a fresh conversation is fast
again. vLLM logs show low generation throughput while prompt throughput is high. The kernel log may show
`amdgpu_amdkfd_restore_userptr_worker hogged CPU`, `Not enough memory for command submission!` or a MES TLB
invalidation timeout.

Causes found in the thread:

- The KV cache was set smaller than the mode's value. When a second request arrives, the first conversation's cached
  prefix is evicted and the next turn reads the whole conversation again. That looks like slow decoding but is prefill.
- Both cards ran out of VRAM. The driver then moves memory to system RAM, and every token reads it over PCIe. With
  tensor parallel 2 a stall on one card stalls the other.
- A desktop or other programs on the same cards take the last few hundred MB.

Fix: use the r2 images or newer (`git pull`; the launcher pins the image) with a stock mode, for example
`bash models/Qwen3.8-Flash-Next/run-flashnext.sh --prefix-caching`, without lowering `--kv-cache-memory-bytes`. Since r2
the launcher caps 3-bit decode memory at 94 % with `--prefix-caching`. Keep the display on another GPU if you can, aim
for at least 1.5 GiB free per card at peak, and watch `rocm-smi --showmeminfo vram gtt` during a session: GTT should
stay near zero. On the torch worker, structured-output requests can stop the server; see the A5 sampler entry below.
[Issue 22](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/22) (open).

## "A5 sampler: 4 logits rows for 1 requests" (Flash Next, torch worker)

Symptom: in an MTP mode on the torch worker (`--mode decode`, `4bit`, `4bit-cache` and the other MTP modes without
`--fn-worker native`), the engine dies with `RuntimeError: A5 sampler: 4 logits rows for 1 requests (max 32)`. After
that `/health` returns 503 and every completion returns 500.

Cause: a speculative verify step in which every request drafted greedily because of structured output
(`response_format` JSON, or `tool_choice` required or named) reaches the one-row sampler. With `--reasoning-parser qwen3`
the grammar is not applied during the thinking phase, so such a request on its own hits this path.

Fix: not in an image yet. We confirmed the cause and the reporter's one-line patch on 18 October and added it to the
plugin source, but the launcher still pins the torch-worker images named in the thread (3-bit
`qwen38-flashnext-rocm10-vllm029-20261010-r2`, 4-bit `qwen38-flashnext-rocm10-vllm029-20261017-r1`). Until an image
carries it, avoid structured output (`response_format` JSON, `tool_choice` required or named) on the torch worker, or
keep the patch from the thread in a local image as the reporter did.
[Issue 25](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/25) (open).

## The GPU resets during the first start (gfx1201)

Symptom: on a cold first start (empty compile cache) the whole GPU hangs and resets before the API is ready. The kernel
log shows `MES(0) failed to respond to msg=REMOVE_QUEUE`, `failed to suspend gangs from MES`, `GPU reset begin!` and
`VRAM is lost due to GPU reset!`.

Cause: not found. We ran the same image, configuration and empty cache three times without a reset on kernel 6.17.0
with amdgpu-dkms 7.1.3 (MES firmware 0x91). The report came from kernel 7.2.7 (CachyOS) with the in-tree driver and MES
firmware 0x93. The signature is a driver or firmware failure and matches the one in ROCm/ROCm issue 6630, which the
reporter linked (a different workload).

What to do: record the kernel, driver and MES firmware versions (`uname -r`, `modinfo -F version amdgpu`,
`grep . /sys/class/drm/card*/device/fw_version/mes_fw_version`) and post them on the issue. There is no switch to skip
the warm-up. [Issue 17](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/17) (open).

## The server cannot be reached from another machine

Symptom: the server listens on `127.0.0.1` only.

Cause and fix: early launchers bound to `127.0.0.1`. Since 12 October most launchers bind to `0.0.0.0` (all
interfaces) by default. On the Qwen3.8 27B and Flash Next launchers `--host ADDRESS` picks the address; on the
`serve-docker.sh` launchers (Inkling 2 Mini, MiniCPM5-2B and others) set `PAITON_BIND=ADDRESS`. Each guide says which
default it uses. On a network you do not trust, set an API key (`--api-key` or `PAITON_API_KEY`, see the guide) or a
firewall, or bind to `127.0.0.1`. [Issue 21](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/21).

## The context is too short

Symptom: an old Qwen3.8 27B image limited requests to 8,192 tokens.

Fix: current images take much more; the Qwen3.8 27B 3-bit `--mode long-kv4` holds 262,144 tokens per request. Each
guide lists the context of every mode. [Issue 15](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/15).

## Two cards on PCIe 3.0

Question: does Flash Next reach its published speed with two cards on PCIe 3.0 x16?

Answer: we have not measured it. All Flash Next numbers come from PCIe 4.0 x16. Restores from the RAM and disk cache
tiers depend on the PCIe generation, so a PCIe 3.0 host will give other numbers there. For Inkling 2 Mini on a 16 GB
card the guide estimates the effect of a slower link
([PCIe link](../models/Inkling-2-Mini/README.md#pcie-link)). [Issue 30](https://github.com/Eliovp-BV/paiton-vllm-plugin/issues/30).
