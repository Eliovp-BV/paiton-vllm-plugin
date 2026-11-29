---
name: Bug report
about: A model fails to start, crashes, gives wrong output or runs slower than documented
title: "[model] short description"
labels: bug
---

<!-- Check docs/TROUBLESHOOTING.md first. Remove API keys, tokens and private paths from what you paste. -->

## What happened

What you ran, what you expected and what you got. Paste the first error line exactly.

## Model and command

- Model and guide:
- Launch command, exactly as typed:
- Repository commit (`git rev-parse --short HEAD`):

## Launcher dry run

The output of the same command with `--dry-run` added (Qwen3.8 27B, Flash Next and Inkling 2 Mini launchers):

```text

```

## Image

The image tag and digest you ran:

```bash
docker image ls --digests ghcr.io/eliovp/paiton-vllm-plugin
```

```text

```

## Host

- GPUs (model and count), and which one drives the display:
- CPU, mainboard and system RAM:
- Distro (`grep PRETTY /etc/os-release`):
- Kernel (`uname -r`):
- amdgpu driver (`modinfo -F version amdgpu`; empty means the in-tree driver):
- ROCm on the host, if installed (`rocm-smi --showdriverversion`):
- MES firmware (`grep . /sys/class/drm/card*/device/fw_version/mes_fw_version`):
- PCIe link of each GPU (`sudo lspci -vv -d 1002: | grep -E '^[0-9a-f]|LnkSta:'`). On an R9700 the slot link is the
  `LnkSta` under the `Upstream Port of PCI Express Switch` line; the line under the GPU itself shows the link inside the
  card:

```text

```

## Logs

The server log around the error, and for crashes, hangs or GPU resets the kernel log
(`sudo dmesg | grep -i -E 'amdgpu|kfd' | tail -n 60`). Attach long logs as files.

```text

```
