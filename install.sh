#!/usr/bin/env bash
# Установка всего, что нужно video2sog.py, на Ubuntu 24.04 с CUDA 12.8 (образ nvidia/cuda:12.8.1-devel-ubuntu24.04
# или машина с такими же драйверами). Один рецепт для трёх случаев:
#   - Dockerfile вызывает его при сборке образа (видеокарты при сборке нет — собираем под список архитектур);
#   - на Vast.ai, где Docker внутри машины запрещён, он ставит всё прямо в контейнер (собираем под имеющуюся видеокарту);
#   - на любом сервере Ubuntu 24.04 с драйвером NVIDIA.
# Повторный запуск пропускает готовые шаги (метки в /opt/.video2sog-*).
# Можно выполнить только часть шагов: install.sh apt colmap node gsplat moge script check (Dockerfile так кеширует слои).
# BUILD_JOBS — сколько файлов компилировать параллельно (на слабой машине — меньше, чтобы хватило памяти).
#
# Каждый шаг — отдельный файл install/ШАГ.sh со своими версиями программ: Dockerfile копирует их по одному,
# поэтому правка лёгкого шага (например, script) не пересобирает тяжёлые (COLMAP, gsplat) — они берутся из кеша.
# Версии: COLMAP 4.2.1 + ONNX Runtime 1.26.0 (install/colmap.sh), torch 2.9.1 + CUDA 12.8 и gsplat (install/gsplat.sh),
# Node 22 и splat-transform 3.12.0 (install/node.sh), MoGe-2 (install/moge.sh).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SUDO=''
[[ $(id -u) -eq 0 ]] || SUDO=sudo
export DEBIAN_FRONTEND=noninteractive

step() { printf '\n\033[1m▸ %s\033[0m\n' "$*"; }
done_mark() { [[ -f "/opt/.video2sog-$1" ]]; }
mark() { $SUDO touch "/opt/.video2sog-$1"; }

# Архитектуры видеокарт: если видеокарта есть — только её (сборка в разы быстрее), иначе список
# 7.5 — T4, 8.0 — A100, 8.6 — A10/RTX 30xx, 8.9 — L4/RTX 40xx, 9.0 — H100.
if [[ -z "${CUDA_ARCHS:-}" ]] && command -v nvidia-smi >/dev/null && cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)" && [[ -n "$cap" ]]; then
  CUDA_ARCHS="$cap"
fi
CUDA_ARCHS="${CUDA_ARCHS:-7.5;8.0;8.6;8.9;9.0}"
echo "Архитектуры CUDA: $CUDA_ARCHS"

$SUDO mkdir -p /opt
STEPS=" ${*:-apt colmap node gsplat moge script check} "
want() { [[ "$STEPS" == *" $1 "* ]]; }
JOBS="${BUILD_JOBS:-$(nproc)}"

for s in apt colmap node gsplat moge script check; do
  if want "$s"; then
    # shellcheck source=/dev/null
    source "$HERE/install/$s.sh"
  fi
done
