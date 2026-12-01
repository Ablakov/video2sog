#!/usr/bin/env bash
# Установка всего, что нужно video2sog.py, на Ubuntu 24.04 с CUDA 12.8 (образ nvidia/cuda:12.8.1-devel-ubuntu24.04
# или машина с такими же драйверами). Один рецепт для трёх случаев:
#   - Dockerfile вызывает его при сборке образа (видеокарты при сборке нет — собираем под список архитектур);
#   - на Vast.ai, где Docker внутри машины запрещён, он ставит всё прямо в контейнер (собираем под имеющуюся видеокарту);
#   - на любом сервере Ubuntu 24.04 с драйвером NVIDIA.
# Повторный запуск пропускает готовые шаги (метки в /opt/.video2sog-*).
# Можно выполнить только часть шагов: install.sh apt colmap node gsplat script check (Dockerfile так кеширует слои).
# BUILD_JOBS — сколько файлов компилировать параллельно (на слабой машине — меньше, чтобы хватило памяти).
#
# Версии зафиксированы: COLMAP 4.2.1 (+ ONNX Runtime 1.26.0), gsplat (коммит ниже), torch 2.9.1 + CUDA 12.8, splat-transform 3.12.0, Node 22.
set -euo pipefail

COLMAP_VERSION=4.2.1
GSPLAT_COMMIT=512d366b67073d77ca099ede742683c165dfc23b
TORCH_VERSION=2.9.1
TORCHVISION_VERSION=0.24.1
NODE_VERSION=22.23.3
SPLAT_TRANSFORM_VERSION=3.12.0
VOCAB_SHA256=96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc
# ONNX Runtime (MIT) для нейросетевого сопоставления кадров LightGlue в COLMAP. Из пакета NuGet: ссылка COLMAP
# на GitHub-релиз ONNX Runtime отвечает 404. Версия 1.26.0 — последняя сборка под CUDA 12
# (с 1.27 пакеты собраны под CUDA 13, а драйверы машин Vast.ai её часто не поддерживают).
ORT_VERSION=1.26.0
ORT_SHA256=cf7943f58b9360fe1448c4baf40ac12ce4175978ecd3fe6f21a4c00976f63a59
# Веса SIFT-LightGlue (Apache-2.0, cvg/LightGlue) в формате ONNX — файл и хеш из исходников COLMAP.
LIGHTGLUE_SHA256=e0500228472b43f92b3d36881a09b3310d3b058b56187b246cc7b9ab6429096e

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
STEPS=" ${*:-apt colmap node gsplat script check} "
want() { [[ "$STEPS" == *" $1 "* ]]; }
JOBS="${BUILD_JOBS:-$(nproc)}"

if want apt && ! done_mark apt-openblas; then
  step 'Системные пакеты'
  # Сборка COLMAP — по официальному docker/Dockerfile COLMAP (без интерфейса), но с OpenBLAS вместо Intel MKL:
  # MKL при неинтерактивной установке не становится системной BLAS, и Ceres её не находит;
  # Vulkan (vulkan-tools … libxext6) — для splat-transform: сжатие SOG на видеокарте (инструкция PlayCanvas).
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends \
    git ca-certificates curl xz-utils rsync tmux ffmpeg python3 python3-venv python3-dev \
    cmake ninja-build build-essential \
    libboost-program-options-dev libboost-graph-dev libboost-system-dev \
    libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
    libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev libglew-dev \
    libcgal-dev libceres-dev libcurl4-openssl-dev libssl-dev libopenblas-dev liblapack-dev \
    vulkan-tools libglvnd0 libglx0 libegl1 libxext6
  mark apt-openblas
fi

if want colmap && ! done_mark colmap; then
  step "COLMAP $COLMAP_VERSION (сборка 20–60 мин)"
  # Как в официальном рецепте: CMake-конфигу OpenImageIO нужен этот каталог.
  $SUDO mkdir -p /usr/include/opencv4
  # ONNX Runtime с CUDA: заголовки и библиотеки из пакета NuGet в /opt/onnxruntime; ему нужен cuDNN 9
  # (из репозитория NVIDIA, он подключён в образе nvidia/cuda).
  $SUDO apt-get update -q
  $SUDO apt-get install -y -q --no-install-recommends libcudnn9-cuda-12 unzip
  $SUDO rm -rf /var/lib/apt/lists/*
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/ort.nupkg" \
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/$ORT_VERSION/microsoft.ml.onnxruntime.gpu.linux.$ORT_VERSION.nupkg"
  echo "$ORT_SHA256  $tmp/ort.nupkg" | sha256sum -c -
  unzip -q "$tmp/ort.nupkg" 'buildTransitive/native/include/*' 'runtimes/linux-x64/native/*' LICENSE -d "$tmp/ort"
  $SUDO rm -rf /opt/onnxruntime && $SUDO mkdir -p /opt/onnxruntime/include/onnxruntime /opt/onnxruntime/lib
  $SUDO cp "$tmp"/ort/buildTransitive/native/include/*.h /opt/onnxruntime/include/onnxruntime/
  $SUDO cp "$tmp"/ort/runtimes/linux-x64/native/libonnxruntime*.so "$tmp/ort/LICENSE" /opt/onnxruntime/lib/
  $SUDO rm -f /opt/onnxruntime/lib/libonnxruntime_providers_tensorrt.so
  rm -rf "$tmp"
  echo /opt/onnxruntime/lib | $SUDO tee /etc/ld.so.conf.d/onnxruntime.conf >/dev/null
  $SUDO ldconfig
  src=/opt/src/colmap
  $SUDO rm -rf "$src" && $SUDO mkdir -p /opt/src
  $SUDO git clone --depth 1 --branch "$COLMAP_VERSION" https://github.com/colmap/colmap.git "$src"
  $SUDO cmake -S "$src" -B "$src/build" -GNinja \
    -DGUI_ENABLED=OFF \
    -DONNX_ENABLED=ON -DFETCH_ONNX=OFF \
    -Donnxruntime_INCLUDE_DIR_HINTS=/opt/onnxruntime/include -Donnxruntime_LIBRARY_DIR_HINTS=/opt/onnxruntime/lib \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS//./}" \
    -DCMAKE_INSTALL_PREFIX=/usr/local
  $SUDO ninja -C "$src/build" -j "$JOBS" install
  $SUDO rm -rf "$src"
  # Словарь для поиска петель (возврат в уже снятую комнату) — тот же файл и хеш, что в исходниках COLMAP.
  $SUDO mkdir -p /opt/colmap
  $SUDO curl -fsSL -o /opt/colmap/vocab_tree.bin \
    https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin
  echo "$VOCAB_SHA256  /opt/colmap/vocab_tree.bin" | sha256sum -c -
  $SUDO curl -fsSL -o /opt/colmap/sift-lightglue.onnx \
    https://github.com/colmap/colmap/releases/download/3.13.0/sift-lightglue.onnx
  echo "$LIGHTGLUE_SHA256  /opt/colmap/sift-lightglue.onnx" | sha256sum -c -
  mark colmap
fi

if want node && ! done_mark node; then
  step "Node $NODE_VERSION и splat-transform $SPLAT_TRANSFORM_VERSION"
  tmp="$(mktemp -d)"
  base="https://nodejs.org/dist/v$NODE_VERSION"
  file="node-v$NODE_VERSION-linux-x64.tar.xz"
  curl -fsSL -o "$tmp/$file" "$base/$file"
  curl -fsSL -o "$tmp/SHASUMS256.txt" "$base/SHASUMS256.txt"
  (cd "$tmp" && grep " $file\$" SHASUMS256.txt | sha256sum -c -)
  $SUDO tar -xJf "$tmp/$file" -C /usr/local --strip-components=1
  rm -rf "$tmp"
  $SUDO npm install -g "@playcanvas/splat-transform@$SPLAT_TRANSFORM_VERSION"
  mark node
fi

if want gsplat && ! done_mark gsplat; then
  step "PyTorch $TORCH_VERSION и gsplat (сборка CUDA-кода 10–40 мин)"
  $SUDO python3 -m venv /opt/venv
  $SUDO chown -R "$(id -u):$(id -g)" /opt/venv
  pip=/opt/venv/bin/pip
  $pip install --no-cache-dir setuptools wheel ninja
  $pip install --no-cache-dir "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url https://download.pytorch.org/whl/cu128
  $SUDO rm -rf /opt/gsplat
  $SUDO git clone https://github.com/nerfstudio-project/gsplat.git /opt/gsplat
  $SUDO git -C /opt/gsplat checkout "$GSPLAT_COMMIT"
  # GLM и другие сторонние библиотеки CUDA-кода подключены подмодулями.
  $SUDO git -C /opt/gsplat submodule update --init --recursive
  $SUDO chown -R "$(id -u):$(id -g)" /opt/gsplat
  export TORCH_CUDA_ARCH_LIST="${CUDA_ARCHS//,/;}" MAX_JOBS="$JOBS"
  $pip install --no-cache-dir --no-build-isolation /opt/gsplat
  $pip install --no-cache-dir --no-build-isolation -r /opt/gsplat/examples/requirements.txt
  # Веса сети для метрики LPIPS: тренер создаёт её при запуске — скачиваем заранее.
  /opt/venv/bin/python -c "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(net_type='alex', normalize=True)"
  mark gsplat
fi

if want script; then
  step 'Скрипт обработки'
  $SUDO mkdir -p /opt/video2sog
  $SUDO cp "$HERE/video2sog.py" "$HERE/deblur.py" "$HERE/train.py" /opt/video2sog/
fi

want check || exit 0

step 'Проверка'
colmap help 2>&1 | sed -n 1p
/opt/venv/bin/python -c "import torch, gsplat; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| gsplat', gsplat.__version__)" \
  || echo '⚠ gsplat не импортировался (без видеокарты, при сборке образа, это бывает — проверится при запуске)'
splat-transform --version
ffmpeg -version 2>&1 | sed -n 1p
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo 'Видеокарты для splat-transform (Vulkan):'
  splat-transform --list-gpus || true
fi
echo
echo '✓ Готово. Запуск: /opt/venv/bin/python /opt/video2sog/video2sog.py ВИДЕО --out ПАПКА'
