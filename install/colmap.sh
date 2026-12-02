#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

COLMAP_VERSION=4.2.1
VOCAB_SHA256=96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc
# ONNX Runtime (MIT) для нейросетевого сопоставления кадров LightGlue в COLMAP. Из пакета NuGet: ссылка COLMAP
# на GitHub-релиз ONNX Runtime отвечает 404. Версия 1.26.0 — последняя сборка под CUDA 12
# (с 1.27 пакеты собраны под CUDA 13, а драйверы машин Vast.ai её часто не поддерживают).
ORT_VERSION=1.26.0
ORT_SHA256=cf7943f58b9360fe1448c4baf40ac12ce4175978ecd3fe6f21a4c00976f63a59
# Веса SIFT-LightGlue (Apache-2.0, cvg/LightGlue) в формате ONNX — файл и хеш из исходников COLMAP.
LIGHTGLUE_SHA256=e0500228472b43f92b3d36881a09b3310d3b058b56187b246cc7b9ab6429096e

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
