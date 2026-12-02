#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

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
