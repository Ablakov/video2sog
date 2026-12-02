#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

GSPLAT_COMMIT=512d366b67073d77ca099ede742683c165dfc23b
TORCH_VERSION=2.9.1
TORCHVISION_VERSION=0.24.1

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
