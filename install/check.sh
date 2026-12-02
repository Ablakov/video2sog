#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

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
