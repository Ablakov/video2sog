#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).
#
# MoGe-2 (Microsoft, код и веса — MIT): глубина по одному кадру для подсказки формы при обучении (--mono-depth).
# Версия MoGe-2 — последний коммит до MoGe-3 (у MoGe-3 тяжёлые зависимости: FlexGEMM, Gradio).
# Ставим без зависимостей: модели нужны только torch, numpy, scipy, OpenCV и huggingface_hub
# (первые четыре уже стоят вместе с gsplat), а utils3d (MIT) подгружает свои части лениво.

MOGE_COMMIT=925b8ed835a7a9cdb7578ba15c658a0afc969030
UTILS3D_COMMIT=3fab839f0be9931dac7c8488eb0e1600c236e183
MOGE_WEIGHTS_REVISION=cb0e8bbd6b1e243589717c78e750b1ba4c093acf
MOGE_WEIGHTS_SHA256=280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01

if want moge && ! done_mark moge; then
  step 'MoGe-2: глубина по кадру (веса 1,3 ГБ)'
  pip=/opt/venv/bin/pip
  $pip install --no-cache-dir huggingface_hub
  $pip install --no-cache-dir --no-deps \
    "moge @ git+https://github.com/microsoft/MoGe.git@$MOGE_COMMIT" \
    "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@$UTILS3D_COMMIT"
  # Веса — в образ, чтобы обучение не зависело от доступа к Hugging Face.
  $SUDO mkdir -p /opt/moge
  $SUDO curl -fsSL -o /opt/moge/moge-2-vitl-normal.pt \
    "https://huggingface.co/Ruicheng/moge-2-vitl-normal/resolve/$MOGE_WEIGHTS_REVISION/model.pt"
  echo "$MOGE_WEIGHTS_SHA256  /opt/moge/moge-2-vitl-normal.pt" | sha256sum -c -
  /opt/venv/bin/python -c "from moge.model.v2 import MoGeModel; print('MoGe-2 импортируется')"
  mark moge
fi
