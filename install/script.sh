#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

if want script; then
  step 'Скрипт обработки'
  $SUDO mkdir -p /opt/video2sog
  $SUDO cp "$HERE/video2sog.py" "$HERE/deblur.py" "$HERE/train.py" /opt/video2sog/
fi
