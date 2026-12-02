#!/usr/bin/env bash
# Шаг install.sh (подключается через source; общие функции и переменные — там).

NODE_VERSION=22.23.3
SPLAT_TRANSFORM_VERSION=3.12.0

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
