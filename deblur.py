#!/usr/bin/env python3
# ------------------------------------------------------------------------------------------------
# Убирание смаза с кадров нейросетью NAFNet перед реконструкцией.
#
# Архитектура сети (NAFBlock, NAFNet, LayerNorm2d) — небольшой фрагмент, перенесённый для
# применения готовой модели, из megvii-research/NAFNet (MIT License, © 2022 megvii-model):
#   basicsr/models/archs/NAFNet_arch.py, basicsr/models/archs/arch_util.py
#   коммит 2b4af71ebe098a92a75910c233a3965a3e93ede4
# Текст лицензии — в THIRD_PARTY_NOTICES.md. Код обучения и local_arch не переносились:
# вместо «локального» режима (TLC) большие кадры обрабатываются кусками с перекрытием.
#
# Веса: NAFNet-GoPro-width64 (обучены на наборе GoPro — смаз от движения камеры), с Google Диска
# авторов (ссылка из docs/GoPro.md репозитория). Скачиваются один раз в NAFNET_WEIGHTS.
#
#   python deblur.py ВХОДНАЯ_ПАПКА ВЫХОДНАЯ_ПАПКА      — все *.jpg, имена сохраняются
# ------------------------------------------------------------------------------------------------
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

WEIGHTS = Path(os.environ.get('NAFNET_WEIGHTS', '/opt/models/NAFNet-GoPro-width64.pth'))
DRIVE_ID = '1S0PVRbyTakYY9a82kujgZLbMihfNBLfC'  # NAFNet-GoPro-width64, docs/GoPro.md
CONFIG = dict(img_channel=3, width=64, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
TILE = 512  # обучали на 256×256 — кусками модель ведёт себя ближе к обучению и влезает в память
OVERLAP = 64


def tiles(size: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Начала кусков по одной оси: шаг tile − overlap, последний кусок прижат к краю."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, tile - overlap))
    starts.append(size - tile)
    return starts


def build_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LayerNorm2d(nn.Module):
        # arch_util.py: нормализация по каналам (здесь — только прямой проход)
        def __init__(self, channels, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.eps = eps

        def forward(self, x):
            mu = x.mean(1, keepdim=True)
            var = (x - mu).pow(2).mean(1, keepdim=True)
            y = (x - mu) / (var + self.eps).sqrt()
            return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)

    class SimpleGate(nn.Module):
        def forward(self, x):
            x1, x2 = x.chunk(2, dim=1)
            return x1 * x2

    class NAFBlock(nn.Module):
        def __init__(self, c, dw_expand=2, ffn_expand=2):
            super().__init__()
            dw = c * dw_expand
            self.conv1 = nn.Conv2d(c, dw, 1)
            self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
            self.conv3 = nn.Conv2d(dw // 2, c, 1)
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
            self.sg = SimpleGate()
            ffn = ffn_expand * c
            self.conv4 = nn.Conv2d(c, ffn, 1)
            self.conv5 = nn.Conv2d(ffn // 2, c, 1)
            self.norm1 = LayerNorm2d(c)
            self.norm2 = LayerNorm2d(c)
            self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
            self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

        def forward(self, inp):
            x = self.conv2(self.conv1(self.norm1(inp)))
            x = self.sg(x)
            x = self.conv3(x * self.sca(x))
            y = inp + x * self.beta
            x = self.conv5(self.sg(self.conv4(self.norm2(y))))
            return y + x * self.gamma

    class NAFNet(nn.Module):
        def __init__(self, img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=(), dec_blk_nums=()):
            super().__init__()
            self.intro = nn.Conv2d(img_channel, width, 3, padding=1)
            self.ending = nn.Conv2d(width, img_channel, 3, padding=1)
            self.encoders, self.decoders, self.ups, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            chan = width
            for num in enc_blk_nums:
                self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
                self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
                chan *= 2
            self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
            for num in dec_blk_nums:
                self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
                chan //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.padder_size = 2 ** len(self.encoders)

        def forward(self, inp):
            _, _, h, w = inp.shape
            ph = (self.padder_size - h % self.padder_size) % self.padder_size
            pw = (self.padder_size - w % self.padder_size) % self.padder_size
            inp = F.pad(inp, (0, pw, 0, ph))
            x = self.intro(inp)
            encs = []
            for encoder, down in zip(self.encoders, self.downs):
                x = encoder(x)
                encs.append(x)
                x = down(x)
            x = self.middle_blks(x)
            for decoder, up, skip in zip(self.decoders, self.ups, encs[::-1]):
                x = decoder(up(x) + skip)
            x = self.ending(x) + inp
            return x[:, :, :h, :w]

    return NAFNet(**CONFIG)


def ensure_weights() -> Path:
    if WEIGHTS.exists():
        return WEIGHTS
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    print(f'Скачиваю веса NAFNet-GoPro-width64 в {WEIGHTS}', flush=True)
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'gdown==5.2.0'], check=True)
    import gdown

    gdown.download(id=DRIVE_ID, output=str(WEIGHTS), quiet=False)
    if not WEIGHTS.exists() or WEIGHTS.stat().st_size < 10_000_000:
        raise SystemExit('Не удалось скачать веса NAFNet (Google Диск ограничивает частые скачивания — попробуйте позже).')
    return WEIGHTS


def deblur_image(model, img, device):
    """img: H×W×3 uint8 (BGR, как читает OpenCV) → то же, без смаза. Кусками с плавным сшиванием."""
    import numpy as np
    import torch

    h, w = img.shape[:2]
    x = torch.from_numpy(img[:, :, ::-1].copy()).to(device).permute(2, 0, 1).float().div(255)[None]
    out = torch.zeros_like(x)
    weight = torch.zeros((1, 1, h, w), device=device)
    # Окно с плавными краями: швы между кусками не видны.
    ramp = torch.ones(TILE, device=device)
    edge = torch.linspace(0.05, 1, OVERLAP, device=device)
    ramp[:OVERLAP], ramp[-OVERLAP:] = edge, edge.flip(0)
    for y0 in tiles(h):
        for x0 in tiles(w):
            th, tw = min(TILE, h), min(TILE, w)
            patch = x[:, :, y0:y0 + th, x0:x0 + tw]
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                res = model(patch).float()
            win = (ramp[:th, None] * ramp[None, :tw])[None, None]
            out[:, :, y0:y0 + th, x0:x0 + tw] += res * win
            weight[:, :, y0:y0 + th, x0:x0 + tw] += win
    out = (out / weight).clamp(0, 1)
    return (out[0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255 + 0.5).astype(np.uint8)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print('Использование: deblur.py ВХОДНАЯ_ПАПКА ВЫХОДНАЯ_ПАПКА', file=sys.stderr)
        return 1
    import cv2
    import torch

    src, dst = Path(argv[0]), Path(argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob('*.jpg'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model()
    state = torch.load(ensure_weights(), map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('params', state), strict=True)
    model.eval().to(device)
    t0 = time.monotonic()
    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        cv2.imwrite(str(dst / f.name), deblur_image(model, img, device), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if i % 25 == 0 or i == len(files):
            print(f'  {i}/{len(files)} кадров, {time.monotonic() - t0:.0f} с', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
