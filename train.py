#!/usr/bin/env python3
"""
Запуск обучения gsplat (examples/simple_trainer.py) с выбором кадров по именам и подсказкой глубины.

gsplat делит кадры на обучающие и проверочные только по номеру (каждый N-й — проверочный).
Конвейеру нужно больше:
  --val-names ФАЙЛ        проверочные кадры — ровно эти (резкие: на смазанных оценка нечестна);
  --exclude-names ФАЙЛ    эти кадры не идут в обучение (смазанные — портят сцену);
  --mono-depth            плотная глубина по каждому кадру от нейросети MoGe-2 (Microsoft, MIT) вместо
                          одних редких точек COLMAP: стены остаются плоскими там, где мало ракурсов.
                          Нужен и флаг тренера --depth_loss (его потери в пространстве 1/глубина).
Остальные аргументы после «--» передаются simple_trainer.py как есть.

  python train.py --trainer /opt/gsplat/examples/simple_trainer.py [--val-names v.txt] [--exclude-names x.txt] \
                  [--mono-depth] -- default --depth_loss --data_dir …

Глубина MoGe — в метрах, а у сцены свой масштаб: для каждого кадра он подбирается по точкам COLMAP
(медиана отношений), поэтому подсказка не спорит с реконструкцией.
"""
from __future__ import annotations

import argparse
import math
import runpy
import sys
from pathlib import Path

# Веса кладёт в образ install/moge.sh; без них — скачать с Hugging Face.
MOGE_WEIGHTS = '/opt/moge/moge-2-vitl-normal.pt'
MOGE_MODEL = MOGE_WEIGHTS if Path(MOGE_WEIGHTS).exists() else 'Ruicheng/moge-2-vitl-normal'
MONO_MAX_SIDE = 480  # глубина хранится уменьшенной: 300 кадров ≈ 80 МБ
MONO_POINTS = 4096  # точек глубины MoGe на каждый шаг обучения (плюс точки COLMAP)
MIN_SCALE_POINTS = 20  # меньше точек COLMAP в кадре — масштаб ненадёжен, кадр без подсказки MoGe


def read_names(path: str | None) -> set[str]:
    if not path:
        return set()
    return {line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()}


def split_indices(names: list[str], split: str, val: set[str], exclude: set[str]) -> list[int]:
    """Номера кадров для обучения (split='train') или проверки (любое другое значение)."""
    if split == 'train':
        return [i for i, n in enumerate(names) if n not in val and n not in exclude]
    return [i for i, n in enumerate(names) if n in val]


def shrink(depth, max_side: int = MONO_MAX_SIDE):
    """Уменьшить карту глубины шагом по пикселям (без смешивания соседей: на краях предметов не появятся
    глубины «посередине»). Недостоверные пиксели — NaN."""
    import numpy as np

    h, w = depth.shape
    step = max(1, math.ceil(max(h, w) / max_side))
    d = np.asarray(depth[step // 2::step, step // 2::step], dtype=np.float32)
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d.astype(np.float16)


def lookup(depth, points, width: int, height: int):
    """Глубина из уменьшенной карты в точках кадра (пиксели кадра width×height); вне карты — NaN."""
    import numpy as np

    h, w = depth.shape
    x = np.floor((points[:, 0] + 0.5) * w / width).astype(np.int64)
    y = np.floor((points[:, 1] + 0.5) * h / height).astype(np.int64)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.full(len(points), np.nan, dtype=np.float32)
    out[ok] = depth[y[ok], x[ok]]
    return out


def fit_scale(mono, colmap, min_points: int = MIN_SCALE_POINTS) -> float | None:
    """Масштаб «глубина MoGe → глубина сцены» по точкам COLMAP: медиана отношений (устойчива к выбросам)."""
    import numpy as np

    ok = np.isfinite(mono) & (mono > 0) & np.isfinite(colmap) & (colmap > 0)
    if ok.sum() < min_points:
        return None
    return float(np.median(colmap[ok] / mono[ok]))


def sample(depth, n: int, width: int, height: int, rng):
    """n случайных достоверных пикселей карты → (точки в пикселях кадра, глубины)."""
    import numpy as np

    h, w = depth.shape
    ys, xs = np.nonzero(np.isfinite(depth))
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    pick = rng.integers(0, len(xs), size=min(n, len(xs)))
    x, y = xs[pick], ys[pick]
    points = np.stack([(x + 0.5) * width / w - 0.5, (y + 0.5) * height / h - 0.5], axis=1).astype(np.float32)
    return points, depth[y, x].astype(np.float32)


def predict_depths(dataset, model_id: str = MOGE_MODEL) -> list:
    """Глубина MoGe-2 для каждого обучающего кадра (уже исправленного от дисторсии, как его видит тренер)."""
    import torch
    from moge.model.v2 import MoGeModel

    device = torch.device('cuda')
    model = MoGeModel.from_pretrained(model_id).to(device).eval()
    depths = []
    print(f'Глубина MoGe-2 для {len(dataset)} кадров…', flush=True)
    with torch.inference_mode():
        for item in range(len(dataset)):
            image = dataset._load_image(item)
            index = dataset.indices[item]
            fx = float(dataset.parser.Ks_dict[dataset.parser.camera_ids[index]][0, 0])
            fov_x = math.degrees(2 * math.atan(image.shape[1] / (2 * fx)))
            t = torch.tensor(image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)
            out = model.infer(t, fov_x=fov_x)
            depths.append(shrink(out['depth'].float().cpu().numpy()))
    del model
    torch.cuda.empty_cache()
    return depths


def main() -> None:
    argv = sys.argv[1:]
    if '--' not in argv:
        sys.exit('Ожидается «--» перед аргументами simple_trainer.py')
    cut = argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainer', required=True)
    ap.add_argument('--val-names')
    ap.add_argument('--exclude-names')
    ap.add_argument('--mono-depth', action='store_true')
    args = ap.parse_args(argv[:cut])
    val, exclude = read_names(args.val_names), read_names(args.exclude_names)
    if args.mono_depth and '--depth_loss' not in argv[cut + 1:]:
        sys.exit('--mono-depth работает только вместе с --depth_loss тренера')

    trainer = Path(args.trainer).resolve()
    sys.path.insert(0, str(trainer.parent))
    import numpy as np
    import torch
    from datasets import colmap  # модуль примеров gsplat; simple_trainer возьмёт этот же объект

    original_init = colmap.Dataset.__init__
    original_getitem = colmap.Dataset.__getitem__

    def init(self, parser, split='train', *a, **kw):
        original_init(self, parser, split, *a, **kw)
        if val or exclude:
            self.indices = np.array(split_indices(list(parser.image_names), split, val, exclude), dtype=np.int64)
        self.mono = None
        if args.mono_depth and split == 'train' and self.load_depths and self.patch_size is None:
            self.mono = predict_depths(self)

    def getitem(self, item):
        data = original_getitem(self, item)
        if getattr(self, 'mono', None) is None:
            return data
        height, width = data['image'].shape[:2]
        depth = self.mono[item].astype(np.float32)
        points, depths = data['points'].numpy(), data['depths'].numpy()
        scale = fit_scale(lookup(depth, points, width, height), depths)
        if scale is None:
            return data
        # свой генератор на каждый вызов: процессы загрузки данных — копии одного, общий давал бы те же точки
        p, d = sample(depth, MONO_POINTS, width, height, np.random.default_rng())
        data['points'] = torch.from_numpy(np.concatenate([points, p]).astype(np.float32))
        data['depths'] = torch.from_numpy(np.concatenate([depths, d * scale]).astype(np.float32))
        return data

    colmap.Dataset.__init__ = init
    colmap.Dataset.__getitem__ = getitem
    sys.argv = [str(trainer)] + argv[cut + 1:]
    runpy.run_path(str(trainer), run_name='__main__')


if __name__ == '__main__':
    main()
