#!/usr/bin/env python3
"""
Запуск обучения gsplat (examples/simple_trainer.py) с выбором кадров по именам.

gsplat делит кадры на обучающие и проверочные только по номеру (каждый N-й — проверочный).
Конвейеру нужно больше:
  --val-names ФАЙЛ        проверочные кадры — ровно эти (резкие: на смазанных оценка нечестна);
  --exclude-names ФАЙЛ    эти кадры не идут в обучение (смазанные — портят сцену).
Остальные аргументы после «--» передаются simple_trainer.py как есть.

  python train.py --trainer /opt/gsplat/examples/simple_trainer.py [--val-names v.txt] [--exclude-names x.txt] -- default --data_dir …
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def read_names(path: str | None) -> set[str]:
    if not path:
        return set()
    return {line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()}


def split_indices(names: list[str], split: str, val: set[str], exclude: set[str]) -> list[int]:
    """Номера кадров для обучения (split='train') или проверки (любое другое значение)."""
    if split == 'train':
        return [i for i, n in enumerate(names) if n not in val and n not in exclude]
    return [i for i, n in enumerate(names) if n in val]


def main() -> None:
    argv = sys.argv[1:]
    if '--' not in argv:
        sys.exit('Ожидается «--» перед аргументами simple_trainer.py')
    cut = argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainer', required=True)
    ap.add_argument('--val-names')
    ap.add_argument('--exclude-names')
    args = ap.parse_args(argv[:cut])
    val, exclude = read_names(args.val_names), read_names(args.exclude_names)

    trainer = Path(args.trainer).resolve()
    sys.path.insert(0, str(trainer.parent))
    import numpy as np
    from datasets import colmap  # модуль примеров gsplat; simple_trainer возьмёт этот же объект

    original_init = colmap.Dataset.__init__

    def init(self, parser, split='train', *a, **kw):
        original_init(self, parser, split, *a, **kw)
        if val or exclude:
            self.indices = np.array(split_indices(list(parser.image_names), split, val, exclude), dtype=np.int64)

    colmap.Dataset.__init__ = init
    sys.argv = [str(trainer)] + argv[cut + 1:]
    runpy.run_path(str(trainer), run_name='__main__')


if __name__ == '__main__':
    main()
