#!/usr/bin/env python3
"""
Видео квартиры → фотореалистичная сцена SOG для вкладки «Фотореалистичный тур».

Цепочка (все инструменты открытые, лицензии допускают коммерческое использование):
  1. ffprobe/ffmpeg — проверка видео и кадры-кандидаты;
  2. OpenCV — из кандидатов берём самые резкие, равномерно по времени;
  3. COLMAP 4 (BSD) — признаки, сопоставление соседних кадров, глобальная реконструкция (GLOMAP);
  4. проверка качества: сколько кадров удалось привязать — если мало, понятная причина и советы;
  5. gsplat (Apache 2.0), examples/simple_trainer.py — обучение сцены → PLY;
  6. splat-transform (MIT) — поворот под просмотрщик, чистка, сжатие в SOG.

Результат: <out>/scene.sog и <out>/report.json (статус, предупреждения, время этапов).
Коды выхода: 0 — готово (возможно, с предупреждениями); 2 — видео не подходит
(в отчёте причина и советы); 1 — сбой инструмента (подробности в <work>/logs).

Модуль без сторонних зависимостей: OpenCV импортируется только на шаге отбора кадров,
поэтому логику можно проверять тестами на любом компьютере (python3 -m unittest).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- настройки


@dataclass(frozen=True)
class Preset:
    frames: int  # сколько кадров отдаём в реконструкцию
    long_side: int  # длинная сторона кадра, px
    steps: int  # шагов обучения
    cap: int  # предел числа гауссиан (стратегия MCMC)


PRESETS = {
    # Проверка цепочки и черновой результат: ~10–15 мин на RTX 4090 / A10.
    'fast': Preset(frames=200, long_side=1280, steps=7_000, cap=500_000),
    # Качество для показа: ~40–60 мин.
    'standard': Preset(frames=300, long_side=1600, steps=30_000, cap=1_500_000),
}

# Число кадров пресета — на столько секунд видео; длиннее — пропорционально больше, но не больше чем втрое.
FRAMES_BASE_SECONDS = 30
FRAMES_MAX_FACTOR = 3

# Чистка «облаков» (splat-transform --filter-floaters, только на видеокарте): удаляются гауссианы, не
# дающие вклада ни в один плотный воксель. Масштаб сцены после COLMAP произвольный, поэтому размер
# вокселя — доля размера сцены: 1/100 соответствует 5 см для комнаты в 5 м (значение по умолчанию утилиты).
FLOATER_VOXELS = 100
FLOATER_OPACITY = 0.1
FLOATER_MIN_CONTRIBUTION = 0.004

TOOLS = {
    'ffmpeg': os.environ.get('FFMPEG', 'ffmpeg'),
    'ffprobe': os.environ.get('FFPROBE', 'ffprobe'),
    'colmap': os.environ.get('COLMAP', 'colmap'),
    'trainer': os.environ.get('GSPLAT_TRAINER', '/opt/gsplat/examples/simple_trainer.py'),
    'splat_transform': os.environ.get('SPLAT_TRANSFORM', 'splat-transform'),
    'deblur': os.environ.get('DEBLUR', str(Path(__file__).with_name('deblur.py'))),
    'train': os.environ.get('TRAIN_WRAPPER', str(Path(__file__).with_name('train.py'))),
    'vocab_tree': os.environ.get('COLMAP_VOCAB_TREE', '/opt/colmap/vocab_tree.bin'),
    'lightglue': os.environ.get('COLMAP_LIGHTGLUE', '/opt/colmap/sift-lightglue.onnx'),
}

MIN_DURATION_S = 20
LONG_DURATION_S = 15 * 60
# Доля привязанных кадров: ниже FAIL — результат будет непригоден, ниже WARN — с дырами.
REGISTERED_FAIL = 0.4
REGISTERED_WARN = 0.7
MIN_POINTS = 2_000
# Дисперсия лапласиана (кадр 640 px по длинной стороне) ниже этого — кадр смазан.
BLUR_THRESHOLD = 40.0
BLURRY_WARN_SHARE = 0.25

TIPS = [
    'Снимайте медленно и плавно, без резких поворотов; при хорошем ровном свете.',
    'Каждую комнату обойдите по периметру, камера смотрит внутрь комнаты; второй проход — из центра комнаты к стенам.',
    'Снимайте на двух высотах: на уровне груди и выше головы с наклоном вниз.',
    'Переходы между комнатами снимайте не останавливая запись — так комнаты свяжутся в одну сцену.',
    'Избегайте кадров, где в объективе только белая стена, зеркало или окно.',
    'Если в телефоне можно, выключите стабилизацию видео и HDR.',
]


class BadVideo(Exception):
    """Видео не подходит — сообщение для человека, по-русски."""


class ToolError(Exception):
    """Сбой внешней программы."""


# ---------------------------------------------------------------- чистые функции (покрыты тестами)


@dataclass
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int
    hdr: bool


def parse_probe(data: dict) -> VideoInfo:
    """Ответ ffprobe (JSON) → параметры видео. Поворот телефона учитывает ffmpeg при извлечении."""
    streams = [s for s in data.get('streams', []) if s.get('codec_type', 'video') == 'video']
    if not streams:
        raise BadVideo('В файле нет видеодорожки.')
    s = streams[0]
    num, _, den = str(s.get('avg_frame_rate') or s.get('r_frame_rate') or '0/1').partition('/')
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    duration = float(data.get('format', {}).get('duration') or s.get('duration') or 0)
    transfer = str(s.get('color_transfer', ''))
    return VideoInfo(
        duration=duration,
        fps=fps,
        width=int(s.get('width', 0)),
        height=int(s.get('height', 0)),
        hdr=transfer in ('smpte2084', 'arib-std-b67'),
    )


def check_video(v: VideoInfo, min_duration: float = MIN_DURATION_S) -> list[str]:
    """Проверка до обработки. Непригодное — BadVideo; сомнительное — предупреждения."""
    if v.duration < min_duration:
        raise BadVideo(f'Видео слишком короткое ({v.duration:.0f} с). Для квартиры нужно 3–8 минут, для одной комнаты — от 30 секунд.')
    if min(v.width, v.height) < 480:
        raise BadVideo(f'Слишком низкое разрешение ({v.width}×{v.height}). Нужно хотя бы 1080p.')
    warnings = []
    if v.duration < MIN_DURATION_S:
        warnings.append(f'Видео короткое ({v.duration:.0f} с): получится фрагмент, смотреть его хорошо только с ракурсов, близких к пути камеры.')
    if v.duration > LONG_DURATION_S:
        warnings.append(f'Видео длинное ({v.duration / 60:.0f} мин): кадры возьмём реже, мелкие детали могут потеряться.')
    if v.hdr:
        warnings.append('Видео снято в HDR: цвета в сцене могут получиться блёклыми. Для следующей съёмки выключите HDR.')
    if min(v.width, v.height) < 720:
        warnings.append('Разрешение ниже 720p: сцена будет размытой.')
    return warnings


def frames_for(duration: float, preset: Preset) -> int:
    """
    Сколько кадров брать: число из пресета рассчитано на ~30 с обхода одной комнаты. Длинное видео
    (обход квартиры) получает больше кадров — до втрое, иначе соседние кадры расходятся слишком далеко
    и съёмка распадается на части. Время привязки кадров и убирания смаза растёт пропорционально.
    """
    want = round(preset.frames * duration / FRAMES_BASE_SECONDS)
    return max(preset.frames, min(want, preset.frames * FRAMES_MAX_FACTOR))


def candidate_fps(v: VideoInfo, frames: int, oversample: int = 3) -> float:
    """Частота кадров-кандидатов: втрое больше нужного, чтобы было из чего выбирать резкие."""
    want = frames * oversample / max(v.duration, 1e-6)
    return round(min(v.fps or want, max(want, 0.2)), 3)


def pick_sharpest(scores: list[float], n: int) -> list[int]:
    """
    Отбор кадров: делим ряд кандидатов на n равных окон по времени и в каждом берём самый
    резкий. Так кадры идут равномерно по всему обходу (важно для сопоставления соседних)
    и при этом пропускаются смазанные.
    """
    if n <= 0 or not scores:
        return []
    if n >= len(scores):
        return list(range(len(scores)))
    picked = []
    for w in range(n):
        a = w * len(scores) // n
        b = max(a + 1, (w + 1) * len(scores) // n)
        picked.append(max(range(a, b), key=lambda i: scores[i]))
    return picked


def blurry_share(scores: list[float], threshold: float = BLUR_THRESHOLD) -> float:
    return sum(1 for s in scores if s < threshold) / len(scores) if scores else 0.0


@dataclass
class ModelStats:
    path: Path
    images: int
    points: int


def count_images_txt(text: str) -> int:
    """images.txt COLMAP: на каждый кадр две строки (вторая — точки, бывает пустой)."""
    lines = [l for l in text.splitlines() if not l.startswith('#')]
    while lines and not lines[-1].strip():
        lines.pop()
    return (len(lines) + 1) // 2


def count_points_txt(text: str) -> int:
    return sum(1 for l in text.splitlines() if l.strip() and not l.startswith('#'))


def choose_model(models: list[ModelStats]) -> ModelStats | None:
    """Если сцена распалась на части — берём часть с наибольшим числом кадров."""
    return max(models, key=lambda m: (m.images, m.points), default=None)


@dataclass
class Verdict:
    ok: bool
    ratio: float
    warnings: list[str] = field(default_factory=list)
    error: str = ''


def judge_reconstruction(selected: int, model: ModelStats | None, parts: int) -> Verdict:
    """Хватит ли привязанных кадров, чтобы обучать сцену."""
    if not model or selected == 0:
        return Verdict(False, 0.0, error='Не удалось восстановить, откуда снят каждый кадр: на видео слишком мало общих деталей между кадрами.')
    ratio = model.images / selected
    if ratio < REGISTERED_FAIL or model.points < MIN_POINTS:
        return Verdict(
            False,
            ratio,
            error=f'Привязать удалось только {model.images} кадров из {selected} ({ratio:.0%}). '
            'Обычно так бывает при быстрой съёмке, смазанных кадрах, голых белых стенах или когда камера долго смотрит в окно.',
        )
    warnings = []
    if ratio < REGISTERED_WARN:
        warnings.append(f'Привязано {model.images} кадров из {selected} ({ratio:.0%}): в сцене могут быть дыры и размытые участки.')
    if parts > 1:
        warnings.append(f'Съёмка распалась на {parts} несвязанные части; в сцену вошла самая большая. Снимайте переходы между комнатами без остановки.')
    return Verdict(True, ratio, warnings)


# ---------------------------------------------------------------- команды внешних программ


def extract_cmd(video: Path, out_dir: Path, fps: float, long_side: int) -> list[str]:
    # Длинная сторона не больше long_side, обе стороны чётные; поворот телефона ffmpeg применяет сам.
    scale = f"scale='if(gte(iw,ih),min({long_side},iw),-2)':'if(gte(iw,ih),-2,min({long_side},ih))'"
    return [TOOLS['ffmpeg'], '-hide_banner', '-loglevel', 'error', '-y', '-i', str(video),
            '-vf', f'fps={fps},{scale}', '-q:v', '2', str(out_dir / '%06d.jpg')]


MATCH_THREADS = 16


def colmap_cmds(db: Path, images: Path, sparse: Path, mapper: str, gpu: bool, vocab_tree: str | None,
                lightglue: str | None = None) -> list[list[str]]:
    c = TOOLS['colmap']
    g = '1' if gpu else '0'
    # Потоки сопоставления — не больше MATCH_THREADS: на машине со 104 ядрами COLMAP 4.2.1 падал при
    # индексации кадров для поиска петель («corrupted size vs. prev_size»); сопоставление и так на видеокарте.
    threads = str(min(os.cpu_count() or MATCH_THREADS, MATCH_THREADS))
    match = [c, 'sequential_matcher', '--database_path', str(db),
             '--FeatureMatching.use_gpu', g, '--SequentialMatching.overlap', '15',
             '--SequentialMatching.quadratic_overlap', '1',
             '--FeatureMatching.num_threads', threads, '--SequentialMatching.num_threads', threads]
    if lightglue:
        # Нейросетевое сопоставление признаков SIFT (LightGlue): больше верных пар на смазанных и однотонных кадрах.
        match += ['--FeatureMatching.type', 'SIFT_LIGHTGLUE', '--SiftMatching.lightglue_model_path', lightglue]
    if vocab_tree:
        # Поиск петель: вернулись в уже снятую комнату — кадры свяжутся, даже если далеко во времени.
        match += ['--SequentialMatching.loop_detection', '1', '--SequentialMatching.vocab_tree_path', vocab_tree]
    mapper_cmd = ([c, 'global_mapper', '--database_path', str(db), '--image_path', str(images), '--output_path', str(sparse)]
                  if mapper == 'global' else
                  [c, 'mapper', '--database_path', str(db), '--image_path', str(images), '--output_path', str(sparse)])
    return [
        # Одна камера на всё видео; OPENCV учитывает искажения объектива телефона.
        [c, 'feature_extractor', '--database_path', str(db), '--image_path', str(images),
         '--ImageReader.single_camera', '1', '--ImageReader.camera_model', 'OPENCV',
         '--FeatureExtraction.use_gpu', g],
        match,
        mapper_cmd,
    ]


STRATEGIES = ('default', 'mcmc')

# Оценка качества: каждый EVAL_EVERY-й кадр (из резких) откладывается и не участвует в обучении;
# по нему считаются PSNR / SSIM / LPIPS — с поправкой цвета, иначе мешают перепады экспозиции телефона.
EVAL_EVERY = 8
# Смазанные кадры убираются из обучения, только если их не меньше этой доли. Замер (--eval, standard):
# IMG_2994 — смазано 38 %, без них +0,54 дБ PSNR; Beaufort Park — 7 %, без них −0,58 дБ
# (на коротком ролике каждый кадр — редкий вид, а выигрывать почти нечего).
SHARP_ONLY_MIN_BLURRY = 0.25


@dataclass(frozen=True)
class TrainOptions:
    pose_opt: bool = False  # уточнять положения камер при обучении
    depth_loss: bool = False  # глубина точек COLMAP как подсказка формы
    antialiased: bool = False  # сглаживание (меньше мерцания при отдалении)
    absgrad: bool = False  # рост гауссиан по абсолютному градиенту (AbsGS): больше мелких деталей
    sharp_only: bool = False  # учиться только на резких кадрах
    eval: bool = False  # отложить проверочные кадры и посчитать метрики
    mono_depth: bool = False  # плотная глубина MoGe-2 по каждому кадру (вместе с глубиной точек COLMAP)
    depth_lambda: float | None = None  # вес подсказки глубины (у gsplat по умолчанию 0.01)


def eval_split(names: list[str], sharp: set[str], every: int = EVAL_EVERY) -> tuple[list[str], list[str]]:
    """Проверочные кадры: каждый every-й по порядку, только резкие. Возвращает (проверочные, смазанные)."""
    ordered = sorted(names)
    val = [n for i, n in enumerate(ordered) if i % every == 0 and n in sharp]
    blurry = [n for n in ordered if n not in sharp]
    return val, blurry


def drop_blurry_decision(total: int, val: int, blurry: int) -> tuple[bool, str | None]:
    """Убирать ли смазанные кадры из обучения. Возвращает (убирать, пояснение для отчёта или None)."""
    if not total or blurry / total < SHARP_ONLY_MIN_BLURRY:
        return False, (f'Смазанных кадров {blurry / total:.0%} (меньше {SHARP_ONLY_MIN_BLURRY:.0%}) — '
                       'обучение на всех: без них сцена теряет виды, а выигрыша почти нет.') if total else None
    if total - val - blurry < 0.3 * total:
        return False, 'Резких кадров слишком мало — обучение на всех кадрах.'
    return True, None


def train_cmd(data: Path, result: Path, p: Preset, strategy: str = 'default', exposure_fix: bool = True,
              opts: TrainOptions = TrainOptions(), val_names: Path | None = None,
              exclude_names: Path | None = None) -> list[str]:
    """
    Обучение gsplat. Стратегия по умолчанию — классическая (из статьи 3DGS): на видео с телефона,
    где много смазанных кадров, MCMC расходилась (ошибка росла, точки разлетались на тысячи
    единиц, гауссианы вытягивались в «иглы»), а классическая сходилась на тех же кадрах.
    MCMC — опция для резких съёмок: даёт больше деталей, число гауссиан ограничено p.cap.
    """
    cmd = [sys.executable, TOOLS['trainer'], strategy]
    if val_names or exclude_names or opts.mono_depth:
        # Выбор кадров по именам и глубина MoGe — через обёртку train.py (gsplat умеет делить только по номеру).
        cmd = [sys.executable, TOOLS['train'], '--trainer', TOOLS['trainer']]
        if val_names:
            cmd += ['--val-names', str(val_names)]
        if exclude_names:
            cmd += ['--exclude-names', str(exclude_names)]
        if opts.mono_depth:
            cmd += ['--mono-depth']
        cmd += ['--', strategy]
    cmd += ['--disable_viewer',
            '--data_dir', str(data), '--data_factor', '1', '--result_dir', str(result),
            '--max_steps', str(p.steps), '--save_ply', '--ply_steps', str(p.steps),
            '--save_steps', str(p.steps)]
    if opts.eval:
        cmd += ['--eval_steps', str(p.steps), '--use_color_correction_metric', '--disable_video']
    else:
        # Без оценки отложенных кадров не нужно: учимся на всех (кроме первого).
        cmd += ['--eval_steps', '-1', '--test_every', '1000000']
    if strategy == 'mcmc':
        cmd += ['--strategy.cap-max', str(p.cap)]
    if opts.pose_opt:
        cmd += ['--pose_opt']
    if opts.depth_loss or opts.mono_depth:
        cmd += ['--depth_loss']
    if opts.depth_lambda is not None and (opts.depth_loss or opts.mono_depth):
        cmd += ['--depth_lambda', str(opts.depth_lambda)]
    if opts.antialiased:
        cmd += ['--antialiased']
    if opts.absgrad and strategy == 'default':
        # Порог роста для абсолютного градиента — как советуют авторы gsplat (0.0008 вместо 0.0002).
        cmd += ['--strategy.absgrad', '--strategy.grow_grad2d', '0.0008']
    if exposure_fix:
        # Поправка яркости и цвета для каждого кадра (bilateral grid): телефон меняет экспозицию
        # и баланс белого на ходу — без поправки модель «запекает» эти перепады пятнами в сцену.
        cmd += ['--post_processing', 'bilateral_grid', '--bilateral_grid_fused']
    return cmd


def read_metrics(result: Path) -> dict:
    """Метрики последней оценки gsplat (stats/val_stepNNNN.json), округлённые."""
    files = sorted((result / 'stats').glob('val_step*.json'), key=lambda p: int(p.stem.rsplit('step', 1)[1]))
    if not files:
        return {}
    stats = json.loads(files[-1].read_text(encoding='utf-8'))
    keys = ('psnr', 'ssim', 'lpips', 'cc_psnr', 'cc_ssim', 'cc_lpips', 'num_GS')
    return {k: (round(stats[k], 4) if isinstance(stats[k], float) else stats[k]) for k in keys if k in stats}


def deblur_cmd(src: Path, dst: Path) -> list[str]:
    return [sys.executable, TOOLS['deblur'], str(src), str(dst)]


# ---------------------------------------------------------------- ориентация и стартовый вид
#
# gsplat обучает сцену в «нормализованных» координатах: сначала выравнивает «вверх» по камерам,
# потом поворачивает по главным осям облака точек и угадывает, где пол. На проходе камеры в одну
# сторону эта догадка ошибается (сцена выходит перевёрнутой и наклонённой). Поэтому «вверх» берём
# из самих камер: телефон держат вертикально, среднее «вверх» камер — настоящий верх.
#
# Системы координат: gsplat (камеры OpenCV: x вправо, y вниз, z вперёд) → файл SOG (ось y вниз,
# как у исходного 3DGS) → просмотрщик PlayCanvas (поворачивает файл на 180° вокруг z: (x, y, z) → (−x, −y, z)).

Mat = list[list[float]]
Vec = list[float]
FILE_UP = [0.0, -1.0, 0.0]  # «вверх» в файле
FILE_TO_VIEWER = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
START_COMMENT = 'video2sog_start'
PATH_COMMENT = 'video2sog_path'
PATH_MAX_POSES = 240  # маршрут съёмки в комментариях файла: столько положений камеры хватает для плавного облёта


def _dot(a: Vec, b: Vec) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Vec) -> Vec:
    n = math.sqrt(_dot(a, a)) or 1.0
    return [x / n for x in a]


def _cross(a: Vec, b: Vec) -> Vec:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def mat_vec(m: Mat, v: Vec) -> Vec:
    return [_dot(row, v) for row in m]


def mat_mul(a: Mat, b: Mat) -> Mat:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def rotation_between(a: Vec, b: Vec) -> Mat:
    """Кратчайший поворот, переводящий направление a в b (формула Родрига)."""
    a, b = _norm(a), _norm(b)
    v = _cross(a, b)
    c = _dot(a, b)
    if c < -1 + 1e-9:  # противоположные: поворот на 180° вокруг любой оси, перпендикулярной a
        axis = _norm(_cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]))
        return [[2 * axis[i] * axis[j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    k = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    k2 = mat_mul(k, k)
    f = 1 / (1 + c)
    return [[(1.0 if i == j else 0.0) + k[i][j] + k2[i][j] * f for j in range(3)] for i in range(3)]


def euler_for_splat_transform(r: Mat) -> tuple[float, float, float]:
    """
    Углы для «splat-transform -r a,b,c», дающие поворот r. Порядок проверен опытом на
    splat-transform 3.12: -r a,b,c = Rz(c)·Ry(−b)·Rx(−a).
    """
    beta = -math.asin(max(-1.0, min(1.0, r[2][0])))
    alpha = math.atan2(r[2][1], r[2][2])
    gamma = math.atan2(r[1][0], r[0][0])
    return (-math.degrees(alpha), -math.degrees(beta), math.degrees(gamma))


def viewer_pose(r: Mat, cam: Mat) -> tuple[Vec, Vec]:
    """Камера gsplat → (положение, точка на 1 единицу впереди) в системе просмотрщика."""
    to_viewer = mat_mul(FILE_TO_VIEWER, r)
    pos = mat_vec(to_viewer, [cam[i][3] for i in range(3)])
    fwd = mat_vec(to_viewer, [cam[i][2] for i in range(3)])
    return pos, [p + f for p, f in zip(pos, fwd)]


def alignment(cam_to_world: list[Mat]) -> tuple[Mat, Vec, Vec]:
    """
    По камерам gsplat (матрицы 4×4 или 3×4 «камера → мир», OpenCV) — поворот gsplat → файл
    и стартовый вид в системе просмотрщика: положение первой камеры и точка, куда она смотрит.
    """
    ups = [[-m[i][1] for i in range(3)] for m in cam_to_world]  # −y камеры — «вверх»
    up = _norm([sum(u[i] for u in ups) / len(ups) for i in range(3)])
    r = rotation_between(up, FILE_UP)
    pos, target = viewer_pose(r, cam_to_world[0])
    return r, pos, target


def start_comment(pos: Vec, target: Vec) -> str:
    return START_COMMENT + ' ' + ' '.join(f'{x:.5f}' for x in [*pos, *target])


def frame_time(name: str, index: int, seconds_per_frame: float) -> float:
    """Время кадра в видео: отобранные кадры названы по порядку (000001.jpg …) и идут равномерно."""
    m = re.search(r'(\d+)\D*$', name)
    number = int(m.group(1)) if m else index + 1
    return max(0.0, (number - 0.5) * seconds_per_frame)


def path_comments(r: Mat, cams: list[tuple[str, Mat]], seconds_per_frame: float,
                  max_poses: int = PATH_MAX_POSES) -> list[str]:
    """
    Маршрут съёмки для облёта в туре: «video2sog_path t x y z tx ty tz» — время кадра в видео (с),
    положение камеры и точка, куда она смотрит, в системе просмотрщика. Кадры — по времени;
    если их больше max_poses, берутся равномерно.
    """
    timed = sorted((frame_time(n, i, seconds_per_frame), m) for i, (n, m) in enumerate(cams))
    if len(timed) > max_poses:
        timed = [timed[round(k * (len(timed) - 1) / (max_poses - 1))] for k in range(max_poses)]
    out = []
    for t, cam in timed:
        pos, target = viewer_pose(r, cam)
        out.append(f'{PATH_COMMENT} {t:.2f} ' + ' '.join(f'{x:.4f}' for x in [*pos, *target]))
    return out


def ply_with_comment(src: Path, dst: Path, comment: str | list[str]) -> None:
    """Копия PLY с дополнительными строками comment в заголовке (splat-transform переносит их в SOG)."""
    with open(src, 'rb') as f, open(dst, 'wb') as out:
        first = f.readline()
        if not first.startswith(b'ply'):
            raise ToolError(f'{src} — не PLY')
        out.write(first)
        line = f.readline()
        out.write(line)  # format …
        for c in [comment] if isinstance(comment, str) else comment:
            out.write(f'comment {c}\n'.encode('ascii'))
        shutil.copyfileobj(f, out, 16 * 1024 * 1024)


def camera_poses(data_dir: Path) -> list[tuple[str, Mat]]:
    """Камеры (имя кадра, матрица) в нормализованных координатах — тем же кодом gsplat, что при обучении."""
    sys.path.insert(0, str(Path(TOOLS['trainer']).parent))
    from datasets.colmap import Parser  # пример gsplat; есть только на сервере

    p = Parser(data_dir=str(data_dir), factor=1, normalize=True, test_every=1_000_000)
    return [(str(n), m.tolist()) for n, m in zip(p.image_names, p.camtoworlds)]


# Палитра цветов SOG при сжатии на процессоре (на видеокарте размер подбирается по точности цвета).
CPU_SH_PALETTE = 16384


def export_cmd(ply: Path, sog: Path, gpu_adapter: bool, euler: tuple[float, float, float] = (-90.0, 0.0, 0.0),
               floater_voxel: float | None = None) -> list[str]:
    # По умолчанию (камер нет) — поворот на −90° вокруг x: «вверх» gsplat (z) переходит в −y файла.
    cmd = [TOOLS['splat_transform'], '-w']
    if not gpu_adapter:
        # Без видеокарты палитра цветов подбирается в один поток за время ~ точки × палитра:
        # сцена из 300 тыс. точек с палитрой по умолчанию (65536) сжималась 10 часов.
        cmd += ['-g', 'cpu', '--sh-palette-size', str(CPU_SH_PALETTE)]
    cmd += [str(ply), '-r', ','.join(_angle(a) for a in euler), '-N']
    if floater_voxel and gpu_adapter:  # фильтр работает только на видеокарте
        cmd += ['-F', f'{floater_voxel:.4g},{FLOATER_OPACITY},{FLOATER_MIN_CONTRIBUTION}']
    return cmd + [str(sog)]


def ply_positions(path: Path):
    """Координаты x, y, z гауссиан из бинарного PLY (numpy-массив N×3)."""
    import numpy as np

    types = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int8': 'i1',
             'short': 'i2', 'ushort': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4'}
    with open(path, 'rb') as f:
        if not f.readline().startswith(b'ply'):
            raise ToolError(f'{path} — не PLY')
        count, fields, endian, in_vertex = 0, [], '<', False
        while (line := f.readline().decode('ascii', 'replace').strip()) != 'end_header':
            parts = line.split()
            if parts[:1] == ['format']:
                if parts[1] == 'ascii':
                    raise ToolError(f'{path}: текстовый PLY не поддерживается')
                endian = '>' if parts[1] == 'binary_big_endian' else '<'
            elif parts[:1] == ['element']:
                in_vertex = parts[1] == 'vertex'
                if in_vertex:
                    count = int(parts[2])
            elif parts[:1] == ['property'] and in_vertex:
                fields.append((parts[2], endian + types[parts[1]]))
        data = np.fromfile(f, dtype=np.dtype(fields), count=count)
    return np.stack([data['x'], data['y'], data['z']], axis=1).astype(np.float64)


def floater_voxel(ply: Path) -> float:
    """Размер вокселя для чистки «облаков»: доля размера сцены без крайних 2% точек по каждой оси."""
    import numpy as np

    pos = ply_positions(ply)
    pos = pos[np.isfinite(pos).all(axis=1)]
    lo, hi = np.percentile(pos, 2, axis=0), np.percentile(pos, 98, axis=0)
    return float((hi - lo).max()) / FLOATER_VOXELS


def _angle(a: float) -> str:
    """Угол для командной строки: 4 знака, без хвостовых нулей и без «-0»."""
    s = f'{a:.4f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


# ---------------------------------------------------------------- выполнение


class Runner:
    def __init__(self, work: Path, dry_run: bool):
        self.work = work
        self.dry_run = dry_run
        self.logs = work / 'logs'
        self.logs.mkdir(parents=True, exist_ok=True)

    def run(self, cmd: list[str], log_name: str, capture: bool = False) -> str:
        print('  $ ' + ' '.join(cmd), flush=True)
        if self.dry_run:
            return ''
        log = self.logs / f'{log_name}.log'
        with open(log, 'a', encoding='utf-8') as f:
            f.write('$ ' + ' '.join(cmd) + '\n')
            f.flush()
            proc = subprocess.run(cmd, stdout=subprocess.PIPE if capture else f, stderr=f, text=True)
        if proc.returncode != 0:
            tail = log.read_text(encoding='utf-8', errors='replace').splitlines()[-15:]
            raise ToolError(f'{Path(cmd[0]).name} завершился с кодом {proc.returncode}. Конец журнала {log}:\n' + '\n'.join(tail))
        return proc.stdout if capture else ''


def done(work: Path, stage: str) -> bool:
    return (work / f'.done-{stage}').exists()


def mark(work: Path, stage: str) -> None:
    (work / f'.done-{stage}').touch()


def sharpness(path: Path) -> float:
    import cv2  # есть в контейнере (зависимость примеров gsplat)

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape
    k = 640 / max(h, w)
    if k < 1:
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def model_stats(r: Runner, model_dir: Path) -> ModelStats:
    txt = r.work / 'colmap' / 'txt' / model_dir.name
    txt.mkdir(parents=True, exist_ok=True)
    r.run([TOOLS['colmap'], 'model_converter', '--input_path', str(model_dir), '--output_path', str(txt), '--output_type', 'TXT'], 'colmap')
    return ModelStats(
        model_dir,
        count_images_txt((txt / 'images.txt').read_text(encoding='utf-8')),
        count_points_txt((txt / 'points3D.txt').read_text(encoding='utf-8')),
    )


def find_models(sparse: Path) -> list[Path]:
    if (sparse / 'cameras.bin').exists():
        return [sparse]
    return sorted(p for p in sparse.iterdir() if p.is_dir() and (p / 'cameras.bin').exists())


def splat_gpu_available() -> bool:
    """Видит ли splat-transform видеокарту (WebGPU через Vulkan). Без неё сжатие в разы медленнее."""
    try:
        out = subprocess.run([TOOLS['splat_transform'], '--list-gpus'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    text = (out.stdout + out.stderr).lower()
    return out.returncode == 0 and any(k in text for k in ('nvidia', 'geforce', 'tesla', 'rtx', 'radeon', 'apple'))


def process(args: argparse.Namespace) -> dict:
    preset = PRESETS[args.preset]
    video = Path(args.video).resolve()
    out = Path(args.out).resolve()
    work = Path(args.work).resolve() if args.work else out / 'work'
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    r = Runner(work, args.dry_run)
    report: dict = {'video': video.name, 'preset': args.preset, 'frames': preset.frames, 'stages': {}, 'warnings': []}

    def stage(name: str, title: str):
        print(f'\n▸ {title}', flush=True)
        return time.monotonic()

    def finish(name: str, t0: float) -> None:
        report['stages'][name] = round(time.monotonic() - t0, 1)
        if not args.dry_run:
            mark(work, name)

    # 1. Проверка видео
    t0 = stage('probe', 'Проверка видео')
    if args.dry_run:
        info = VideoInfo(300, 30, 3840, 2160, False)
    else:
        raw = r.run([TOOLS['ffprobe'], '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', '-select_streams', 'v:0', str(video)], 'probe', capture=True)
        info = parse_probe(json.loads(raw))
    report['video_info'] = info.__dict__
    report['warnings'] += check_video(info, args.min_duration)
    frames = args.frames or frames_for(info.duration, preset)
    preset = Preset(frames, preset.long_side, preset.steps, preset.cap)
    report['frames'] = frames
    finish('probe', t0)

    # 2. Кадры-кандидаты и отбор резких
    cand = work / 'candidates'
    images = work / 'images'
    if not done(work, 'frames'):
        t0 = stage('frames', 'Кадры из видео')
        for d in (cand, images):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        r.run(extract_cmd(video, cand, candidate_fps(info, preset.frames), preset.long_side), 'ffmpeg')
        if not args.dry_run:
            files = sorted(cand.glob('*.jpg'))
            scores = [sharpness(f) for f in files]
            picked = pick_sharpest(scores, preset.frames)
            for k, i in enumerate(picked):
                shutil.copy2(files[i], images / f'{k + 1:06d}.jpg')  # имена по порядку — для сопоставления соседних
            share = blurry_share([scores[i] for i in picked])
            report['blurry_share'] = round(share, 3)
            if share > BLURRY_WARN_SHARE:
                report['warnings'].append(f'Смазано {share:.0%} отобранных кадров: снимайте медленнее и при лучшем свете.')
            if not args.keep_work:
                shutil.rmtree(cand, ignore_errors=True)
        finish('frames', t0)
    selected = len(list(images.glob('*.jpg'))) if not args.dry_run else preset.frames
    report['selected_frames'] = selected

    # 2б. Убирание смаза нейросетью (NAFNet; выключается --no-deblur); исходные кадры — в images-orig
    if args.deblur and not done(work, 'deblur'):
        t0 = stage('deblur', 'Убирание смаза с кадров (NAFNet)')
        orig = work / 'images-orig'
        if not args.dry_run:
            if not orig.exists():
                images.rename(orig)
            shutil.rmtree(images, ignore_errors=True)
        r.run(deblur_cmd(orig, images), 'deblur')
        if not args.dry_run:
            scores = [sharpness(f) for f in sorted(images.glob('*.jpg'))]
            report['blurry_share_after_deblur'] = round(blurry_share(scores), 3)
            print(f"  смазанных кадров: {report.get('blurry_share', 0):.0%} → {report['blurry_share_after_deblur']:.0%}")
        finish('deblur', t0)

    # 3. Положения камер (COLMAP)
    cdir = work / 'colmap'
    sparse = cdir / 'sparse'
    if not done(work, 'colmap'):
        t0 = stage('colmap', 'Положения камер (COLMAP)')
        shutil.rmtree(cdir, ignore_errors=True)
        sparse.mkdir(parents=True)
        vocab = TOOLS['vocab_tree'] if Path(TOOLS['vocab_tree']).exists() or args.dry_run else None
        if not vocab:
            report['warnings'].append('Словарь для поиска петель не найден: кадры свяжутся только с соседними по времени.')
        lightglue = None
        if args.matcher == 'lightglue':
            if Path(TOOLS['lightglue']).exists() or args.dry_run:
                lightglue = TOOLS['lightglue']
            else:
                report['warnings'].append(f'Нет весов LightGlue ({TOOLS["lightglue"]}) — кадры сопоставлены классическим способом.')
        report['matcher'] = 'lightglue' if lightglue else 'sift'
        for cmd in colmap_cmds(cdir / 'database.db', images, sparse, args.mapper, not args.cpu_colmap, vocab, lightglue):
            r.run(cmd, 'colmap')
        finish('colmap', t0)

    # 4. Проверка качества
    t0 = stage('check', 'Проверка качества реконструкции')
    if args.dry_run:
        model = ModelStats(sparse / '0', selected, 50_000)
        parts = 1
    else:
        models = [model_stats(r, m) for m in find_models(sparse)]
        model = choose_model(models)
        parts = len(models)
    verdict = judge_reconstruction(selected, model, parts)
    report['registered_frames'] = model.images if model else 0
    report['registered_ratio'] = round(verdict.ratio, 3)
    report['sparse_points'] = model.points if model else 0
    report['warnings'] += verdict.warnings
    report['stages']['check'] = round(time.monotonic() - t0, 1)
    if not verdict.ok:
        raise BadVideo(verdict.error)
    print(f'  привязано кадров: {report["registered_frames"]} из {selected} ({verdict.ratio:.0%}), точек: {report["sparse_points"]}')

    # 5. Обучение (gsplat)
    data = work / 'data'
    result = work / 'train'
    if not done(work, 'train'):
        t0 = stage('train', f'Обучение сцены (gsplat, {preset.steps} шагов)')
        shutil.rmtree(data, ignore_errors=True)
        (data / 'sparse').mkdir(parents=True)
        if not args.dry_run:
            (data / 'images').symlink_to(images, target_is_directory=True)
            shutil.copytree(model.path, data / 'sparse' / '0')
        opts = TrainOptions(args.pose_opt, args.depth_loss, args.antialiased, args.absgrad, args.sharp_only, args.eval,
                            args.mono_depth, args.depth_lambda)
        if opts.mono_depth and not args.dry_run and importlib.util.find_spec('moge') is None:
            # Старый образ без шага install/moge.sh — учимся без подсказки, а не падаем.
            report['warnings'].append('MoGe-2 не установлена (install.sh moge) — обучение без подсказки глубины.')
            opts = dataclasses.replace(opts, mono_depth=False)
        val_file = exclude_file = None
        if (opts.eval or opts.sharp_only) and not args.dry_run:
            names = sorted(f.name for f in images.glob('*.jpg'))
            sharp = {n for n in names if sharpness(images / n) >= BLUR_THRESHOLD}
            val, blurry = eval_split(names, sharp, EVAL_EVERY if opts.eval else 10**9)
            if opts.eval:
                val_file = work / 'val-names.txt'
                val_file.write_text('\n'.join(val), encoding='utf-8')
                report['eval_frames'] = len(val)
            if opts.sharp_only:
                drop, note = drop_blurry_decision(len(names), len(val), len(blurry))
                if note:
                    print(f'  {note}')
                    report['notes'] = report.get('notes', []) + [note]
                if drop:
                    exclude_file = work / 'blurry-names.txt'
                    exclude_file.write_text('\n'.join(blurry), encoding='utf-8')
                    report['train_excluded_blurry'] = len(blurry)
        elif opts.eval or opts.sharp_only:
            val_file = work / 'val-names.txt' if opts.eval else None
            exclude_file = work / 'blurry-names.txt' if opts.sharp_only else None
        report['train_options'] = {k: v for k, v in opts.__dict__.items() if v not in (False, None)}
        r.run(train_cmd(data, result, preset, args.strategy, not args.no_exposure_fix, opts, val_file, exclude_file), 'train')
        finish('train', t0)
    if args.eval and not args.dry_run:
        report['metrics'] = read_metrics(result)
        if report['metrics']:
            m = report['metrics']
            print(f"  качество на отложенных кадрах: PSNR {m.get('cc_psnr', 0):.2f}, SSIM {m.get('cc_ssim', 0):.4f}, LPIPS {m.get('cc_lpips', 0):.3f}")

    # 6. Сжатие в SOG
    t0 = stage('export', 'Сжатие в SOG (splat-transform)')
    plys = sorted((result / 'ply').glob('*.ply'), key=lambda p: p.stat().st_mtime) if not args.dry_run else [result / 'ply' / 'point_cloud.ply']
    if not plys:
        raise ToolError(f'Обучение не сохранило PLY в {result / "ply"}')
    gpu = args.dry_run or splat_gpu_available()
    if not gpu:
        report['warnings'].append('splat-transform не видит видеокарту (нужен Vulkan; в Docker — NVIDIA_DRIVER_CAPABILITIES=all) — '
                                  f'сжатие идёт на процессоре: часами вместо секунд, палитра цветов уменьшена до {CPU_SH_PALETTE}.')
    sog = out / 'scene.sog'
    ply, euler = plys[-1], (-90.0, 0.0, 0.0)
    if not args.dry_run:
        try:
            cams = camera_poses(data)
            rot, pos, target = alignment([m for _, m in cams])
            euler = euler_for_splat_transform(rot)
            ply = work / 'scene-aligned.ply'
            path = path_comments(rot, cams, info.duration / max(selected, 1))
            ply_with_comment(plys[-1], ply, [start_comment(pos, target), *path])
            report['alignment'] = {'euler': [round(a, 3) for a in euler], 'start': [round(x, 4) for x in pos],
                                   'target': [round(x, 4) for x in target], 'path_poses': len(path)}
        except Exception as e:  # без камер — прежний поворот, стартовый вид посчитает тур
            report['warnings'].append(f'Не удалось выровнять сцену по камерам ({e}); возможен наклон.')
    voxel = None
    if args.floater_filter and gpu:
        voxel = 0.05 if args.dry_run else floater_voxel(ply)
        report['floater_voxel'] = round(voxel, 5)
    elif args.floater_filter:
        report['warnings'].append('Чистка «облаков» пропущена: она работает только на видеокарте.')
    r.run(export_cmd(ply, sog, gpu, euler, voxel), 'export')
    if ply != plys[-1]:
        ply.unlink(missing_ok=True)
    report['stages']['export'] = round(time.monotonic() - t0, 1)
    if not args.dry_run:
        report['sog_bytes'] = sog.stat().st_size
        if args.keep_ply:
            shutil.copy2(plys[-1], out / 'scene.ply')
    report['status'] = 'ok'
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Видео квартиры → сцена SOG для фотореалистичного тура.')
    ap.add_argument('video', help='видеофайл (mp4, mov)')
    ap.add_argument('--out', required=True, help='папка результата: scene.sog и report.json')
    ap.add_argument('--work', help='рабочая папка (по умолчанию <out>/work); при повторном запуске готовые этапы пропускаются')
    ap.add_argument('--preset', choices=sorted(PRESETS), default='standard', help='fast — черновик, standard — для показа')
    ap.add_argument('--frames', type=int, help='сколько кадров брать (по умолчанию — по пресету и длине видео)')
    ap.add_argument('--mapper', choices=['global', 'incremental'], default='global', help='global (GLOMAP) быстрее; incremental — запасной, надёжнее на трудных съёмках')
    ap.add_argument('--matcher', choices=['sift', 'lightglue'], default='sift',
                    help='сопоставление кадров: sift — классическое; lightglue — нейросетью (больше привязанных кадров на трудных съёмках)')
    ap.add_argument('--cpu-colmap', action='store_true', help='COLMAP без видеокарты (медленно; для отладки)')
    ap.add_argument('--keep-work', action='store_true', help='не удалять кадры-кандидаты')
    ap.add_argument('--keep-ply', action='store_true', help='сохранить и несжатый PLY')
    ap.add_argument('--deblur', action=argparse.BooleanOptionalAction, default=True,
                    help='убирать смаз с кадров нейросетью NAFNet перед реконструкцией (по умолчанию; +~0,5 с на кадр). '
                         '--no-deblur — без него')
    ap.add_argument('--floater-filter', action=argparse.BooleanOptionalAction, default=True,
                    help='убирать висящие в воздухе «облака» при сжатии (по умолчанию; только на видеокарте). '
                         '--no-floater-filter — без чистки')
    ap.add_argument('--no-exposure-fix', action='store_true',
                    help='не выравнивать яркость и цвет между кадрами при обучении')
    ap.add_argument('--strategy', choices=STRATEGIES, default='default',
                    help='обучение gsplat: default — устойчивое (по умолчанию), mcmc — больше деталей на резких съёмках, но может разойтись')
    ap.add_argument('--min-duration', type=float, default=MIN_DURATION_S,
                    help=f'минимальная длина видео, с (по умолчанию {MIN_DURATION_S}; меньше — только для коротких тестовых клипов)')
    g = ap.add_argument_group('обучение (для подбора настроек)')
    g.add_argument('--eval', action='store_true',
                   help=f'отложить каждый {EVAL_EVERY}-й резкий кадр и посчитать по нему качество (PSNR/SSIM/LPIPS) в report.json')
    g.add_argument('--sharp-only', action=argparse.BooleanOptionalAction, default=True,
                   help=f'не учиться на смазанных кадрах, если их не меньше {SHARP_ONLY_MIN_BLURRY * 100:.0f}%%; для COLMAP они '
                        'остаются (по умолчанию включено: на IMG_2994 +0.5 дБ PSNR на отложенных кадрах)')
    g.add_argument('--pose-opt', action='store_true', help='уточнять положения камер при обучении')
    g.add_argument('--depth-loss', action='store_true', help='подсказка формы по глубине точек COLMAP')
    g.add_argument('--antialiased', action='store_true', help='сглаживание (меньше мерцания)')
    g.add_argument('--absgrad', action='store_true', help='рост гауссиан по абсолютному градиенту (больше деталей)')
    g.add_argument('--mono-depth', action=argparse.BooleanOptionalAction, default=True,
                   help='подсказка формы по глубине нейросети MoGe-2 для каждого кадра (по умолчанию включено: '
                        'на коротком ролике Beaufort Park лучше по всем метрикам, на IMG_2994 без потерь; +3 мин обучения)')
    g.add_argument('--depth-lambda', type=float, help='вес подсказки глубины (по умолчанию как в gsplat, 0.01)')
    ap.add_argument('--dry-run', action='store_true', help='только показать команды')
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    code = 0
    try:
        report = process(args)
    except BadVideo as e:
        report = {'status': 'bad_video', 'error': str(e), 'tips': TIPS}
        print(f'\n✗ Видео не подходит: {e}', file=sys.stderr)
        code = 2
    except ToolError as e:
        report = {'status': 'error', 'error': str(e)}
        print(f'\n✗ Сбой: {e}', file=sys.stderr)
        code = 1
    report['total_seconds'] = round(time.monotonic() - t0, 1)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if code == 0:
        for w in report.get('warnings', []):
            print(f'⚠ {w}')
        if args.dry_run:
            print('\n✓ Пробный прогон: команды выше, ничего не запускалось.')
        else:
            print(f'\n✓ Готово за {report["total_seconds"] / 60:.1f} мин: {out / "scene.sog"}')
    return code


if __name__ == '__main__':
    sys.exit(main())
