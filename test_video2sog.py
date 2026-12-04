"""Тесты логики конвейера, которая не требует видеокарты: python3 -m unittest discover pipeline"""
import contextlib
import importlib.util
import math
import io
import json
import tempfile
import unittest
from pathlib import Path

import video2sog as v


def info(duration=300, fps=30, w=3840, h=2160, hdr=False):
    return v.VideoInfo(duration, fps, w, h, hdr)


class RecipeTest(unittest.TestCase):
    """Шаги установки: каждый файл install/ШАГ.sh попадает в образ отдельным слоем и в публичный репозиторий."""
    here = Path(__file__).resolve().parent

    def test_every_install_step_is_copied(self):
        steps = sorted(p.name for p in (self.here / 'install').glob('*.sh'))
        self.assertEqual(steps, ['apt.sh', 'check.sh', 'colmap.sh', 'gsplat.sh', 'moge.sh', 'node.sh', 'script.sh'])
        docker = (self.here / 'Dockerfile').read_text(encoding='utf-8')
        # publish.sh есть только в основном проекте, в публичный репозиторий он не копируется
        publish_sh = self.here / 'publish.sh'
        publish = publish_sh.read_text(encoding='utf-8') if publish_sh.exists() else None
        install = (self.here / 'install.sh').read_text(encoding='utf-8')
        for name in steps:
            self.assertIn(f'install/{name}', docker)
            if publish is not None:
                self.assertIn(f'install/{name}', publish)
            self.assertIn(f' {name[:-3]}', install.split('for s in', 1)[1].split(';', 1)[0])
        # тяжёлые шаги копируются раньше лёгких, иначе правка скрипта пересоберёт COLMAP
        self.assertLess(docker.index('install/colmap.sh'), docker.index('install/script.sh'))
        self.assertLess(docker.index('install/gsplat.sh'), docker.index('video2sog.py deblur.py'))


class ProbeTest(unittest.TestCase):
    def test_parse(self):
        data = {
            'streams': [{'codec_type': 'video', 'width': 1920, 'height': 1080, 'avg_frame_rate': '30000/1001', 'color_transfer': 'arib-std-b67'}],
            'format': {'duration': '245.3'},
        }
        i = v.parse_probe(data)
        self.assertAlmostEqual(i.fps, 29.97, places=2)
        self.assertEqual((i.width, i.height, i.duration, i.hdr), (1920, 1080, 245.3, True))

    def test_no_video(self):
        with self.assertRaises(v.BadVideo):
            v.parse_probe({'streams': [{'codec_type': 'audio'}], 'format': {}})

    def test_check(self):
        with self.assertRaisesRegex(v.BadVideo, 'короткое'):
            v.check_video(info(duration=10))
        with self.assertRaisesRegex(v.BadVideo, 'разрешение'):
            v.check_video(info(w=640, h=360))
        self.assertEqual(v.check_video(info()), [])
        warnings = v.check_video(info(duration=20 * 60, hdr=True))
        self.assertEqual(len(warnings), 2)
        # Короткий тестовый клип: разрешён явно, но с предупреждением.
        short = v.check_video(info(duration=15), min_duration=8)
        self.assertEqual(len(short), 1)
        self.assertIn('короткое', short[0])


class FramesTest(unittest.TestCase):
    def test_candidate_fps(self):
        # 300 кадров из 5 минут ×3 — 3 кадра в секунду.
        self.assertEqual(v.candidate_fps(info(duration=300), 300), 3.0)
        # Не чаще, чем в самом видео.
        self.assertEqual(v.candidate_fps(info(duration=30, fps=24), 300), 24)

    def test_pick_sharpest_even_in_time(self):
        scores = [1, 9, 2, 3, 8, 1, 7, 2, 1]
        self.assertEqual(v.pick_sharpest(scores, 3), [1, 4, 6])
        self.assertEqual(v.pick_sharpest(scores, 20), list(range(9)))
        self.assertEqual(v.pick_sharpest([], 3), [])
        picked = v.pick_sharpest([float(i % 7) for i in range(1000)], 300)
        self.assertEqual(len(picked), 300)
        self.assertEqual(picked, sorted(picked))  # порядок по времени сохраняется

    def test_blurry_share(self):
        self.assertEqual(v.blurry_share([10, 100, 20, 200], threshold=40), 0.5)


class ColmapTest(unittest.TestCase):
    def test_count_images(self):
        text = '# Image list\n# two lines per image\n1 1 0 0 0 0 0 0 1 a.jpg\n10 20 -1\n2 1 0 0 0 0 0 0 1 b.jpg\n\n3 1 0 0 0 0 0 0 1 c.jpg\n1 2 3\n'
        self.assertEqual(v.count_images_txt(text), 3)
        # Последний кадр без точек: пустая вторая строка в конце файла.
        self.assertEqual(v.count_images_txt('1 a.jpg\n1 2 3\n2 b.jpg\n\n'), 2)
        self.assertEqual(v.count_images_txt('# пусто\n'), 0)

    def test_count_points(self):
        self.assertEqual(v.count_points_txt('# 3D points\n1 0 0 0 255 0 0 0.5 1 0\n2 1 1 1 0 0 0 0.3 2 5\n'), 2)

    def test_choose_and_judge(self):
        a = v.ModelStats(Path('0'), 110, 30_000)
        b = v.ModelStats(Path('1'), 260, 80_000)
        self.assertIs(v.choose_model([a, b]), b)
        self.assertIsNone(v.choose_model([]))

        ok = v.judge_reconstruction(300, b, 1)
        self.assertTrue(ok.ok)
        self.assertEqual(ok.warnings, [])

        partial = v.judge_reconstruction(300, v.ModelStats(Path('0'), 160, 40_000), 2)
        self.assertTrue(partial.ok)
        self.assertEqual(len(partial.warnings), 2)  # дыры и распад на части

        bad = v.judge_reconstruction(300, a, 3)
        self.assertFalse(bad.ok)
        self.assertIn('110 кадров из 300', bad.error)
        self.assertFalse(v.judge_reconstruction(300, None, 0).ok)
        self.assertFalse(v.judge_reconstruction(300, v.ModelStats(Path('0'), 290, 500), 1).ok)  # мало точек


class CommandsTest(unittest.TestCase):
    def test_export_rotates_for_viewer(self):
        cmd = v.export_cmd(Path('in.ply'), Path('out.sog'), gpu_adapter=True)
        self.assertEqual(cmd[cmd.index('-r') + 1], '-90,0,0')
        self.assertNotIn('cpu', cmd)
        cpu = v.export_cmd(Path('in.ply'), Path('out.sog'), gpu_adapter=False)
        self.assertIn('cpu', cpu)
        self.assertEqual(cpu[cpu.index('--sh-palette-size') + 1], str(v.CPU_SH_PALETTE))  # иначе сжатие идёт часами
        self.assertNotIn('--sh-palette-size', v.export_cmd(Path('in.ply'), Path('out.sog'), gpu_adapter=True))

    def test_colmap_loop_detection_only_with_vocab(self):
        with_vocab = v.colmap_cmds(Path('db'), Path('img'), Path('sp'), 'global', True, '/v.bin')
        self.assertEqual([c[1] for c in with_vocab], ['feature_extractor', 'sequential_matcher', 'global_mapper'])
        self.assertIn('--SequentialMatching.loop_detection', with_vocab[1])
        threads = int(with_vocab[1][with_vocab[1].index('--SequentialMatching.num_threads') + 1])
        self.assertLessEqual(threads, v.MATCH_THREADS)  # COLMAP падал при 104 потоках
        without = v.colmap_cmds(Path('db'), Path('img'), Path('sp'), 'incremental', False, None)
        self.assertNotIn('--FeatureMatching.type', with_vocab[1])  # по умолчанию — классическое сопоставление SIFT
        lg = v.colmap_cmds(Path('db'), Path('img'), Path('sp'), 'global', True, '/v.bin', '/lg.onnx')[1]
        self.assertEqual(lg[lg.index('--FeatureMatching.type') + 1], 'SIFT_LIGHTGLUE')
        self.assertEqual(lg[lg.index('--SiftMatching.lightglue_model_path') + 1], '/lg.onnx')
        self.assertIn('--SequentialMatching.loop_detection', lg)  # поиск петель остаётся
        self.assertNotIn('--SequentialMatching.loop_detection', without[1])
        self.assertEqual(without[2][1], 'mapper')
        self.assertIn('0', without[0])  # use_gpu 0

    def test_train_uses_all_frames(self):
        cmd = v.train_cmd(Path('d'), Path('r'), v.PRESETS['fast'])
        self.assertEqual(cmd[2], 'default')  # устойчивая стратегия по умолчанию
        self.assertNotIn('--strategy.cap-max', cmd)  # параметр есть только у MCMC
        self.assertEqual(cmd[cmd.index('--max_steps') + 1], '7000')
        self.assertEqual(cmd[cmd.index('--ply_steps') + 1], '7000')
        self.assertIn('--save_ply', cmd)
        mcmc = v.train_cmd(Path('d'), Path('r'), v.PRESETS['standard'], 'mcmc')
        self.assertEqual(mcmc[2], 'mcmc')
        self.assertEqual(mcmc[mcmc.index('--strategy.cap-max') + 1], '1500000')


class DryRunTest(unittest.TestCase):
    def test_dry_run_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = v.main(['kv.mp4', '--out', tmp, '--preset', 'fast', '--dry-run'])
            self.assertEqual(code, 0)
            report = json.loads((Path(tmp) / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'ok')
            log = out.getvalue()
            for step in ('ffmpeg', 'feature_extractor', 'global_mapper', 'simple_trainer.py', '-- default', '-90,0,0'):
                self.assertIn(step, log)

    def test_bad_video_report_has_tips(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig = v.check_video
            v.check_video = lambda i, *a: (_ for _ in ()).throw(v.BadVideo('Видео слишком короткое'))
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = v.main(['kv.mp4', '--out', tmp, '--dry-run'])
            finally:
                v.check_video = orig
            self.assertEqual(code, 2)
            report = json.loads((Path(tmp) / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'bad_video')
            self.assertTrue(report['tips'])


if __name__ == '__main__':
    unittest.main()


class AlignmentTest(unittest.TestCase):
    @staticmethod
    def rx(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return [[1, 0, 0], [0, c, -s], [0, s, c]]

    @staticmethod
    def ry(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return [[c, 0, s], [0, 1, 0], [-s, 0, c]]

    @staticmethod
    def rz(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return [[c, -s, 0], [s, c, 0], [0, 0, 1]]

    def close(self, a, b, places=6):
        for x, y in zip(sum(a, []) if isinstance(a[0], list) else a, sum(b, []) if isinstance(b[0], list) else b):
            self.assertAlmostEqual(x, y, places=places)

    def test_rotation_between(self):
        for a, b in [([0, 0, 1], [0, -1, 0]), ([0.1, -0.44, -0.9], [0, -1, 0]), ([0, 1, 0], [0, -1, 0])]:
            r = v.rotation_between(a, b)
            self.close(v.mat_vec(r, v._norm(a)), v._norm(b))
            self.close(v.mat_mul(r, [list(c) for c in zip(*r)]), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # ортогональна

    def test_euler_matches_splat_transform_order(self):
        # Порядок установлен опытом: -r a,b,c = Rz(c)·Ry(−b)·Rx(−a); проверяем обратную задачу.
        r = v.rotation_between([0.2, -0.5, -0.84], [0, -1, 0])
        a, b, c = v.euler_for_splat_transform(r)
        self.close(v.mat_mul(self.rz(c), v.mat_mul(self.ry(-b), self.rx(-a))), r)
        # Прежний фиксированный поворот: z вверх → −y файла.
        self.close(v.euler_for_splat_transform(v.rotation_between([0, 0, 1], [0, -1, 0])), (-90.0, 0.0, 0.0))

    def test_alignment_upright_camera(self):
        # Камера в мире gsplat с осью z вверх: смотрит вдоль +x, «вниз» камеры (y) = −z мира.
        cam = [[0, 0, 1, 2.0], [-1, 0, 0, 3.0], [0, -1, 0, 1.5]]
        r, pos, target = v.alignment([cam, cam])
        self.close(v.mat_vec(r, [0, 0, 1]), [0, -1, 0])      # верх мира → −y файла
        self.close(pos, [-2.0, 1.5, 3.0])                    # просмотрщик: высота камеры — по y
        self.close([t - p for t, p in zip(target, pos)], [-1, 0, 0])  # взгляд горизонтальный
        self.assertTrue(v.start_comment(pos, target).startswith('video2sog_start -2.00000 1.50000 3.00000'))

    def test_alignment_upside_down_scene(self):
        # Как на проходе по кухне: gsplat ошибся, верх камер смотрит в −z и наклонён.
        up = v._norm([0.0, -0.44, -0.9])
        y = [-c for c in up]
        x = v._norm(v._cross(y, [1, 0, 0]))
        z = v._cross(x, y)
        cam = [[x[i], y[i], z[i], 0.0] for i in range(3)]
        r, _, _ = v.alignment([cam])
        viewer_up = v.mat_vec(v.FILE_TO_VIEWER, v.mat_vec(r, up))
        self.close(viewer_up, [0, 1, 0])

    def test_capture_path(self):
        # Две камеры из примера выше, сдвинутые по x мира; кадры перепутаны — маршрут идёт по времени.
        cam = lambda x: [[0, 0, 1, x], [-1, 0, 0, 3.0], [0, -1, 0, 1.5]]
        r, _, _ = v.alignment([cam(2.0)])
        lines = v.path_comments(r, [('000003.jpg', cam(4.0)), ('000001.jpg', cam(2.0))], 0.5)
        self.assertEqual(lines, ['video2sog_path 0.25 -2.0000 1.5000 3.0000 -3.0000 1.5000 3.0000',
                                 'video2sog_path 1.25 -4.0000 1.5000 3.0000 -5.0000 1.5000 3.0000'])
        # Длинная съёмка — равномерная выборка, первый и последний кадр сохраняются.
        many = v.path_comments(r, [(f'{i + 1:06d}.jpg', cam(i)) for i in range(1000)], 0.1, max_poses=50)
        self.assertEqual(len(many), 50)
        self.assertTrue(many[0].startswith('video2sog_path 0.05 '))
        self.assertTrue(many[-1].startswith('video2sog_path 99.95 '))

    def test_ply_comment(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'a.ply', Path(tmp) / 'b.ply'
            src.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n\x00\x00\x80\x3f')
            v.ply_with_comment(src, dst, 'video2sog_start 1 2 3 4 5 6')
            data = dst.read_bytes()
            self.assertTrue(data.startswith(b'ply\nformat binary_little_endian 1.0\ncomment video2sog_start 1 2 3 4 5 6\nelement vertex 1'))
            self.assertTrue(data.endswith(b'\x00\x00\x80\x3f'))
            v.ply_with_comment(src, dst, ['a 1', 'b 2'])
            self.assertTrue(dst.read_bytes().startswith(b'ply\nformat binary_little_endian 1.0\ncomment a 1\ncomment b 2\nelement'))


class QualityTest(unittest.TestCase):
    def test_exposure_fix_on_by_default(self):
        cmd = v.train_cmd(Path('d'), Path('r'), v.PRESETS['fast'])
        self.assertEqual(cmd[cmd.index('--post_processing') + 1], 'bilateral_grid')
        self.assertIn('--bilateral_grid_fused', cmd)
        self.assertNotIn('--post_processing', v.train_cmd(Path('d'), Path('r'), v.PRESETS['fast'], exposure_fix=False))

    def test_deblur_tiles_cover_frame(self):
        import deblur
        for size in (300, 512, 900, 1600):
            starts = deblur.tiles(size)
            self.assertEqual(starts[0], 0)
            self.assertEqual(min(starts[-1] + deblur.TILE, size) if size > deblur.TILE else size, size)  # до края
            for a, b in zip(starts, starts[1:]):
                self.assertGreaterEqual(a + deblur.TILE - b, deblur.OVERLAP)  # куски перекрываются

    def dry_run_log(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = v.main(['kv.mp4', '--out', tmp, '--preset', 'fast', '--dry-run', *extra])
            self.assertEqual(code, 0)
            return out.getvalue()

    def test_deblur_and_floater_filter_on_by_default(self):
        log = self.dry_run_log()
        self.assertIn('deblur.py', log)
        self.assertLess(log.index('deblur.py'), log.index('feature_extractor'))  # до COLMAP
        self.assertIn(' -F 0.05,', log)
        self.assertIn('SIFT_LIGHTGLUE', self.dry_run_log('--matcher', 'lightglue'))
        log = self.dry_run_log('--no-deblur', '--no-floater-filter')
        self.assertNotIn('deblur.py', log)
        self.assertNotIn(' -F ', log)

    def test_frames_grow_with_duration(self):
        std, fast = v.PRESETS['standard'], v.PRESETS['fast']
        self.assertEqual(v.frames_for(30, std), 300)
        self.assertEqual(v.frames_for(8, std), 300)  # меньше пресета не берём
        self.assertEqual(v.frames_for(60, std), 600)
        self.assertEqual(v.frames_for(600, std), 900)  # не больше чем втрое
        self.assertEqual(v.frames_for(30, fast), 200)

    def test_eval_split_takes_sharp_frames_only(self):
        names = [f'{i:06d}.jpg' for i in range(1, 25)]
        sharp = set(names) - {'000009.jpg', '000010.jpg'}
        val, blurry = v.eval_split(names, sharp, every=8)
        self.assertEqual(val, ['000001.jpg', '000017.jpg'])  # 000009 — смазанный, в проверку не идёт
        self.assertEqual(blurry, ['000009.jpg', '000010.jpg'])

    def test_train_options(self):
        p = v.PRESETS['standard']
        plain = v.train_cmd(Path('d'), Path('r'), p)
        self.assertEqual(plain[1], v.TOOLS['trainer'])  # без выбора кадров — gsplat напрямую
        self.assertEqual(plain[plain.index('--eval_steps') + 1], '-1')
        opts = v.TrainOptions(pose_opt=True, depth_loss=True, antialiased=True, absgrad=True, sharp_only=True, eval=True)
        cmd = v.train_cmd(Path('d'), Path('r'), p, 'default', True, opts, Path('val.txt'), Path('blur.txt'))
        self.assertEqual(cmd[1], v.TOOLS['train'])
        self.assertEqual(cmd[cmd.index('--val-names') + 1], 'val.txt')
        self.assertEqual(cmd[cmd.index('--exclude-names') + 1], 'blur.txt')
        self.assertEqual(cmd[cmd.index('--') + 1], 'default')
        self.assertEqual(cmd[cmd.index('--eval_steps') + 1], str(p.steps))
        for flag in ('--use_color_correction_metric', '--pose_opt', '--depth_loss', '--antialiased', '--strategy.absgrad'):
            self.assertIn(flag, cmd)
        self.assertNotIn('--test_every', cmd)

    def test_train_wrapper_split(self):
        import train
        names = ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg']
        self.assertEqual(train.split_indices(names, 'train', {'a.jpg'}, {'c.jpg'}), [1, 3])
        self.assertEqual(train.split_indices(names, 'val', {'a.jpg'}, {'c.jpg'}), [0])

    def test_mono_depth_goes_through_wrapper(self):
        p = v.PRESETS['fast']
        cmd = v.train_cmd(Path('d'), Path('r'), p, opts=v.TrainOptions(mono_depth=True, depth_lambda=0.1))
        self.assertIn('--mono-depth', cmd)
        self.assertLess(cmd.index('--mono-depth'), cmd.index('--'))
        self.assertIn('--depth_loss', cmd)
        self.assertEqual(cmd[cmd.index('--depth_lambda') + 1], '0.1')
        # без глубины вес не передаётся, обёртка не нужна
        plain = v.train_cmd(Path('d'), Path('r'), p, opts=v.TrainOptions(depth_lambda=0.1))
        self.assertNotIn('--depth_lambda', plain)
        self.assertNotIn('--mono-depth', plain)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'нет numpy (он есть в образе; на машине тестов GitHub — нет)')
    def test_mono_depth_scale_and_samples(self):
        import numpy as np
        import train
        # кадр 400×200, карта глубины MoGe 100×50: левая половина 2 м, правая 4 м, угол недостоверен
        depth = np.full((50, 100), 2.0, np.float32)
        depth[:, 50:] = 4.0
        depth[:5, :5] = np.nan
        small = train.shrink(depth, max_side=50)
        self.assertEqual(small.shape, (25, 50))
        self.assertTrue(np.isnan(small[0, 0]))
        # точки COLMAP: в сцене всё вдвое дальше (свой масштаб), одна точка — выброс, одна — вне кадра
        pts = np.array([[50, 100], [100, 20], [300, 150], [350, 60], [120, 180], [390, 10], [1000, 10]], np.float32)
        mono = train.lookup(depth, pts, 400, 200)
        self.assertEqual(list(mono[:2]), [2.0, 2.0])
        self.assertEqual(mono[2], 4.0)
        self.assertTrue(np.isnan(mono[-1]))
        colmap = mono * 2
        colmap[4] = 100.0
        self.assertAlmostEqual(train.fit_scale(mono, colmap, min_points=3), 2.0)
        self.assertIsNone(train.fit_scale(mono[:2], colmap[:2], min_points=3))
        p, d = train.sample(depth, 500, 400, 200, np.random.default_rng(1))
        self.assertEqual(p.shape, (500, 2))
        self.assertTrue(np.isfinite(d).all())
        self.assertTrue(((p[:, 0] >= 0) & (p[:, 0] < 400) & (p[:, 1] >= 0) & (p[:, 1] < 200)).all())
        # точка берёт глубину своей половины кадра — выборка согласована с поиском
        np.testing.assert_array_equal(train.lookup(depth, p, 400, 200), d)

    def test_metrics_from_last_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats = Path(tmp) / 'stats'
            stats.mkdir()
            (stats / 'val_step6999.json').write_text('{"psnr": 20.0}')
            (stats / 'val_step29999.json').write_text('{"psnr": 24.123456, "cc_psnr": 25.5, "num_GS": 300000, "ellipse_time": 0.1}')
            self.assertEqual(v.read_metrics(Path(tmp)), {'psnr': 24.1235, 'cc_psnr': 25.5, 'num_GS': 300000})
            self.assertEqual(v.read_metrics(Path(tmp) / 'нет'), {})

    def test_dry_run_eval_uses_wrapper(self):
        log = self.dry_run_log('--eval', '--pose-opt')
        self.assertIn('train.py --trainer', log)
        self.assertIn('--exclude-names', log)  # обучение только на резких — по умолчанию
        self.assertIn('--pose_opt', log)

    def test_blurry_frames_dropped_only_when_many(self):
        # IMG_2994: 114 из 300 смазаны — убираем; Beaufort Park: 20 из 300 — учимся на всех
        self.assertEqual(v.drop_blurry_decision(300, 36, 114), (True, None))
        drop, note = v.drop_blurry_decision(300, 36, 20)
        self.assertFalse(drop)
        self.assertIn('7%', note)
        # смазаны почти все — резких для обучения не хватит
        drop, note = v.drop_blurry_decision(300, 36, 200)
        self.assertFalse(drop)
        self.assertIn('слишком мало', note)
        self.assertEqual(v.drop_blurry_decision(0, 0, 0), (False, None))
        # справка печатается (знак процента в тексте справки argparse надо удваивать)
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            v.main(['--help'])
        self.assertIn('25%', out.getvalue())

    def test_sharp_only_can_be_disabled(self):
        log = self.dry_run_log('--no-sharp-only', '--no-mono-depth')
        self.assertNotIn('train.py --trainer', log)
        self.assertNotIn('--exclude-names', log)

    def test_mono_depth_on_by_default(self):
        log = self.dry_run_log()
        self.assertIn('--mono-depth', log)
        self.assertIn('--depth_loss', log)
        self.assertNotIn('--depth_lambda', log)  # вес — как в gsplat (0.01): 0.1 «взрывал» сцену
        self.assertNotIn('--mono-depth', self.dry_run_log('--no-mono-depth'))

    def test_floater_filter_only_on_gpu(self):
        gpu = v.export_cmd(Path('in.ply'), Path('out.sog'), True, floater_voxel=0.048)
        self.assertEqual(gpu[gpu.index('-F') + 1], f'0.048,{v.FLOATER_OPACITY},{v.FLOATER_MIN_CONTRIBUTION}')
        self.assertLess(gpu.index('-F'), gpu.index('out.sog'))
        self.assertNotIn('-F', v.export_cmd(Path('in.ply'), Path('out.sog'), False, floater_voxel=0.048))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'нет numpy (он есть в образе; на машине тестов GitHub — нет)')
    def test_floater_voxel_scales_with_scene(self):
        import numpy as np
        rng = np.random.default_rng(1)
        pts = rng.uniform(0, 5, size=(20000, 3)).astype('<f4')
        pts[:50] = 1000  # редкие далёкие выбросы не должны раздувать размер
        extra = np.zeros((len(pts), 2), dtype='<f4')
        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / 'scene.ply'
            header = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
                      'property float x\nproperty float y\nproperty float z\n'
                      'property float opacity\nproperty float scale_0\nend_header\n') % len(pts)
            ply.write_bytes(header.encode() + np.hstack([pts, extra]).tobytes())
            voxel = v.floater_voxel(ply)
        self.assertAlmostEqual(voxel, 0.048, delta=0.002)  # 5 м × 96% / 100
