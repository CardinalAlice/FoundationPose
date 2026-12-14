import os
import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
CPP_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PIPELINE_BIN = os.path.join(CPP_DIR, 'build', 'fp_pipeline')
DEMO_BIN = os.path.join(CPP_DIR, 'build', 'fp_realtime_demo')
RECOVERY_TEST_BIN = os.path.join(CPP_DIR, 'build', 'track_recovery_test')
THIRD_PARTY_BUILD = os.path.join(CPP_DIR, 'third_party', 'build')
TRT_LIB = '/home/pswaction/TensorRT-10.10.0.31/lib'
CUDA_LIB = '/usr/local/cuda-12.6/lib64'
SCENE_DIR = os.path.join(CODE_DIR, 'demo_data', 'mustard0')
CACHE_DIR = os.path.join(CPP_DIR, 'build', 'engine_cache')
DATA_DIR = os.path.join(CPP_DIR, 'build', 'testdata')


def _env():
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(
        [THIRD_PARTY_BUILD, TRT_LIB, CUDA_LIB, env.get('LD_LIBRARY_PATH', '')]
    )
    return env


def _run_selftest():
    cmd = [
        PIPELINE_BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--scene', SCENE_DIR,
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
        '--recovery-selftest',
    ]
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=900)


def test_recovery_selftest():
    result = _run_selftest()
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert 'fit_separation=OK' in result.stdout, result.stdout
    assert 'set_pose=OK' in result.stdout, result.stdout
    assert 'set_pose_roundtrip_rot=' in result.stdout, result.stdout
    assert 'set_pose_invalid null=1 nan=1 bad_rot=1' in result.stdout, result.stdout
    assert 'recovery_selftest=PASS' in result.stdout, result.stdout


def test_state_machine_and_prompts():
    result = subprocess.run([RECOVERY_TEST_BIN], capture_output=True, text=True,
                            env=_env(), timeout=120)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert 'track_recovery_test=PASS' in result.stdout, result.stdout


def _make_replay_dir(name, num_frames, blank_range=None):
    out = os.path.join(DATA_DIR, name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'rgb'))
    os.makedirs(os.path.join(out, 'depth'))
    names = sorted(os.listdir(os.path.join(SCENE_DIR, 'rgb')))[:num_frames]
    for name_ in names:
        shutil.copy2(os.path.join(SCENE_DIR, 'rgb', name_), os.path.join(out, 'rgb', name_))
        shutil.copy2(os.path.join(SCENE_DIR, 'depth', name_), os.path.join(out, 'depth', name_))
    shutil.copy2(os.path.join(SCENE_DIR, 'cam_K.txt'), os.path.join(out, 'cam_K.txt'))
    if blank_range:
        for i in range(blank_range[0], blank_range[1] + 1):
            name_ = names[i]
            rgb = cv2.imread(os.path.join(out, 'rgb', name_), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(out, 'rgb', name_), np.zeros_like(rgb))
            depth = cv2.imread(os.path.join(out, 'depth', name_), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(os.path.join(out, 'depth', name_), np.zeros_like(depth))
    return out


def _mask_box():
    names = sorted(os.listdir(os.path.join(SCENE_DIR, 'rgb')))
    mask = cv2.imread(os.path.join(SCENE_DIR, 'masks', names[0]), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0
    return f'{xs.min()},{ys.min()},{xs.max()},{ys.max()}'


def _run_demo(scene, extra=None):
    cmd = [
        DEMO_BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
        '--replay', scene,
        '--headless',
        '--box', _mask_box(),
    ]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=900)


def test_replay_smoke():
    scene = _make_replay_dir('recovery_smoke', 5)
    result = _run_demo(scene)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    lines = [line for line in result.stdout.splitlines() if line.startswith('replay ')]
    assert len(lines) == 5, result.stdout

    one = _run_demo(scene, ['--num-frames', '1'])
    assert one.returncode == 0, f'stdout:\n{one.stdout}\nstderr:\n{one.stderr}'
    frames1, _ = _parse_replay(one.stdout)
    assert set(frames1) == {0}, one.stdout


def _parse_replay(stdout):
    frames = {}
    events = []
    for line in stdout.splitlines():
        if line.startswith('replay '):
            m = re.match(r'replay frame=(\d+) health=(\w+) fit=([-\d.]+) pose=(.*)', line)
            assert m, line
            frames[int(m.group(1))] = {
                'health': m.group(2),
                'fit': float(m.group(3)),
                'pose': [float(v) for v in m.group(4).split()],
            }
        elif line.startswith('recovery '):
            events.append(dict(tok.split('=', 1) for tok in line.split()[1:]))
    return frames, events


def _pose_metrics(a, b):
    ra = np.array(a[:9], dtype=np.float64).reshape(3, 3)
    rb = np.array(b[:9], dtype=np.float64).reshape(3, 3)
    ta = np.array(a[9:], dtype=np.float64)
    tb = np.array(b[9:], dtype=np.float64)
    dt = np.linalg.norm(ta - tb) * 1000.0
    r = ra @ rb.T
    dr = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    return dt, dr


def test_short_occlusion_recovers():
    baseline_dir = _make_replay_dir('recovery_baseline', 30)
    occluded_dir = _make_replay_dir('recovery_occluded', 30, (10, 14))
    baseline = _run_demo(baseline_dir)
    occluded = _run_demo(occluded_dir)
    assert baseline.returncode == 0, baseline.stderr
    assert occluded.returncode == 0, occluded.stderr

    frames_b, _ = _parse_replay(baseline.stdout)
    frames_o, events = _parse_replay(occluded.stdout)
    assert frames_b and frames_o

    lost = [e for e in events if e['event'] == 'lost']
    recovered = [e for e in events if e['event'] == 'recovered']
    assert lost, occluded.stdout
    assert int(lost[0]['frame']) <= 13, occluded.stdout
    assert recovered, occluded.stdout
    assert 15 <= int(recovered[0]['frame']) <= 25, occluded.stdout

    last = max(frames_b)
    dt, dr = _pose_metrics(frames_o[last]['pose'], frames_b[last]['pose'])
    print(f'final pose diff: dt={dt:.2f} mm dr={dr:.2f} deg')
    assert dt <= 5.0
    assert dr <= 2.0


def test_long_occlusion_falls_back():
    scene = _make_replay_dir('recovery_long_occlusion', 50, (10, 49))
    result = _run_demo(scene, [
        '--reacquire-delay-frames', '5',
        '--reacquire-period-frames', '10',
        '--lost-timeout-frames', '20',
    ])
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    _, events = _parse_replay(result.stdout)
    names = [event['event'] for event in events]
    assert 'global_attempt' in names, result.stdout
    assert 'fallback_manual' in names, result.stdout
    assert 'recovered' not in names, result.stdout
    assert 'global_accepted' not in names, result.stdout
