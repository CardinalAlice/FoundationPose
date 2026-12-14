import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from test_library_pipeline import (
    BIN, CACHE_DIR, CODE_DIR, CPP_DIR, CUDA_LIB, SCENE_DIR, THIRD_PARTY_BUILD, TRT_LIB,
)


def _env():
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join([THIRD_PARTY_BUILD, TRT_LIB, CUDA_LIB, env.get('LD_LIBRARY_PATH', '')])
    return env


def _cmd(scene, num_frames):
    return [
        BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--scene', scene,
        '--num-frames', str(num_frames),
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
        '--no-save',
    ]


def test_no_save_does_not_create_outputs():
    out_dir = os.path.join(CPP_DIR, 'build', 'testdata', 'no_save_out')
    shutil.rmtree(out_dir, ignore_errors=True)
    result = subprocess.run(_cmd(SCENE_DIR, 2) + ['--out', out_dir], capture_output=True, text=True, env=_env())
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert not os.path.exists(out_dir)


def test_num_frames_zero_processes_all_frames():
    mini = tempfile.mkdtemp(prefix='mini_scene_', dir=os.path.join(CPP_DIR, 'build', 'testdata'))
    try:
        rgb_dir = os.path.join(mini, 'rgb')
        depth_dir = os.path.join(mini, 'depth')
        mask_dir = os.path.join(mini, 'masks')
        for d in (rgb_dir, depth_dir, mask_dir):
            os.makedirs(d)
        rgb_files = sorted(f for f in os.listdir(os.path.join(SCENE_DIR, 'rgb')) if f.endswith('.png'))[:3]
        for i, name in enumerate(rgb_files):
            os.symlink(os.path.join(SCENE_DIR, 'rgb', name), os.path.join(rgb_dir, name))
            os.symlink(os.path.join(SCENE_DIR, 'depth', name), os.path.join(depth_dir, name))
            if i == 0:
                os.symlink(os.path.join(SCENE_DIR, 'masks', name), os.path.join(mask_dir, name))
        os.symlink(os.path.join(SCENE_DIR, 'cam_K.txt'), os.path.join(mini, 'cam_K.txt'))

        result = subprocess.run(_cmd(mini, 0), capture_output=True, text=True, env=_env())
        assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
        frames = [int(line.split('frame=')[1].split()[0]) for line in result.stdout.splitlines() if 'frame=' in line]
        assert frames == [0, 1, 2]
    finally:
        shutil.rmtree(mini, ignore_errors=True)
