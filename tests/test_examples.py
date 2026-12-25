"""Every example runs, with coarser voxels, and writes and shows its part."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import voxelcad._kernels as kernels

FOLDER = Path(__file__).resolve().parents[1] / 'examples'

# What to make coarser in each, and how many files it writes and pictures it
# shows
EXAMPLES = {
    'cast_porous_electrode.py': ({r'^VOXEL = 0\.1 ': 'VOXEL = 0.2 '}, 1, 0),
    'cdt_distance_field_demo.ipynb': (
        {r'voxel_size=0\.05\b': 'voxel_size=0.1', '64, 128, 256': '32'}, 0, 7),
    'gyroid_electrode_support_plug_conn.py': ({'^RES = 1024$': 'RES = 200'}, 1, 1),
    'gyroid_mold.py': ({'6 / 64': '6 / 40'}, 1, 1),
    'gyroid_sponge.py': ({'^RES = 1024$': 'RES = 200'}, 1, 1),
    'gyroid_sponge_disks.py': ({'^RES = 512$': 'RES = 150'}, 1, 1),
    'hello_gyroid_sphere.py': ({r'voxel_size = 0\.025': 'voxel_size = 0.08'}, 2, 2),
    'hello_gyroid_sphere_spectral.ipynb': (
        {'^RES = 128': 'RES = 40', '64, 128, 200': '32',
         '^HIGH_RES    = 400': 'HIGH_RES = 80'}, 0, 10),
    'ice_cream_cone_demo.ipynb': (
        {r'voxel_size = 0\.15': 'voxel_size = 0.3', '32, 64, 128, 256': '32'},
        0, 3),
    'multi_union_test.py': ({}, 1, 1),
    'spectral_analysis_demo.py': ({'64, 128, 200': '32'}, 0, 0),
    'transforms_demo.py': ({r'voxel_size = 0\.1': 'voxel_size = 0.3'}, 1, 1),
}

RUN = """
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot
import pyvista
shown = []
pyvista.OFF_SCREEN = True
pyvista.Plotter.show = lambda self, *args, **kwargs: (
    shown.append(len(self.actors)), self.close())
matplotlib.pyplot.show = lambda: shown.append(1)
exec(compile(sys.stdin.read(), sys.argv[1], 'exec'), {'__name__': '__main__'})
print('SHOWN', len(shown), min(shown, default=1) > 0)
"""


def _code(name):
    text = (FOLDER / name).read_text(encoding='utf-8')
    if name.endswith('.ipynb'):
        cells = [''.join(cell['source']) for cell in json.loads(text)['cells']
                 if cell['cell_type'] == 'code']
        text = re.sub(r'^%.*$', '', '\n'.join(cells), flags=re.M)
    return text


@pytest.mark.skipif(not kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.skipif(not FOLDER.exists(), reason="not a checkout")
@pytest.mark.parametrize('name', EXAMPLES)
def test_example_runs(name, tmp_path):
    coarser, files, pictures = EXAMPLES[name]
    code = _code(name)
    for old, new in coarser.items():
        code, found = re.subn(old, new, code, flags=re.M)
        assert found, f'{old} is not in {name}'
    paths = os.pathsep.join(path for path in sys.path if path)
    run = subprocess.run([sys.executable, '-c', RUN, name], input=code,
                         cwd=tmp_path, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=paths))
    assert run.returncode == 0, run.stderr[-2000:]
    assert f'SHOWN {pictures} True' in run.stdout
    written = list(tmp_path.glob('*.stl'))
    assert len(written) == files
    assert all(path.stat().st_size > 1000 for path in written)


@pytest.mark.skipif(not FOLDER.exists(), reason="not a checkout")
def test_no_example_is_left_out():
    assert set(EXAMPLES) == {path.name for path in FOLDER.iterdir()
                             if path.suffix in ('.py', '.ipynb')}
