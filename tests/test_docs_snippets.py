"""The Python snippets of the docs run as they are pasted: each one alone, in a
fresh session, and without a thin-wall warning."""
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import voxelcad
import voxelcad._kernels as kernels
import voxelcad.environment as ENV
from voxelcad.voxel_model import VoxelModel

ROOT = Path(__file__).resolve().parents[1]
PAGES = ['README.md'] + [f'docs/user/{name}.md' for name in (
    'boolean-operations', 'geometry-catalog', 'performance-guide',
    'transforms', 'troubleshooting')]


def _snippets():
    for page in PAGES:
        path = ROOT / page
        text = path.read_text(encoding='utf-8') if path.exists() else ''
        for match in re.finditer(r'^```python\n(.*?)^```', text, re.M | re.S):
            if re.match(r'[A-Z]\w+\(', match.group(1)):
                continue            # a signature in the catalog
            line = text[:match.start()].count('\n') + 1
            yield pytest.param(match.group(1), id=f'{path.name}:{line}')


def _run(code, tmp_path, monkeypatch):
    # The defaults a new session has; snippets may change them
    monkeypatch.setattr(ENV, 'use_cython', kernels.CYTHON_AVAILABLE)
    monkeypatch.setattr(ENV, 'voxel_size', 0.01)
    monkeypatch.setattr(VoxelModel, 'plot', lambda self, **kw: None)
    monkeypatch.chdir(tmp_path)
    names = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', voxelcad.ThinWallWarning)
        warnings.simplefilter('error', voxelcad.ClosedGapWarning)
        exec(code, names)
    return names


@pytest.mark.skipif(not kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.parametrize('code', _snippets())
def test_snippet_runs_alone(code, tmp_path, monkeypatch):
    _run(code, tmp_path, monkeypatch)


def _volume(model):
    model.render_volume()
    return (np.unpackbits(model.voxel_data).sum()
            * np.prod(model.grid.voxel_size_vector))


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_mold_keeps_the_block_around_the_cavity(tmp_path, monkeypatch):
    """`block & ~ball` kept only the box around the ball."""
    code, = [p.values[0] for p in _snippets() if 'mold = ' in p.values[0]]
    mold = _run(code, tmp_path, monkeypatch)['mold']
    half_ball = 2 / 3 * np.pi * 3 ** 3
    assert _volume(mold) == pytest.approx(8 ** 3 - half_ball, rel=0.01)


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_links_lead_somewhere():
    """Pictures and pages; `*.png` in .gitignore swallows new pictures."""
    lost = []
    for page in [ROOT / 'README.md', *(ROOT / 'docs').rglob('*.md')]:
        text = re.sub(r'^```.*?^```', '', page.read_text(encoding='utf-8'),
                      flags=re.M | re.S)
        for link in re.findall(r'\]\(([^)#\s]+)', text):
            if '://' not in link and not (page.parent / link).exists():
                lost.append(f'{page.relative_to(ROOT)}: {link}')
    assert not lost
