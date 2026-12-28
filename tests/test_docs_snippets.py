"""The Python snippets of the docs run as they are pasted: each one alone, in a
fresh session, and without a thin-wall warning unless a comment says `# warns`."""
import re
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

import voxelcad
import voxelcad._kernels as kernels
import voxelcad.environment as ENV
from voxelcad import Sphere
from voxelcad.mesh_repair import closure_report
from voxelcad.voxel_model import VoxelModel

ROOT = Path(__file__).resolve().parents[1]
PAGES = ['README.md'] + [f'docs/user/{name}.md' for name in (
    'boolean-operations', 'exporting', 'finishing', 'geometry-catalog',
    'getting-started', 'importing', 'manufacturing-checks',
    'performance-guide', 'transforms', 'troubleshooting', 'wall-bracket')]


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
    if '# warns' in code:
        with pytest.warns(voxelcad.ThinWallWarning):
            exec(code, names)
        return names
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


@pytest.mark.skipif(not kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_the_bracket_has_the_right_size(tmp_path, monkeypatch):
    """Against its volume by hand: rib, countersinks and slot are where the
    page says."""
    code, = [p.values[0] for p in _snippets() if 'bracket = ' in p.values[0]]
    _run(code, tmp_path, monkeypatch)
    mesh = pv.read(tmp_path / 'bracket.stl')
    np.testing.assert_allclose(mesh.bounds, (0, 40, 0, 25, 0, 30), atol=1e-3)
    hole = np.pi*(2.25**2*1.75 + (4.5**3 - 2.25**3)/3)
    slot = (np.pi*2.5**2 + 5*10)*4
    by_hand = 40*4*30 + 40*21*4 + 3*14**2/2 - 2*hole - slot
    assert mesh.volume == pytest.approx(by_hand, rel=0.002)
    assert closure_report(mesh)['watertight']


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_extrusions_have_the_right_size(tmp_path, monkeypatch):
    code, = [p.values[0] for p in _snippets() if 'def extrude' in p.values[0]]
    names = _run(code, tmp_path, monkeypatch)
    assert _volume(names['rib']) == pytest.approx(14*14/2*3, rel=0.02)
    square = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]])
    for inner in square/2 + 1, square[::-1]/2 + 1:
        assert names['extrude']([square, inner], 2).volume == pytest.approx(24)


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_the_table_of_turns():
    text = (ROOT / 'docs/user/transforms.md').read_text('utf-8')
    rows = re.findall(r'`rotate_(\w)\(90\)` \| \+(\w) to \+(\w) \| '
                      r'\+(\w) to -(\w)', text)
    assert len(rows) == 3
    for axis, *turns in rows:
        for start, end, sign in (*[(*turns[:2], 1)], *[(*turns[2:], -1)]):
            where = 5*np.eye(3)['xyz'.index(start)]
            ball = Sphere(1, voxel_size=0.5).translate(where)
            ball = getattr(ball, f'rotate_{axis}')(90)
            np.testing.assert_allclose(
                ball._own_box().mean(axis=0),
                sign*5*np.eye(3)['xyz'.index(end)], atol=1e-6)


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_every_page_of_the_user_guide_is_run():
    pages = {f'docs/user/{p.name}' for p in (ROOT / 'docs/user').glob('*.md')}
    assert pages == set(PAGES) - {'README.md'}


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_the_shape_of_the_extension_guide(monkeypatch):
    """The class it shows passes the tests it shows."""
    text = (ROOT / 'docs/developer/extension-guide.md').read_text('utf-8')
    blocks = re.findall(r'^```python\n(.*?)^```', text, re.M | re.S)
    torus = types.ModuleType('voxelcad.torus')
    exec(blocks[0], torus.__dict__)
    monkeypatch.setitem(sys.modules, 'voxelcad.torus', torus)
    names = {}
    exec(blocks[-1], names)
    for move in names['test_volume'].pytestmark[0].args[1]:
        names['test_volume'](move)
    names['test_half_of_it']()


def _without_code(page):
    return re.sub(r'^```.*?^```', '', page.read_text(encoding='utf-8'),
                  flags=re.M | re.S)


def _places(page):
    """What a link into a page can name: its headings, as GitHub writes them,
    and its <a id="...">."""
    text = _without_code(page)
    found = set(re.findall(r'<a id="([^"]+)">', text))
    for heading in re.findall(r'^#+ (.+)$', text, re.M):
        name = re.sub(r'[^\w\- ]', '', heading.strip().lower())
        found.add(name.replace(' ', '-'))
    return found


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
def test_links_lead_somewhere():
    """Pictures, pages and places in them; `*.png` in .gitignore swallows new
    pictures."""
    lost = []
    for page in [*ROOT.glob('*.md'), ROOT / 'examples/README.md',
                 *(ROOT / 'docs').rglob('*.md')]:
        for link in re.findall(r'\]\(([^)\s]+)\)', _without_code(page)):
            if '://' in link:
                continue
            name, _, place = link.partition('#')
            target = page.parent / name if name else page
            if not target.exists() or (
                    place and place not in _places(target)):
                lost.append(f'{page.relative_to(ROOT)}: {link}')
    assert not lost


@pytest.mark.skipif(not (ROOT / 'docs').exists(), reason="not a checkout")
@pytest.mark.parametrize('page, places', [
    ('performance-guide', [
        'resolution-selection', 'cython-acceleration', 'export-parameters',
        'memory-packed-storage', 'boolean-operation-speed',
        'transform-performance', 'large-model-tips', 'openmp-parallelism',
        'stl-export-pipeline', 'two-export-paths', 'cdt-distance-field']),
    ('getting-started', [
        'start-from-an-existing-part', 'export-to-stl', '3mf',
        'export-methods', 'a-closed-mesh-under-a-size-limit',
        'surface-texture', 'cdt-distance-field', 'resolution-and-memory']),
])
def test_old_links_still_lead_somewhere(page, places):
    """Headings that moved to another page left their name behind."""
    assert set(places) <= _places(ROOT / f'docs/user/{page}.md')
