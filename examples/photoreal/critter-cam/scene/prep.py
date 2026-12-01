"""Prepare scans, textures, foliage atlases and the sky for the tree climb."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import glbx

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parents[1] / 'generated'
LIB = HERE.parent / 'assets'
TEX = HERE / 'tex'

# name: (library path, extract kwargs). Sizes in metres along size_axis.
SCANS = {
    'log': ('forest-floor/sf-mossy-forest-log-photogrammetry-scan-airsicklowlander/mossy_forest_log_-_photogrammetry_scan.glb', dict(maxtex=4096)),
    'acorn': ('forest-floor/sf-red-oak-acorn-disc3d/red_oak_acorn.glb', dict(rot=[('x', 90)], size=0.024)),
    'acorns': ('forest-floor/sf-acorns-3d-scan-arkify/acorns_3d_scan.glb', dict(size=0.05)),
    'cone': ('forest-floor/sf-pine-cone-2-disc3d/pine_cone_2.glb', dict(size=0.07)),
    'mcone': ('forest-floor/sf-old-mossy-pine-cone-david-antalek/old_mossy_pine_cone.glb', dict(rot=[('x', 80)], size=0.085)),
    'mush': ('forest-floor/sf-bunch-of-mushrooms-3dhdscan/bunch_of_mushrooms.glb', dict(size=0.32, size_axis='xz')),
    'gymno': ('forest-floor/sf-gymnopilus-junonius-daicha2021/gymnopilus_junonius.glb', dict(size=0.22, size_axis='xz')),
    'bolete': ('forest-floor/sf-pseudoaustroboletus-valens-daicha2021/7d41d8f334f144dda0ff784478ab0903.glb', dict(size=0.20, size_axis='xz')),
    'applemoss': ('forest-floor/sf-cc0-apple-moss-bartramia-pomiformis-ffishasia-and-florazia/cc0__apple_moss_bartramia_pomiformis.glb', dict(skip_mats=(0,))),
    'rosemoss': ('forest-floor/sf-cc0-rose-moss-rhodobryum-giganteum-ffishasia-and-florazia/cc0__rose_moss_rhodobryum_giganteum.glb', dict(skip_mats=(0,))),
    'mossclump': ('forest-floor/sf-moss-clump-3d-scan-arkify/moss_clump_3d_scan.glb', dict(size=0.30)),
    'stump_n': ('forest-floor/sf-mossy-tree-stump-nedo/mossy_tree_stump.glb', dict(size=0.9, size_axis='xz')),
    'stone1': ('rocks/sf-mossy-stone-01-scan-mid-poly-martinwaters/mossy_stone_01__scan__mid_poly.glb', dict(size=0.5)),
    'stone2': ('rocks/sf-mossy-wet-stone-1-3dhdscan/mossy_wet_stone_1.glb', dict(size=0.45)),
    'fern': ('plants/fern_02/fern_02_4k.gltf', dict()),
    'pineroots': ('plants/pine_roots/pine_roots_4k.gltf', dict()),
    'twigs': ('plants/dry_branches_medium_01/dry_branches_medium_01_4k.gltf', dict()),
    'deadtrunk': ('plants/dead_tree_trunk/dead_tree_trunk_4k.gltf', dict()),
    'deadtrunk2': ('trees/dead_tree_trunk_02/dead_tree_trunk_02_4k.gltf', dict()),
    'pstump1': ('trees/tree_stump_01/tree_stump_01_4k.gltf', dict()),
    'pstump2': ('trees/tree_stump_02/tree_stump_02_4k.gltf', dict()),
    'rockmoss1': ('rocks/rock_moss_set_01/rock_moss_set_01_4k.gltf', dict()),
    'sapling': ('trees/fir_sapling/fir_sapling_4k.gltf', dict()),
}

# texture sets: name -> (folder, {role: filename}), output 2k unless listed in BIG
TEXSETS = {
    'gnd': ('material/forest_leaves_04', {'col': 'forest_leaves_04_diff_4k.jpg', 'nrm': 'forest_leaves_04_nor_gl_4k.jpg', 'rough': 'forest_leaves_04_rough_4k.jpg', 'disp': 'forest_leaves_04_disp_4k.png'}),
    'bark1': ('material/bark_brown_02', {'col': 'bark_brown_02_diff_4k.jpg', 'nrm': 'bark_brown_02_nor_gl_4k.jpg', 'rough': 'bark_brown_02_rough_4k.jpg'}),
    'hero': ('material/jolcham_oak_bark_01', {'col': 'jolcham_oak_bark_01_diff_4k.jpg', 'nrm': 'jolcham_oak_bark_01_nor_gl_4k.jpg', 'rough': 'jolcham_oak_bark_01_rough_4k.jpg', 'disp': 'jolcham_oak_bark_01_disp_4k.png'}),
    'bark5': ('material/bark_brown_01', {'col': 'bark_brown_01_diff_4k.jpg', 'nrm': 'bark_brown_01_nor_gl_4k.jpg', 'rough': 'bark_brown_01_rough_4k.jpg'}),
}
BIG = {'gnd', 'hero'}

LEAFSETS = [6, 7, 8, 11, 12, 15, 27, 28, 30, 16, 24]   # last two are green


def save(src, dst, size, mode=None):
    im = Image.open(src)
    if im.mode in ('I;16', 'I', 'I;16B'):
        a = np.asarray(im, np.float32); a = a / max(a.max(), 1); im = Image.fromarray((a * 255).astype(np.uint8))
    im = im.convert(mode or ('L' if im.mode in ('L', 'I;16') else 'RGB'))
    if max(im.size) > size:
        im = im.resize((size, size * im.size[1] // im.size[0]), Image.LANCZOS)
    im.save(dst, quality=92)


def components(mask):
    """4-connected labels of a boolean array (small arrays): returns list of (y0,y1,x0,x1,area)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    ys, xs = np.nonzero(mask)
    cur = 0
    for y, x in zip(ys, xs):
        if lab[y, x]:
            continue
        cur += 1
        st = [(y, x)]; lab[y, x] = cur
        y0 = y1 = y; x0 = x1 = x; area = 0
        while st:
            cy, cx = st.pop(); area += 1
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur; st.append((ny, nx))
        out.append((y0, y1, x0, x1, area))
    return out


def leaves():
    res = []
    for n in LEAFSETS:
        d = LIB / f'material/acg-leafset{n:03d}'
        pre = f'LeafSet{n:03d}_4K-JPG'
        name = f'ls{n:03d}'
        for role, suf, mode in (('col', 'Color', 'RGB'), ('nrm', 'NormalGL', 'RGB'), ('rough', 'Roughness', 'L'), ('op', 'Opacity', 'L')):
            save(d / f'{pre}_{suf}.jpg', TEX / f'{name}_{role}.jpg' if role != 'op' else TEX / f'{name}_op.png', 2048, mode)
        op = Image.open(d / f'{pre}_Opacity.jpg').convert('L').resize((512, 512), Image.BILINEAR)
        m = np.asarray(op) > 128
        comps = [c for c in components(m) if c[4] > 400]
        rects = []
        for y0, y1, x0, x1, a in comps:
            pad = 3
            u0, u1 = max(x0 - pad, 0) / 512, min(x1 + 1 + pad, 512) / 512
            v0, v1 = max(y0 - pad, 0) / 512, min(y1 + 1 + pad, 512) / 512
            rects.append([u0, v0, u1, v1, a / ((x1 - x0 + 1) * (y1 - y0 + 1))])
        res.append({'set': name, 'green': n in (16, 24), 'rects': rects})
        print(name, len(rects), 'leaves')
    (HERE / 'geo').mkdir(exist_ok=True)
    (HERE / 'geo/leaves.json').write_text(json.dumps(res, indent=1))


FOLIAGE = [2, 3]


def foliage():
    res = []
    for n in FOLIAGE:
        d = LIB / f'material/acg-foliage{n:03d}'
        pre = f'Foliage{n:03d}_4K-JPG'
        name = f'fo{n:03d}'
        for role, suf, mode in (('col', 'Color', 'RGB'), ('nrm', 'NormalGL', 'RGB'), ('rough', 'Roughness', 'L'), ('op', 'Opacity', 'L')):
            save(d / f'{pre}_{suf}.jpg', TEX / f'{name}_{role}.jpg' if role != 'op' else TEX / f'{name}_op.png', 2048, mode)
        op = Image.open(d / f'{pre}_Opacity.jpg').convert('L').resize((512, 512), Image.BILINEAR)
        m = np.asarray(op) > 100
        rects = []
        for y0, y1, x0, x1, a in components(m):
            if a < 150 or (y1 - y0) < 60: continue
            rects.append([max(x0 - 2, 0) / 512, max(y0 - 2, 0) / 512, min(x1 + 3, 512) / 512, min(y1 + 3, 512) / 512, a])
        res.append({'set': name, 'rects': rects})
        print(name, len(rects), 'stalks')
    (HERE / 'geo/foliage.json').write_text(json.dumps(res, indent=1))


def scans():
    for k, (p, kw) in SCANS.items():
        o = glbx.extract(LIB / p, k, **kw)
        print(k, [round(x, 3) for x in o['size']], [(q['part'], q['tris']) for q in o['parts']])
    # fern alpha (JPG diffuse; Poly Haven ships the cut-out separately)
    save(LIB / 'plants/fern_02/textures/fern_02_alpha_4k.png', TEX / 'fern_m0_alpha.png', 2048, 'L')
    m = json.loads((HERE / 'geo/fern.json').read_text()); m['parts'][0]['tex']['alpha'] = 'tex/fern_m0_alpha.png'
    (HERE / 'geo/fern.json').write_text(json.dumps(m, indent=1))


def brighten_log():
    # the log scan's colour map has heavy baked shading (mean 0.18); lift it so it reads as wood and moss under our light
    im = np.asarray(Image.open(TEX / 'log_m0_col.jpg').convert('RGB'), np.float32) / 255
    lin = im ** 2.2
    lin = lin * 3.2 / (1 + lin * 2.4)        # lift the shaded darks, keep lichen highlights from going white
    g = lin.mean(-1, keepdims=True); lin = g + (lin - g) * 1.25
    Image.fromarray((np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(TEX / 'log_m0_colb.jpg', quality=92)


def trim_gymno():
    # the Gymnopilus scan carries a teal moss mound under the mushrooms; drop triangles whose texel is teal
    man = json.loads((HERE / 'geo/gymno.json').read_text()); p = man['parts'][0]; q = p['part']
    col = np.asarray(Image.open(HERE / p['tex']['col']).convert('RGB'), np.float32) / 255
    H, W_, _ = col.shape
    uv = np.fromfile(HERE / f'geo/{q}_uv.bin', np.float32).reshape(-1, 2)
    idx = np.fromfile(HERE / f'geo/{q}_idx.bin', np.uint32).reshape(-1, 3)
    c = uv[idx].mean(1)
    rgb = col[(np.clip(c[:, 1] % 1, 0, 0.9999) * H).astype(int), (np.clip(c[:, 0] % 1, 0, 0.9999) * W_).astype(int)]
    drop = (rgb[:, 1] > rgb[:, 0] * 0.97) & (rgb[:, 2] > rgb[:, 0] * 0.75)
    idx[~drop].tofile(HERE / f'geo/{q}_idx.bin'); p['tris'] = int((~drop).sum())
    (HERE / 'geo/gymno.json').write_text(json.dumps(man, indent=1))


def sky():
    # Background dome: the HDRI with its sun capped (our own sun light replaces it), sharp above ~20 deg so the
    # canopy branches stay, blurred towards the horizon where its trunks read as giants at squirrel height.
    import hdr
    a = np.minimum(hdr.read_hdr(LIB / 'hdri/autumn_forest_04/autumn_forest_04_4k.hdr'), 4.0)
    def rs(x, w, h, f): return np.stack([np.asarray(Image.fromarray(x[..., c]).resize((w, h), f)) for c in range(3)], -1)
    sharp = rs(a, 2048, 1024, Image.BOX)
    soft = np.maximum(rs(rs(a, 128, 64, Image.BOX), 2048, 1024, Image.BICUBIC), 0)
    el = (0.5 - (np.arange(1024) + 0.5) / 1024) * 180
    w = np.clip((el - 12) / 22, 0, 1)[:, None, None]
    hdr.write_hdr(HERE / 'env/af4_sky.hdr', soft * (1 - w) + sharp * w)


def bark_dark():
    # darker, rougher copy of the oak bark for the forest trunks (std/openpbr has no colour factor)
    a = np.asarray(Image.open(TEX / 'hero_col.jpg').convert('RGB'), np.float32) / 255
    lin = a ** 2.2; g = lin.mean(-1, keepdims=True); lin = np.clip((g + (lin - g) * 1.15) * 0.55, 0, 1) ** 1.15
    Image.fromarray((np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).resize((2048, 2048), Image.LANCZOS).save(TEX / 'barkd_col.jpg', quality=92)
    r = np.asarray(Image.open(TEX / 'hero_rough.jpg').convert('L'), np.float32) / 255
    Image.fromarray((np.clip(r * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)).resize((2048, 2048)).save(TEX / 'barkd_rough.jpg', quality=92)
    Image.open(TEX / 'hero_nrm.jpg').resize((2048, 2048), Image.LANCZOS).save(TEX / 'barkd_nrm.jpg', quality=92)


def ground_far():
    # far ground: the forest-floor colour map darkened and given more colour so mip-filtered distance reads as litter
    a = np.asarray(Image.open(TEX / 'gnd_col.jpg').convert('RGB'), np.float32) / 255
    lin = a ** 2.2; g = lin.mean(-1, keepdims=True); lin = np.clip((g + (lin - g) * 1.35) * 0.55, 0, 1)
    Image.fromarray((lin ** (1 / 2.2) * 255).astype(np.uint8)).save(TEX / 'gndfar_col.jpg', quality=92)


def texsets():
    for k, (folder, roles) in TEXSETS.items():
        for role, f in roles.items():
            ext = 'png' if role == 'disp' else 'jpg'
            save(LIB / folder / f, TEX / f'{k}_{role}.{ext}', 4096 if k in BIG else 2048, 'L' if role in ('rough', 'disp') else 'RGB')
        print(k)


if __name__ == '__main__':
    TEX.mkdir(parents=True, exist_ok=True)
    (HERE / 'env').mkdir(exist_ok=True)
    scans()
    brighten_log()
    trim_gymno()
    texsets()
    bark_dark()
    ground_far()
    leaves()
    foliage()
    sky()
