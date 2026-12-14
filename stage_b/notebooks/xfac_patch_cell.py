# ===== PATCH CELL: run after cell 2 (downloads), then re-run cells 3 onward =====
import yaml
from collections import Counter
from PIL import Image

# --- diagnostics: what did we actually download?
yA = list(A_RAW.rglob('data.yaml'))
print('Site A data.yaml:', yA)
if yA:
    print('Site A classes:', yaml.safe_load(open(yA[0]))['names'])
    labs = list(yA[0].parent.rglob('labels/*.txt'))
    toks = Counter(len(l.split()) for f in labs[:200] for l in f.read_text().splitlines() if l.strip())
    print('Site A label files:', len(labs), '| tokens per line (5 = box, >5 = polygon):', dict(toks.most_common(5)))
print('Site B annotation files:', [str(p) for p in B_RAW.rglob('*.json')][:10])
imgsB = [p for p in B_RAW.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
print('Site B image files found:', len(imgsB), [str(p) for p in imgsB[:3]])

def line_to_box(tokens):
    """YOLO box (cls xc yc w h) or YOLO polygon (cls x1 y1 x2 y2 ...) -> (xc, yc, w, h)."""
    v = list(map(float, tokens))
    if len(v) == 4: return v
    xs, ys = v[0::2], v[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

def build_siteA():
    yml = yA[0]; names = yaml.safe_load(open(yml))['names']
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    dst = W/'siteA'; shutil.rmtree(dst, ignore_errors=True); (dst/'images').mkdir(parents=True); (dst/'labels').mkdir()
    n_img = n_obj = n_drop = 0; per = {}; unmapped = Counter()
    for lab in yml.parent.rglob('labels/*.txt'):
        imgs = [p for p in (lab.parent.parent/'images').glob(glob.escape(lab.stem) + '.*')]
        if not imgs: continue
        out = []
        for line in lab.read_text().splitlines():
            t = line.split()
            if len(t) < 5: continue
            src = norm(names[int(t[0])])
            if src in MAP_A:
                xc, yc, bw, bh = line_to_box(t[1:])
                tgt = MAP_A[src]; per[tgt] = per.get(tgt, 0) + 1; n_obj += 1
                out.append(f"{NAMES.index(tgt)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            else:
                n_drop += 1; unmapped[src] += 1
        name = f"{lab.parent.parent.name}_{imgs[0].name}"
        shutil.copy(imgs[0], dst/'images'/name); (dst/'labels'/(Path(name).stem + '.txt')).write_text('\n'.join(out)); n_img += 1
    print('Site A unmapped source classes:', dict(unmapped))
    return dst, dict(images=n_img, objects_kept=n_obj, objects_removed=n_drop, per_class=per, source_classes=names)

def build_siteB():
    by_stem = {}
    for p in imgsB: by_stem.setdefault(p.stem.lower(), p)
    anns = [p for p in B_RAW.rglob('*.json') if 'annotation' in p.name.lower() or 'coco' in str(p).lower()]
    dst = W/'siteB'; shutil.rmtree(dst, ignore_errors=True); (dst/'images').mkdir(parents=True); (dst/'labels').mkdir()
    n_img = n_obj = n_drop = 0; per = {}; seen = set(); cats_all = set(); missing = 0
    for aj in anns:
        try:
            d = json.load(open(aj))
        except Exception:
            continue
        if not all(k in d for k in ('images', 'annotations', 'categories')): continue
        cats = {c['id']: norm(c['name']) for c in d['categories']}; cats_all |= set(cats.values())
        byimg = {}
        for a in d['annotations']: byimg.setdefault(a['image_id'], []).append(a)
        for im in d['images']:
            stem = Path(im['file_name']).stem.lower()
            if stem in seen: continue
            src_img = by_stem.get(stem)
            if src_img is None: missing += 1; continue
            seen.add(stem)
            W0, H0 = im.get('width'), im.get('height')          # boxes are in COCO image coordinates
            if not W0 or not H0: W0, H0 = Image.open(src_img).size
            out = []
            for a in byimg.get(im['id'], []):
                src = cats.get(a['category_id'], '')
                if src not in MAP_B: n_drop += 1; continue
                x, y, bw, bh = a['bbox']
                if bw < 2 or bh < 2: continue
                tgt = MAP_B[src]; per[tgt] = per.get(tgt, 0) + 1; n_obj += 1
                out.append(f"{NAMES.index(tgt)} {(x + bw/2)/W0:.6f} {(y + bh/2)/H0:.6f} {bw/W0:.6f} {bh/H0:.6f}")
            shutil.copy(src_img, dst/'images'/(stem + src_img.suffix.lower()))
            (dst/'labels'/(stem + '.txt')).write_text('\n'.join(out)); n_img += 1
    print('Site B: annotated images without a matching image file:', missing)
    return dst, dict(images=n_img, objects_kept=n_obj, objects_removed=n_drop, per_class=per, source_classes=sorted(cats_all))

dA, infoA = build_siteA(); print('Site A', infoA)
dB, infoB = build_siteB(); print('Site B', infoB)
sets = {}
SHARED_A = sorted(infoA['per_class']); cA, nA = build_codd_restricted(set(SHARED_A))
candidates = [('siteA', dA), ('codd_ref_A', cA)]
if infoB['images'] > 0:
    SHARED_B = sorted(infoB['per_class']); cB, nB = build_codd_restricted(set(SHARED_B))
    candidates += [('siteB', dB), ('codd_ref_B', cB)]
else:
    SHARED_B, nB = [], 0
    print('WARNING: Site B has no usable images; it is skipped. Inspect the diagnostics printed above.')
for name, d in candidates:
    open(d/'data.yaml', 'w').write(f"path: {d}\ntrain: images\nval: images\ntest: images\nnames: {NAMES_YAML}\n"); sets[name] = d
json.dump({'siteA': infoA, 'siteB': infoB, 'shared_A': SHARED_A, 'shared_B': SHARED_B, 'codd_ref_images': [nA, nB]},
          open(OUT/'dataset_summary.json', 'w'), indent=2)
print('sets to evaluate:', list(sets))
