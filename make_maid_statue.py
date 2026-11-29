"""Maid statue v2: photo cutout -> rounded 3D figurine on a base (Bambu A1)."""
import sys, numpy as np, trimesh
from PIL import Image
from scipy import ndimage as ndi
from shapely.geometry import box

SRC = sys.argv[1] if len(sys.argv) > 1 else 'source.png'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'maid_statue.stl'
TOTAL_H, BASE_H, EMBED = 150.0, 8.0, 1.0
FIG_H = TOTAL_H - BASE_H + EMBED
RES = 0.3                     # mm per grid cell
TMAX, TMIN = 30.0, 3.2        # max body depth / min wall (pole, ties)

im = Image.open(SRC).convert('RGBA')
a = np.array(im)[..., 3] > 128
ys, xs = np.where(a)
im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
H = int(round(FIG_H / RES)); W = int(round(H * im.size[0] / im.size[1])); px = FIG_H / H
arr = np.array(im.resize((W, H), Image.LANCZOS)).astype(float)

# --- silhouette: keep real gaps (arm/torso), fill only pin-holes
mask = arr[..., 3] > 128
mask = ndi.binary_opening(mask, iterations=1)
holes = ndi.binary_fill_holes(mask) & ~mask
hl, hn = ndi.label(holes)
if hn:
    hs = ndi.sum(holes, hl, range(1, hn + 1))
    mask |= np.isin(hl, [i + 1 for i, s in enumerate(hs) if s * px * px < 4.0])
lab, n = ndi.label(mask)
if n > 1:
    sz = ndi.sum(mask, lab, range(1, n + 1)); mask = lab == (np.argmax(sz) + 1)

# --- depth: treat every part as a round cross-section of its local radius
d = ndi.distance_transform_edt(mask) * px
rloc = ndi.maximum_filter(d, size=int(14 / px))          # local half-width
rloc = ndi.gaussian_filter(rloc, 4) ; rloc = np.maximum(rloc, d)
t = 2 * np.sqrt(np.clip(d * (2 * rloc - d), 0, None))
t = TMAX * np.tanh(t / TMAX)                              # soft cap for torso
t = np.maximum(t, TMIN)
# anatomy corrections: head deeper than wide, shoes extend forward
rows = (np.arange(H) / H)[:, None]                       # 0 = top, 1 = feet
head = np.clip((0.15 - rows) / 0.03, 0, 1)
t = t * (1 + 0.35 * head)
shoe = np.clip((rows - 0.925) / 0.02, 0, 1) * (d > 0)

# --- surface detail from photo (front only): high-pass luminance
rgb = arr[..., :3] / 255
lum = rgb @ [0.299, 0.587, 0.114]
lum = np.where(mask, lum, ndi.gaussian_filter(lum, 2))
hp = lum - ndi.gaussian_filter(lum, 3.0 / px)
hp = ndi.gaussian_filter(hp, 0.6)
mx, mn = rgb.max(-1), rgb.min(-1)
blue = (rgb[..., 2] - rgb[..., 0] > 0.25) & (mx - mn > 0.25)   # pole + purple end
inner = np.clip(d / 1.5, 0, 1)                                 # keep edges clean
front = t / 2 + 6.0 * shoe * np.clip(d / 2.5, 0, 1) + inner * (1.6 * hp + 0.8 * (lum - 0.5)) + 1.0 * blue * inner
back = -t / 2 + 1.5 * shoe * np.clip(d / 2.5, 0, 1)
front = np.where(mask, front, 0); back = np.where(mask, back, 0)
front = np.maximum(front, back + TMIN)

# --- vertex fields = mean of adjacent inside cells
def tovert(f):
    p = np.pad(f, 1); m = np.pad(mask, 1).astype(float); s = np.zeros((H + 1, W + 1)); c = s.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            s += (p * m)[dy:dy + H + 1, dx:dx + W + 1]; c += m[dy:dy + H + 1, dx:dx + W + 1]
    return s / np.maximum(c, 1)
vf, vb = tovert(front), tovert(back)
X = (np.arange(W + 1) - W / 2) * px
Z = (H - np.arange(H + 1)) * px + BASE_H - EMBED
gx, gz = np.meshgrid(X, Z); N = (H + 1) * (W + 1)
V = np.vstack([np.c_[gx.ravel(), vf.ravel(), gz.ravel()], np.c_[gx.ravel(), vb.ravel(), gz.ravel()]])

r, c = np.where(mask)
A, B, C, D = r * (W + 1) + c, r * (W + 1) + c + 1, (r + 1) * (W + 1) + c + 1, (r + 1) * (W + 1) + c
F = [np.c_[A, D, C], np.c_[A, C, B], np.c_[A + N, C + N, D + N], np.c_[A + N, B + N, C + N]]
mp = np.pad(mask, 1)
for nb, (p, q) in [((-1, 0), (A, B)), ((1, 0), (C, D)), ((0, -1), (D, A)), ((0, 1), (B, C))]:
    s = ~mp[r + 1 + nb[0], c + 1 + nb[1]]; p, q = p[s], q[s]
    F += [np.c_[p, q + N, q], np.c_[p, p + N, q + N]]
fig = trimesh.Trimesh(V, np.vstack(F), process=True)
trimesh.repair.fix_normals(fig)

# --- base
cx = fig.bounds[:, 0].mean(); BW = fig.extents[0] + 14; BD = 56.0; rr = 8
base = trimesh.creation.extrude_polygon(box(-BW/2+rr, -BD/2+rr, BW/2-rr, BD/2-rr).buffer(rr, resolution=32), BASE_H)
base.apply_translation([cx, 0, 0])
u = trimesh.boolean.union([fig, base], engine='manifold')
try:
    import fast_simplification
    v2, f2 = fast_simplification.simplify(u.vertices, u.faces, target_reduction=0.55)
    u2 = trimesh.Trimesh(v2, f2, process=True)
    if u2.is_watertight: u = u2
except ImportError:
    pass
u.apply_translation([-u.bounds[:, 0].mean(), -u.bounds[:, 1].mean(), -u.bounds[0, 2]])
print('watertight', u.is_watertight, '| faces', len(u.faces), '| size mm', u.extents.round(1).tolist(),
      '| volume cm3', round(u.volume / 1000, 1))
u.export(OUT)
