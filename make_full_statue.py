"""Full-body maid statue: MakerLab bust (head/chest) + photo-derived body, arms,
vacuum, legs and shoes + base. Sized 150 mm tall for a Bambu A1.
usage: python3 make_full_statue.py BUST.stl PHOTO.png FIT.npy OUT.stl
FIT.npy = (px per bust-mm, bust centre column, bust top row, mirror) from fit_bust.py"""
import sys, numpy as np, trimesh
from PIL import Image
from scipy import ndimage as ndi
from shapely.geometry import box

BUST, SRC, FIT, OUT = sys.argv[1:5]
TOTAL_H, BASE_H, EMBED = 150.0, 8.0, 1.0
FIG_H = TOTAL_H - BASE_H + EMBED
RES = 0.3
TMAX, TMIN = 30.0, 3.2

im = Image.open(SRC).convert('RGBA')
a = np.array(im)[..., 3] > 128
ys, xs = np.where(a)
im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
PW, PH = im.size
mm_per_photo_px = FIG_H / PH
H = int(round(FIG_H / RES)); W = int(round(H * PW / PH)); px = FIG_H / H
arr = np.array(im.resize((W, H), Image.LANCZOS)).astype(float)
X = (np.arange(W + 1) - W / 2) * px                  # grid vertex x (mm)
Z = (H - np.arange(H + 1)) * px + BASE_H - EMBED     # grid vertex z (mm)

# ---------- bust: scale/place from the silhouette fit; face is -Y
sig, u, v, mir = np.load(FIT)
bust = trimesh.load(BUST)
if mir: bust.apply_scale([-1, 1, 1]); trimesh.repair.fix_normals(bust)
k = sig * mm_per_photo_px
b = bust.bounds
bust.apply_translation([-(b[0, 0] + b[1, 0]) / 2, 0, -b[1, 2]])
bust.apply_scale(k)
bust.apply_translation([(u - PW / 2) * mm_per_photo_px, 0, TOTAL_H - v * mm_per_photo_px])
zc = bust.bounds[0, 2]                                # bust cut height
sec = bust.section([0, 0, 1], [0, 0, zc + 0.4])
sp = np.vstack([e for e in sec.discrete])
ymid = (sp[:, 1].min() + sp[:, 1].max()) / 2
bust.apply_translation([0, -ymid, 0]); sp[:, 1] -= ymid
# bust cut profile per grid column (front=min y, back=max y)
col = np.clip(((sp[:, 0] / px) + W / 2).astype(int), 0, W - 1)
bf = np.full(W, np.nan); bb = np.full(W, np.nan)
for c_ in np.unique(col):
    yy = sp[col == c_, 1]; bf[c_], bb[c_] = yy.min(), yy.max()
cut_row = int(H - (zc - BASE_H + EMBED) / px)      # grid row of the bust cut

# bust front silhouette on the grid (to know what the bust already covers)
from PIL import ImageDraw
sil = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(sil)
P = np.c_[bust.vertices[:, 0] / px + W / 2, H - (bust.vertices[:, 2] - BASE_H + EMBED) / px]
for f in bust.faces: dr.polygon([tuple(P[i]) for i in f], fill=255)
bsil = np.array(sil) > 0

# ---------- silhouette for the new body
mask = arr[..., 3] > 128
mask = ndi.binary_opening(mask, iterations=1)
holes = ndi.binary_fill_holes(mask) & ~mask
hl, hn = ndi.label(holes)
if hn:
    hs = ndi.sum(holes, hl, range(1, hn + 1))
    mask |= np.isin(hl, [i + 1 for i, s in enumerate(hs) if s * px * px < 4.0])
rows = np.arange(H)[:, None] * np.ones((1, W), int)
OVER = int(4 / px)                                     # overlap into bust
below = mask & (rows >= cut_row - OVER)
outside = mask & ~ndi.binary_dilation(bsil, iterations=int(1.2 / px)) & (rows < cut_row)
outside = ndi.binary_opening(outside, iterations=int(0.8 / px))
lab, n = ndi.label(outside)
if n:
    sz = ndi.sum(outside, lab, range(1, n + 1))
    outside = np.isin(lab, [i + 1 for i, s in enumerate(sz) if s * px * px > 25])
# grow the outside parts (pole, raised hand) back into the bust a little so they fuse
outside = ndi.binary_dilation(outside, iterations=int(2.5 / px)) & mask
body = below | outside
lab, n = ndi.label(body)
sz = ndi.sum(body, lab, range(1, n + 1)); body = lab == (np.argmax(sz) + 1)
mask = body

# ---------- depth model: round cross-sections from local width
d = ndi.distance_transform_edt(mask) * px
rloc = ndi.maximum_filter(d, size=int(14 / px))
rloc = np.maximum(ndi.gaussian_filter(rloc, 4), d)
t = 2 * np.sqrt(np.clip(d * (2 * rloc - d), 0, None))
t = TMAX * np.tanh(t / TMAX); t = np.maximum(t, TMIN)
frac = rows / H
shoe = np.clip((frac - 0.925) / 0.02, 0, 1) * np.clip(d / 2.5, 0, 1)
front = -t / 2 - 6.0 * shoe              # -Y is the front
back = t / 2 - 1.5 * shoe

# vacuum body sits in front of the hip: segment it by colour
rgb = arr[..., :3] / 255
lum = rgb @ [0.299, 0.587, 0.114]
sat = rgb.max(-1) - rgb.min(-1)
pr, pc = rows * PH / H, np.arange(W)[None, :] * PW / W * np.ones((H, 1))
# vacuum canister: capsule measured on the photo (photo px): motor end -> pole joint
P0, P1, RV = np.array([35., 555.]), np.array([288., 466.]), 42.0
ax_ = P1 - P0; L = np.linalg.norm(ax_); ax_ /= L
qx, qy = pc - P0[0], pr - P0[1]
along = np.clip(qx * ax_[0] + qy * ax_[1], 0, L)
perp = np.hypot(qx - along * ax_[0], qy - along * ax_[1])
vac = mask & (perp < RV)
rvmm = RV * mm_per_photo_px
tv = 2 * np.sqrt(np.clip(rvmm**2 - (perp * mm_per_photo_px)**2, 0, None))
vcen = -0.5 * np.clip(t, 0, 22) - rvmm * 0.6                  # cylinder centre in front of hip
front = np.where(vac, np.minimum(front, vcen - tv / 2), front)

# blend torso into the bust's cut cross-section just below the cut
for r_ in range(max(cut_row - OVER, 0), min(cut_row + int(14 / px), H)):
    w = np.clip((r_ - cut_row) / (14 / px), 0, 1); w = w * w * (3 - 2 * w)
    ok = mask[r_] & ~np.isnan(bf) & ~outside[r_]
    front[r_, ok] = (1 - w) * (bf[ok] - 0.3) + w * front[r_, ok]
    back[r_, ok] = (1 - w) * (bb[ok] + 0.3) + w * back[r_, ok]

# fine surface detail from the photo on the front
hp = lum - ndi.gaussian_filter(lum, 3.0 / px); hp = ndi.gaussian_filter(hp, 0.6)
inner = np.clip(d / 1.5, 0, 1)
front = front - inner * 1.4 * hp
front = np.where(mask, front, 0); back = np.where(mask, back, 0)
back = np.maximum(back, front + TMIN)

def tovert(f):
    p = np.pad(f, 1); m = np.pad(mask, 1).astype(float); s = np.zeros((H + 1, W + 1)); c = s.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            s += (p * m)[dy:dy + H + 1, dx:dx + W + 1]; c += m[dy:dy + H + 1, dx:dx + W + 1]
    return s / np.maximum(c, 1)
vf, vb = tovert(front), tovert(back)
gx, gz = np.meshgrid(X, Z); N = (H + 1) * (W + 1)
V = np.vstack([np.c_[gx.ravel(), vf.ravel(), gz.ravel()], np.c_[gx.ravel(), vb.ravel(), gz.ravel()]])
r, c = np.where(mask)
A, B, C, D = r*(W+1)+c, r*(W+1)+c+1, (r+1)*(W+1)+c+1, (r+1)*(W+1)+c
F = [np.c_[A, D, C], np.c_[A, C, B], np.c_[A+N, C+N, D+N], np.c_[A+N, B+N, C+N]]
mp = np.pad(mask, 1)
for nb, (p, q) in [((-1, 0), (A, B)), ((1, 0), (C, D)), ((0, -1), (D, A)), ((0, 1), (B, C))]:
    s = ~mp[r+1+nb[0], c+1+nb[1]]; p, q = p[s], q[s]
    F += [np.c_[p, q+N, q], np.c_[p, p+N, q+N]]
lower = trimesh.Trimesh(V, np.vstack(F), process=True)
trimesh.repair.fix_normals(lower)
try:
    import fast_simplification
    v2, f2 = fast_simplification.simplify(lower.vertices, lower.faces, target_reduction=0.5)
    l2 = trimesh.Trimesh(v2, f2, process=True)
    if l2.is_watertight: lower = l2
except ImportError:
    pass
print('lower body watertight', lower.is_watertight, '| bust watertight', bust.is_watertight)

fx = lower.bounds[:, 0]; BW = fx[1] - fx[0] + 14; BD = 60.0; rr = 8
base = trimesh.creation.extrude_polygon(box(-BW/2+rr, -BD/2+rr, BW/2-rr, BD/2-rr).buffer(rr, resolution=32), BASE_H)
base.apply_translation([fx.mean(), -3, 0])
u_ = trimesh.boolean.union([lower, bust, base], engine='manifold')
u_.apply_translation([-u_.bounds[:, 0].mean(), -u_.bounds[:, 1].mean(), -u_.bounds[0, 2]])
print('watertight', u_.is_watertight, '| bodies', len(u_.split(only_watertight=False)), '| faces', len(u_.faces),
      '| size mm', u_.extents.round(1).tolist(), '| volume cm3', round(u_.volume / 1000, 1))
u_.export(OUT)
