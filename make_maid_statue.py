import numpy as np, trimesh
from PIL import Image
from scipy import ndimage as ndi

SRC='/root/.claude/uploads/c117cf30-dd26-53c5-92f5-7e3a05ff5346/54983dcc-image.png'
TOTAL_H=150.0; BASE_H=8.0; FIG_H=TOTAL_H-BASE_H+1.0
im=Image.open(SRC).convert('RGBA')
# crop to alpha bbox
a=np.array(im)[...,3]>128
ys,xs=np.where(a); im=im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
W0,H0=im.size
RES=0.5  # mm per cell
H=int(round(FIG_H/RES)); W=int(round(H*W0/H0)); mm_px=FIG_H/H
im=im.resize((W,H),Image.LANCZOS)
arr=np.array(im).astype(float)
mask=arr[...,3]>128
mask=ndi.binary_opening(mask,iterations=1)
lab,n=ndi.label(mask); 
if n>1:
    sizes=ndi.sum(mask,lab,range(1,n+1)); keep=[i+1 for i,s in enumerate(sizes) if s>150]
    mask=np.isin(lab,keep)
mask=ndi.binary_fill_holes(mask)
lum=(arr[...,:3]@[0.299,0.587,0.114])/255
lum=ndi.gaussian_filter(lum,1.0)
dist=ndi.distance_transform_edt(mask)*mm_px
R=9.0            # mm : radius where profile reaches full thickness
TMAX=26.0; TMIN=3.0
d=np.clip(dist/R,0,1)
prof=np.sqrt(1-(1-d)**2)
t=TMIN+(TMAX-TMIN)*prof + 1.2*(lum-0.5)*prof
t=np.maximum(t,TMIN)
t=ndi.gaussian_filter(t,0.8)*mask+0  # smooth
t=np.where(mask,np.maximum(t,TMIN),0)

# vertex grid (H+1, W+1); vertex thickness = mean of adjacent inside cells
pad=np.pad(t,1); pm=np.pad(mask,1).astype(float)
vt=np.zeros((H+1,W+1)); vc=np.zeros((H+1,W+1))
for dy in (0,1):
    for dx in (0,1):
        vt+=pad[dy:dy+H+1,dx:dx+W+1]; vc+=pm[dy:dy+H+1,dx:dx+W+1]
vt=np.where(vc>0,vt/np.maximum(vc,1),0)
X=(np.arange(W+1)-W/2)*mm_px
Z=(H-np.arange(H+1))*mm_px+BASE_H-1.0   # embed 1mm into base
idx=lambda r,c:r*(W+1)+c
N=(H+1)*(W+1)
gx,gz=np.meshgrid(X,Z)
vert=np.zeros((2*N,3))
vert[:N,0]=gx.ravel(); vert[:N,2]=gz.ravel(); vert[:N,1]=(vt/2).ravel()      # front
vert[N:,0]=gx.ravel(); vert[N:,2]=gz.ravel(); vert[N:,1]=-(vt/2).ravel()     # back
F=[]
rs,cs=np.where(mask)
mp=np.pad(mask,1)
for r,c in zip(rs,cs):
    a,b,cc,dd=idx(r,c),idx(r,c+1),idx(r+1,c+1),idx(r+1,c)   # a TL,b TR,cc BR,dd BL
    # front (+y normal): view from +y, x right, z up -> TL,BL,BR / TL,BR,TR
    F+= [[a,dd,cc],[a,cc,b]]
    F+= [[a+N,cc+N,dd+N],[a+N,b+N,cc+N]]
    # walls
    if not mp[r+1-1,c+1]:   # up neighbour (top edge a-b)
        F+=[[a,b,b+N],[a,b+N,a+N]]
    if not mp[r+1+1,c+1]:   # bottom edge dd-cc
        F+=[[dd,dd+N,cc+N],[dd,cc+N,cc]]
    if not mp[r+1,c+1-1]:   # left edge a-dd
        F+=[[a,a+N,dd+N],[a,dd+N,dd]]
    if not mp[r+1,c+1+1]:   # right edge b-cc
        F+=[[b,cc+N,b+N],[b,cc,cc+N]]
fig=trimesh.Trimesh(vert,np.array(F),process=True)
fig.remove_unreferenced_vertices()
trimesh.repair.fix_normals(fig)
print('figure watertight',fig.is_watertight,'bounds',fig.bounds.round(1).tolist())

# base: rounded rectangle slab with slight bevel
fw=fig.bounds[1][0]-fig.bounds[0][0]
BW=fw+14; BD=52.0
from shapely.geometry import box
poly=box(-BW/2+6,-BD/2+6,BW/2-6,BD/2-6).buffer(6,resolution=24)
base=trimesh.creation.extrude_polygon(poly,BASE_H)
# 45mm... center in x at figure center
cx=(fig.bounds[0][0]+fig.bounds[1][0])/2
base.apply_translation([cx,0,0])
# polygon is in XY, extrude along Z -> good (Z up)
import manifold3d
u=trimesh.boolean.union([fig,base],engine='manifold')
# center x, put on bed
u.apply_translation([-u.bounds[:,0].mean(),-u.bounds[:,1].mean(),-u.bounds[0][2]])
print('final watertight',u.is_watertight,'volume cm3',round(u.volume/1000,1),'size mm',u.extents.round(1).tolist())
out='/home/user/Stl-files/maid_statue.stl'
u.export(out)
