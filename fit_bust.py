import numpy as np, trimesh
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
B='/root/.claude/uploads/c117cf30-dd26-53c5-92f5-7e3a05ff5346/3689c407-makerlab_261129200559_ERJP.stl'
S='/root/.claude/uploads/c117cf30-dd26-53c5-92f5-7e3a05ff5346/54983dcc-image.png'
m=trimesh.load(B)
im=Image.open(S).convert('RGBA'); a=np.array(im)[...,3]>128
ys,xs=np.where(a); photo=a[ys.min():ys.max()+1, xs.min():xs.max()+1]
PH,PW=photo.shape; print('photo crop',PW,PH)
# bust silhouette (front, x right, z up) at 4 px/mm
R=4.0; b=m.bounds
Wb=int(np.ceil(m.extents[0]*R))+2; Hb=int(np.ceil(m.extents[2]*R))+2
sil=Image.new('L',(Wb,Hb),0); dr=ImageDraw.Draw(sil)
P=np.c_[(m.vertices[:,0]-b[0,0])*R+1, (b[1,2]-m.vertices[:,2])*R+1]
for f in m.faces: dr.polygon([tuple(P[i]) for i in f],fill=255)
sil.save('bustsil.png')
sil=np.array(sil)>0
print('bust sil',sil.shape)
best=(0,)
def score(sig,u,v,mir):
    s=sil[:, ::-1] if mir else sil
    w=int(round(s.shape[1]*sig/R)); h=int(round(s.shape[0]*sig/R))
    if w<5 or h<5: return 0
    r=np.array(Image.fromarray(s.astype(np.uint8)*255).resize((w,h),Image.BILINEAR))>127
    canvas=np.zeros_like(photo); 
    x0,y0=u-w//2, v
    xa,ya=max(x0,0),max(y0,0); xb,yb=min(x0+w,PW),min(y0+h,PH)
    if xb<=xa or yb<=ya: return 0
    canvas[ya:yb,xa:xb]=r[ya-y0:yb-y0, xa-x0:xb-x0]
    rows=slice(0,min(y0+h,PH))
    # only compare left of the pole hand area to avoid pole bias
    ph=photo[rows,:int(PW*0.55)]; cv=canvas[rows,:int(PW*0.55)]
    return (ph&cv).sum()/max((ph|cv).sum(),1)
res=[]
for mir in (0,1):
  for sig in np.linspace(2.0,3.6,17):
    for u in range(150,420,10):
      for v in range(-40,60,10):
        res.append((score(sig,u,v,mir),sig,u,v,mir))
res.sort(reverse=True); print(res[:3])
_,sig,u,v,mir=res[0]; best=res[0]
for sg in np.linspace(sig-0.1,sig+0.1,11):
  for uu in range(u-10,u+11,2):
    for vv in range(v-10,v+11,2):
      s=score(sg,uu,vv,mir)
      if s>best[0]: best=(s,sg,uu,vv,mir)
print('best',best)
np.save('fit.npy',np.array(best[1:]))
