# Rebuilds head.obj from the MakeHuman base mesh:  python build_head.py 6.3 path/to/base.obj
import numpy as np, sys
from collections import Counter
CUT=float(sys.argv[1])
V=[];G={};g=None
for line in open('sys.argv[2]'):
    if line.startswith('v '): V.append([float(x) for x in line.split()[1:4]])
    elif line.startswith('g '): g=line.split()[1]
    elif line.startswith('f '): G.setdefault(g,[]).append([int(t.split('/')[0])-1 for t in line.split()[1:]])
V=np.array(V); F=np.array(G['body']); F=F[(V[F][:,:,1]>CUT).all(1)]
used=np.unique(F); remap=-np.ones(len(V),int); remap[used]=np.arange(len(used)); Vh=V[used]; F=remap[F]
P=np.stack([Vh[:,2],Vh[:,0],Vh[:,1]],1)*0.1
c=np.array([0.063,0.0,0.735]); P=P-c
T=np.concatenate([F[:,[0,1,2]],F[:,[0,2,3]]])
E=Counter()
for f in F:
    for a,b in zip(f,np.roll(f,-1)): E[(a,b)]+=1
nxt={a:b for (a,b) in E if (b,a) not in E}
loops=[];seen=set()
for s in nxt:
    if s in seen: continue
    loop=[s];seen.add(s);x=nxt[s]
    while x!=s: loop.append(x);seen.add(x);x=nxt[x]
    loops.append(loop)
P=list(P)
for loop in loops:
    ci=len(P); P.append(np.mean([P[i] for i in loop],0))
    T=np.concatenate([T,np.array([[loop[(k+1)%len(loop)],loop[k],ci] for k in range(len(loop))])])
P=np.array(P)
v=np.einsum('ij,ij->i',P[T[:,0]],np.cross(P[T[:,1]],P[T[:,2]])).sum()/6
if v<0: T=T[:,[0,2,1]]
E=Counter()
for t in T:
    for a,b in zip(t,np.roll(t,-1)): E[tuple(sorted((a,b)))]+=1
print('loops',[len(l) for l in loops],'vol',v,'bad edges',sum(1 for c in E.values() if c!=2),'verts',len(P),'tris',len(T))
print('bbox',P.min(0).round(3),P.max(0).round(3))
with open('head.obj','w') as f:
    f.write('# Head and neck cropped from the MakeHuman base mesh (hm08), released as CC0 by the MakeHuman project.\n')
    f.write('# https://github.com/makehumancommunity/makehuman  (makehuman/data/3dobjs/base.obj)\n')
    f.write('# Frame: +x front, +y left, +z up, metres, origin at the skull centre.\n')
    for p in P: f.write('v %.5f %.5f %.5f\n'%tuple(p))
    for t in T: f.write('f %d %d %d\n'%tuple(t+1))
