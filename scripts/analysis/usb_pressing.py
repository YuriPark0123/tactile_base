import json,sys,numpy as np
sys.path.insert(0,'/workspace/tactile_base/scripts'); sys.path.insert(0,'/workspace/tactile_base/scripts/analysis')
import make_weight_clips as M
from analyze_sense import fk
task="insert_USB"
def load(tag):
    recs=[json.loads(x) for x in open(f'trace_{tag}.jsonl') if x.strip()]
    eps=M.episodes(task,tag,recs); D={}
    for s,(ok,v,n,calls) in sorted(eps.items()):
        npz=list(M.eval_dir(task,tag).rglob(f"trajectories/{s}_*.npz"))[0]
        z=np.load(npz); st,ac=z['state'],z['action']
        D[s]=(ok,n,calls,np.array([fk(q)[2] for q in st[:,:7]]),np.array([fk(q)[2] for q in ac[:,:7]]))
    return D
tags=sys.argv[1].split(",")
data={t:load(t) for t in tags}
zins=np.median([d[3][-1] for t in tags for d in data[t].values() if d[0]])   # inserted ee height
print(f"inserted ee z (median of successes) = {zins*1000:.1f} mm")
for t in tags:
    print("==",t)
    agg={True:[],False:[]}
    for s,(ok,n,calls,ez,az) in data[t].items():
        top=int(np.argmax(ez[60:]))+60          # transport height after pick
        h=(ez-zins)*1000
        on=(np.arange(n)>top)&(h>5)&(h<30)       # plug held 5-30 mm above inserted depth (on the slot)
        push=on&((az-ez)*1000< -0.2)             # and commanded downward
        step=np.minimum(n-1,(np.arange(len(calls))/len(calls)*n).astype(int))
        W=np.array([c['w'] for c in calls]); I=np.array([c['influence'] for c in calls]); w=W[:,2]; inf=I[:,2]
        k=push[step]; f=(step>top)&~on[step]
        r=dict(push=int(push.sum()),w_push=w[k].mean() if k.any() else np.nan,inf_push=inf[k].mean() if k.any() else np.nan,
               w_rest=w[f].mean() if f.any() else np.nan,first=int(np.argmax(push)) if push.any() else -1,
               W=W[k].mean(0) if k.any() else np.full(3,np.nan), I=I[k].mean(0) if k.any() else np.full(3,np.nan))
        agg[ok].append(r)
        print(f"  {s} {'S' if ok else 'F'} steps {n} pushing-on-slot {r['push']:3d} steps (from {r['first']}) | touch w push {r['w_push']:.3f} vs other post-transport {r['w_rest']:.3f} | touch infl push {r['inf_push']:.4f}")
    for ok in (True,False):
        a=agg[ok]
        if a: print(f"  {'SUCC' if ok else 'FAIL'} n={len(a)} push steps {np.mean([x['push'] for x in a]):.0f} | w top/grip/touch {np.round(np.nanmean([x['W'] for x in a],0),3)} | infl top/grip/touch {np.round(np.nanmean([x['I'] for x in a],0),4)}")
