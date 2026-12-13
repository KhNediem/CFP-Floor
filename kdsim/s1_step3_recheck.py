"""S1, step 3 recheck: (A) mutation test - deliberately wrong closed forms must disagree with the scan;
(B) how close boundaries get to exact ties. Run from the kdsim folder after steps 2-3, with results/s1_step2_monotone.csv present."""
import sys, numpy as np, pandas as pd, math
import closed_form as cf, referee_v2 as ref, s1_traces
d=pd.read_csv("results/s1_step2_monotone.csv",usecols=["i","exact","largest_accepted_scan"])
scan={(int(r.i),bool(r.exact)):int(r.largest_accepted_scan) for r in d.itertuples()}
rng=np.random.default_rng(3); idx=rng.choice(100000,4000,replace=False)
recs={int(i):s1_traces.record(20261212,int(i)) for i in idx}

# A. mutation tests: deliberately wrong closed forms must be caught
def mut_window(o,f,s,ex):      # forget the 2*eps tolerance
    s2=type(s)(**{**s.__dict__,"eps":0.0}) if hasattr(s,"__dict__") else s
    b=cf.bounds(o,f,s,ex); w=math.floor((o["u"]-o["t0"]-2*s.d_min)/(f.phi+(f.phi_U if ex else 0)))
    return int(max(min(b["count"],w,b["label"]),-1))
def mut_label(o,f,s,ex):       # drop the max(0, .) in the label bound
    sF,p=(f.phi+f.phi_U,f.phi_B+f.phi_U) if ex else (f.phi,f.phi_U)
    b=cf.bounds(o,f,s,ex); C=np.asarray(cf.label_completion_times(o),float)
    lab=int((s.E_max*np.arange(C.size)+1+np.floor((o["u"]-C-p-2*s.d_min+2*s.eps)/sF)).min()) if C.size else math.inf
    return int(max(min(b["count"],b["window"],lab),-1))
def mut_count(o,f,s,ex):       # ignore the cap at M
    b=cf.bounds(o,f,s,ex); mh=int(np.floor(cf.bytes_by(o,o["u"]+2*s.eps-2*s.d_min)/o["spec_bytes"]+1e-9))
    return int(max(min(s.E_max*min(mh,len(cf.label_completion_times(o))),b["window"],b["label"]),-1))
def mut_offby1(o,f,s,ex): return cf.largest_accepted(o,f,s,ex)+1
for name,fn in [("correct",cf.largest_accepted),("no eps in window",mut_window),("no max(0,.) in labels",mut_label),("no cap at M",mut_count),("off by one",mut_offby1)]:
    n=sum(fn(*recs[i][:3],ex)!=scan[(i,ex)] for i in recs for ex in (False,True))
    print(f"{name:24s} mismatches {n} / {2*len(recs)}")

# B. how close to a tie do boundaries get? slack at the largest accepted claim N* and at N*+1
smin_acc, smin_rej = [], []
for i in recs:
    o,f,s,m=recs[i]
    for ex in (False,True):
        N=scan[(i,ex)]
        for NN,store in ((N,smin_acc),(N+1,smin_rej)):
            if NN<0: continue
            ok,det=ref.check(o,NN,f,s,ex)
            sl=min(det["window_slack"],det["label_slack"])
            if math.isfinite(sl): store.append(abs(sl))
print("smallest |slack| at accepted boundary claim: %.3g ms; at first rejected claim: %.3g ms"%(min(smin_acc),min(smin_rej)))
print("boundaries with |slack| < 1e-6 ms:", sum(x<1e-6 for x in smin_acc+smin_rej))
