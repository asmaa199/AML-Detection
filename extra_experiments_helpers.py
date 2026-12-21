"""Helpers for the experiments requested in the review (Sections 4.9, 4.11).
Input: arrays of true labels (0/1) and model scores (probabilities) for validation / test accounts.
"""
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score
from scipy.stats import ttest_rel, wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def operating_point(y, s, thr):
    y=np.asarray(y); pred=(np.asarray(s)>=thr)
    tp=int((pred&(y==1)).sum()); fp=int((pred&(y==0)).sum()); fn=int((~pred&(y==1)).sum()); tn=int((~pred&(y==0)).sum())
    prec=tp/(tp+fp) if tp+fp else 0.0; rec=tp/(tp+fn) if tp+fn else 0.0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0.0; fpr=fp/(fp+tn) if fp+tn else 0.0
    return dict(threshold=float(thr),precision=prec,recall=rec,f1=f1,fpr=fpr)

def best_f1_threshold(y_val, s_val):
    """Threshold that maximises F1 on the VALIDATION set (never on test)."""
    p,r,t=precision_recall_curve(y_val,s_val)
    f1=2*p[:-1]*r[:-1]/np.clip(p[:-1]+r[:-1],1e-12,None)
    return float(t[np.argmax(f1)])

def table11_row(y_val,s_val,y_test,s_test):
    thr=best_f1_threshold(y_val,s_val)
    row=operating_point(y_test,s_test,thr)
    row['auprc']=float(average_precision_score(y_test,s_test)); row['auc_roc']=float(roc_auc_score(y_test,s_test))
    return row

def plot_curves(systems, out_prefix="fig"):
    """systems: {name: (y_val, s_val, y_test, s_test)} -> fig_pr.png, fig_f1_threshold.png (300 dpi)"""
    fig,ax=plt.subplots(figsize=(4.2,3.4))
    for n,(yv,sv,yt,st) in systems.items():
        p,r,_=precision_recall_curve(yt,st); ax.plot(r,p,label=f"{n} (AUPRC={average_precision_score(yt,st):.3f})")
    ax.set_xlabel("Recall",fontsize=9); ax.set_ylabel("Precision",fontsize=9); ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(out_prefix+"_pr.png",dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(4.2,3.4)); grid=np.linspace(0.01,0.99,99)
    for n,(yv,sv,yt,st) in systems.items():
        ax.plot(grid,[operating_point(yt,st,t)['f1'] for t in grid],label=n)
        thr=best_f1_threshold(yv,sv); ax.axvline(thr,ls=":",lw=0.8)
    ax.set_xlabel("Decision threshold",fontsize=9); ax.set_ylabel("F1 (test)",fontsize=9); ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(out_prefix+"_f1_threshold.png",dpi=300); plt.close(fig)

def bootstrap_ci(y,s,thr=0.5,B=1000,seed=0):
    """95% bootstrap CI over test accounts (captures test-sampling noise, NOT seed variance)."""
    rng=np.random.default_rng(seed); y=np.asarray(y); s=np.asarray(s); n=len(y); res=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if y[i].sum()==0: continue
        op=operating_point(y[i],s[i],thr); op['auc_roc']=roc_auc_score(y[i],s[i]); res.append(op)
    return {k:(float(np.percentile([r[k] for r in res],2.5)),float(np.percentile([r[k] for r in res],97.5))) for k in ('precision','recall','f1','fpr','auc_roc')}

def paired_tests(metric_static, metric_continual):
    """Per-seed metric lists (same seeds, same split). Wilcoxon needs >=6 seeds to reach p<0.05 (>=10 recommended)."""
    a=np.asarray(metric_static); b=np.asarray(metric_continual)
    return dict(mean_static=a.mean(),sd_static=a.std(ddof=1),mean_continual=b.mean(),sd_continual=b.std(ddof=1),
                t_p=float(ttest_rel(a,b).pvalue),wilcoxon_p=float(wilcoxon(a,b).pvalue))

# Seeding to add at the top of Model.ipynb for each run:
#   import random, numpy as np, torch
#   def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
if __name__=="__main__":
    rng=np.random.default_rng(1); n=20000; y=(rng.random(n)<0.01).astype(int); s=np.clip(rng.normal(0.3+0.3*y,0.2),0,1)
    yv,sv,yt,st=y[:10000],s[:10000],y[10000:],s[10000:]
    print(table11_row(yv,sv,yt,st)); print(bootstrap_ci(yt,st,B=100))
    plot_curves({"demo":(yv,sv,yt,st)},"/tmp/demo")
    print(paired_tests(rng.normal(.94,.01,10),rng.normal(.84,.01,10)))
