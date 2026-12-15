import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=pd.read_csv("workspace/phishing_rerun/results/phreshphish_predictions_fixed42_A.csv")
y=p.actual.values; s=p.phishing_probability.values
P=(y==1).sum(); N=(y==0).sum(); prev=P/(P+N)
rows=[]
for t in np.unique(s)[::-1]:
    pred=s>=t; tp=int(((pred)&(y==1)).sum()); fp=int(((pred)&(y==0)).sum())
    rows.append((t,tp/P,fp/N,tp/(tp+fp) if tp+fp else 1.0))
r=pd.DataFrame(rows,columns=["thr","tpr","fpr","prec"])
# ROC with origin; final point (1,1) reached at thr=0 (65.4% tied at score 0)
fpr=np.r_[0,r.fpr.values]; tpr=np.r_[0,r.tpr.values]
op=r.iloc[(r.thr-0.5).abs().argsort()[:1]].iloc[0]  # first score >=0.5 region point = operating point
# exact operating point from predicted column
pred=p.predicted.values==1
op_fpr=((pred)&(y==0)).sum()/N; op_tpr=((pred)&(y==1)).sum()/P; op_prec=((pred)&(y==1)).sum()/pred.sum()
fig,axes=plt.subplots(1,2,figsize=(7.2,3.1))
ax=axes[0]
ax.plot(fpr,tpr,color="#1f4e79",lw=2,label="UCI $\\rightarrow$ PhreshPhish (AUC = 0.573)")
ax.plot([0,1],[0,1],"--",color="grey",lw=1,label="Chance")
ax.plot([0,op_fpr,1],[0,op_tpr,1],":",color="#c55a11",lw=1.2,label="Chord via operating point (area $\\approx$ 0.62)")
ax.scatter([op_fpr],[op_tpr],color="#c55a11",zorder=5,s=42)
ax.annotate(f"Threshold 0.5\nFPR {op_fpr:.3f}, TPR {op_tpr:.3f}",(op_fpr,op_tpr),
            xytext=(0.30,0.42),fontsize=8,arrowprops=dict(arrowstyle="->",lw=0.8))
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate (recall)")
ax.set_title("(a) ROC curve",fontsize=10); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
ax.grid(alpha=0.25); ax.legend(fontsize=7.5,loc="lower right")
ax=axes[1]
# PR step curve grouped by distinct scores
ax.step(np.r_[0,r.tpr.values],np.r_[r.prec.values[0],r.prec.values],where="post",color="#1f4e79",lw=2,
        label="UCI $\\rightarrow$ PhreshPhish (AP = 0.598)")
ax.axhline(prev,color="grey",ls="--",lw=1,label=f"Prevalence ({prev:.3f})")
ax.scatter([op_tpr],[op_prec],color="#c55a11",zorder=5,s=42)
ax.annotate(f"Threshold 0.5\nRecall {op_tpr:.3f}, precision {op_prec:.3f}",(op_tpr,op_prec),
            xytext=(0.36,0.84),fontsize=8,arrowprops=dict(arrowstyle="->",lw=0.8))
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("(b) Precision–recall curve",fontsize=10); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
ax.grid(alpha=0.25); ax.legend(fontsize=7.5,loc="lower left")
fig.tight_layout()
fig.savefig("workspace/phishing_revision_2026-12-15/results/transfer_roc_pr_curves.png",dpi=300)
print("saved; op",op_fpr,op_tpr,op_prec,"prev",prev)
