"""Cluster-bootstrap CIs for BASELINE models (reviewer request), same protocol as
notebook cell 64 for tuned models: 1,000 replicates resampling whole feature-vector
groups from held-out test set, rng seed 42. Validates retrained baseline predictions
against saved test_predictions.csv and Table 3 before bootstrapping."""
import numpy as np, pandas as pd
from pandas.util import hash_pandas_object
from ucimlrepo import fetch_ucirepo
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, matthews_corrcoef

BASE="workspace/phishing_audit_full/revised_results"
OUT="workspace/phishing_revision_2026-12-15/results"
ds=fetch_ucirepo(id=327)
X=ds.data.features.copy(); y_raw=pd.to_numeric(ds.data.targets.iloc[:,0],errors="coerce")
X=X.apply(pd.to_numeric,errors="coerce").dropna(axis=1,how="all")
y=(y_raw==-1).astype(int); valid=y_raw.notna()
X,y=X.loc[valid].reset_index(drop=True),y.loc[valid].reset_index(drop=True)
groups=pd.Series(hash_pandas_object(X,index=False).astype("uint64").to_numpy())
audit=pd.read_csv(f"{BASE}/duplicate_feature_audit.csv")
assert (audit["group"].to_numpy()==groups.to_numpy()).all() and X.shape==(11055,30)
sp=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
tr,te=next(sp.split(X,y,groups=groups))
assert len(te)==2157 and len(set(groups.iloc[tr])&set(groups.iloc[te]))==0
models={
 "Logistic Regression":Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(max_iter=1500,random_state=42))]),
 "Decision Tree":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=15,random_state=42))]),
 "Random Forest":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=150,max_depth=20,n_jobs=-1,random_state=42))]),
 "Extra Trees":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",ExtraTreesClassifier(n_estimators=150,max_depth=20,n_jobs=-1,random_state=42))]),
}
saved=pd.read_csv(f"{BASE}/test_predictions.csv")
assert (saved["actual"].to_numpy()==y.iloc[te].to_numpy()).all()
preds={}
for name,m in models.items():
    m.fit(X.iloc[tr],y.iloc[tr])
    p=m.predict(X.iloc[te]); s=m.predict_proba(X.iloc[te])[:,1]
    agree=int((p==saved[f"{name}_predicted"].to_numpy()).sum())
    print(name,"pred agreement",agree,"/",len(te),"acc",round(accuracy_score(y.iloc[te],p),4),
          "F1",round(f1_score(y.iloc[te],p),4),"ROC",round(roc_auc_score(y.iloc[te],s),4),
          "MCC",round(matthews_corrcoef(y.iloc[te],p),4))
    assert agree==len(te), name
    preds[name]=(p,s)
# cluster bootstrap, identical scheme to notebook cell 64
rng=np.random.default_rng(42)
gt=np.asarray(groups.iloc[te]); uniq=np.unique(gt)
c2i={g:np.flatnonzero(gt==g) for g in uniq}
print("test groups",len(uniq))
rows=[]
for name,(p,s) in preds.items():
    f1s,aucs=[],[]
    for _ in range(1000):
        sg=rng.choice(uniq,size=len(uniq),replace=True)
        idx=np.concatenate([c2i[g] for g in sg])
        yb=y.iloc[te].to_numpy()[idx]
        if np.unique(yb).size<2: continue
        f1s.append(f1_score(yb,p[idx],zero_division=0)); aucs.append(roc_auc_score(yb,s[idx]))
    rows.append({"Model":name,"F1":f1_score(y.iloc[te],p),"ROC-AUC":roc_auc_score(y.iloc[te],s),
      "Cluster F1 lower":np.percentile(f1s,2.5),"Cluster F1 upper":np.percentile(f1s,97.5),
      "Cluster ROC lower":np.percentile(aucs,2.5),"Cluster ROC upper":np.percentile(aucs,97.5),
      "replicates":len(f1s)})
    print(rows[-1])
pd.DataFrame(rows).to_csv(f"{OUT}/cluster_bootstrap_baseline.csv",index=False)
