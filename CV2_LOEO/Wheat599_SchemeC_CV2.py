# -*- coding: utf-8 -*-
"""
Wheat599 Phenotype-context-only baseline -- CV2
================================================
Scheme C: uses only the other observed environment phenotypes of the same line.
NO SNP/genotype features are read by the predictor. Uses the exact CV2 cell
assignment algorithm and 3 repeats x 10 folds from the Scheme A/B Wheat599 code.

Training examples: each observed training phenotype cell is a target; that
cell is removed from its own context. Additional visible context entries are
randomly dropped with p=0.20, matching Scheme B's context-dropout setting.

CV2 test: held-out phenotype cells are excluded from training targets, context,
and environment-specific scaler fitting. For a test cell, only the same
genotype's other training-visible environment phenotypes can be used.

Estimator: pooled multi-environment Ridge regression with 8 features:
4 context values (scaled per environment) + 4 context-availability indicators.
alpha=1.0 fixed a priori. This is a transparent phenotype-only comparator,
not a replacement for MT-GBLUP or Scheme B's neural architecture.
"""

from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
# ---- Embedded shared utilities: no external helper module required ----
# -*- coding: utf-8 -*-
"""Shared utilities for the Wheat599 phenotype-context-only baseline."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr, spearmanr

ENV_NAMES = ["Env1", "Env2", "Env3", "Env4"]
GENOTYPE_FILE = "vmgp_wheat599_X.pkl.csv"
PHENOTYPE_FILES = [f"vmgp_wheat{i}.Y" for i in range(1, 5)]

def log(s):
    print(s, flush=True)

def locate_unique_file(root: Path, filename: str) -> Path:
    matches = [p for p in root.rglob("*") if p.is_file() and p.name.lower() == filename.lower()]
    if not matches:
        raise FileNotFoundError(f"Cannot find {filename!r} under {root}")
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename!r}, found: {[str(p) for p in matches]}")
    return matches[0]

def read_y(path: Path) -> np.ndarray:
    vals, started = [], False
    with path.open("r", encoding="utf-8-sig") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                if started: vals.append(np.nan)
                continue
            fields = s.replace(",", " ").replace("\\t", " ").split()
            try:
                v = float(fields[0])
                vals.append(v if np.isfinite(v) else np.nan)
                started = True
            except (ValueError, IndexError):
                if started: vals.append(np.nan)
    return np.asarray(vals, dtype=np.float64)

def load_data(data_dir: Path):
    gx = locate_unique_file(data_dir, GENOTYPE_FILE)
    df = pd.read_csv(gx, header=None)
    if df.shape[1] < 2:
        raise ValueError("Genotype CSV must contain saved sample/index column plus SNP columns.")
    sample_ids = df.iloc[:, 0].astype(str).to_numpy()
    if pd.Series(sample_ids).duplicated().any():
        raise ValueError("Duplicate IDs in genotype CSV first column.")
    X = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if X.shape[0] != 599:
        raise ValueError(f"Expected 599 genotype rows, got {X.shape[0]}.")
    Y, yp = [], []
    for name in PHENOTYPE_FILES:
        p = locate_unique_file(data_dir, name)
        y = read_y(p)
        if len(y) != X.shape[0]:
            raise ValueError(f"{name}: {len(y)} rows != genotype rows {X.shape[0]}; refusing truncation.")
        Y.append(y); yp.append(p)
    Y = np.column_stack(Y)
    if not np.isfinite(X).any() or not np.isfinite(Y).any(axis=0).all():
        raise ValueError("No usable genotype calls or at least one environment has no phenotype.")
    log(f"Loaded Wheat599: X={X.shape}; Y={Y.shape}; observed={np.isfinite(Y).sum()}/{Y.size}")
    return X, Y, sample_ids, gx, yp

def fixed_loeo_split(n=599, fraction=0.10, seed=20261025):
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    nt = max(1, int(np.ceil(n * fraction)))
    return np.sort(perm[nt:]), np.sort(perm[:nt])

def cv2_assignments(Y, folds=10, seed=42):
    """Exact observed-cell assignment rule used in Scheme A/B source scripts."""
    from sklearn.model_selection import KFold
    observed = np.isfinite(Y)
    n, ne = Y.shape
    counts = observed.sum(axis=1)
    eligible = observed & (counts[:, None] >= 2)
    pairs = np.argwhere(eligible)
    if len(pairs) < folds:
        raise ValueError(f"Only {len(pairs)} CV2-eligible cells for {folds} folds.")
    for attempt in range(1000):
        assignment = np.full((n, ne), -1, dtype=np.int16)
        kf = KFold(n_splits=folds, shuffle=True, random_state=int(seed + attempt))
        for fold, (_, test_ids) in enumerate(kf.split(pairs), 1):
            p = pairs[test_ids]
            assignment[p[:, 0], p[:, 1]] = fold
        valid = True
        for i in range(n):
            ee = np.flatnonzero(eligible[i])
            if len(ee) >= 2:
                for fold in range(1, folds + 1):
                    if np.all(assignment[i, ee] == fold):
                        valid = False; break
            if not valid: break
        if valid: return assignment, eligible
    raise RuntimeError("Could not generate valid CV2 assignments.")

def fit_context_scalers(Y, train_mask, pooled=False):
    """Fit phenotype scaling only from training-visible phenotype cells."""
    if pooled:
        vals = Y[train_mask & np.isfinite(Y)]
        if len(vals) < 2: raise ValueError("Insufficient training phenotype values for pooled scaling.")
        scaler = StandardScaler().fit(vals.reshape(-1, 1))
        return [scaler] * Y.shape[1]
    scalers = []
    for e in range(Y.shape[1]):
        vals = Y[train_mask[:, e] & np.isfinite(Y[:, e]), e]
        if len(vals) < 2: raise ValueError(f"Insufficient training observations for {ENV_NAMES[e]}.")
        scalers.append(StandardScaler().fit(vals.reshape(-1, 1)))
    return scalers

def transform_context(Y, scalers):
    out = np.zeros_like(Y, dtype=np.float64)
    for e, sc in enumerate(scalers):
        m = np.isfinite(Y[:, e])
        if m.any(): out[m, e] = sc.transform(Y[m, e].reshape(-1, 1)).ravel()
    return out

def make_feature(context_values, context_mask):
    """No genotype features: four scaled context values + four availability indicators."""
    v = np.asarray(context_values, dtype=np.float64).copy()
    m = np.asarray(context_mask, dtype=bool)
    v[~m] = 0.0
    return np.concatenate([v, m.astype(np.float64)], axis=1)

def make_training_examples(Y_scaled, train_mask, rng, context_dropout=0.20):
    rows, targets = np.where(train_mask)
    if len(rows) == 0: raise ValueError("No observed training target cells.")
    feats = []
    for i, e in zip(rows, targets):
        cm = train_mask[i].copy()
        cm[e] = False
        # Scheme B-compatible stochastic context masking, never restores target.
        if context_dropout > 0:
            cm &= (rng.random(len(cm)) >= context_dropout)
        cv = Y_scaled[i].copy()
        cv[~cm] = 0.0
        feats.append(make_feature(cv[None, :], cm[None, :])[0])
    return np.asarray(feats), np.asarray(Y_scaled[rows, targets], dtype=np.float64), rows, targets

def predict_cells(model, Y_scaled, context_mask, test_rows, test_envs):
    feats = []
    for i, e in zip(test_rows, test_envs):
        cm = context_mask[i].copy()
        cm[e] = False
        cv = Y_scaled[i].copy()
        cv[~cm] = 0.0
        feats.append(make_feature(cv[None, :], cm[None, :])[0])
    if not feats: return np.empty(0)
    return model.predict(np.asarray(feats, dtype=np.float64))

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p); y, p = y[ok], p[ok]
    if len(y) < 2: return {k: np.nan for k in ["Pearson","Spearman","R2","RMSE","MAE","Bias"]}
    r = pearsonr(y,p).statistic if np.std(y)>1e-14 and np.std(p)>1e-14 else np.nan
    rho = spearmanr(y,p).statistic if np.std(y)>1e-14 and np.std(p)>1e-14 else np.nan
    ss = np.sum((y-y.mean())**2)
    r2 = 1.0 - np.sum((y-p)**2)/ss if ss>1e-14 else np.nan
    return {"Pearson":float(r),"Spearman":float(rho),"R2":float(r2),
            "RMSE":float(np.sqrt(np.mean((y-p)**2))),
            "MAE":float(np.mean(np.abs(y-p))),"Bias":float(np.mean(p-y))}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding="utf-8")

# ---- End embedded utilities ----

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG = {
    "data_dir": str(SCRIPT_DIR / "data"),
    "out_dir": str(SCRIPT_DIR / "Wheat599_SchemeC_ContextOnly_CV2_v1"),
    "folds": 10, "repeats": 3, "seed": 42,
    "context_dropout": 0.20, "ridge_alpha": 1.0,
    "resume": True,
}

def main():
    data_dir=Path(CONFIG["data_dir"]).resolve()
    out=Path(CONFIG["out_dir"]).resolve(); out.mkdir(parents=True,exist_ok=True)
    X,Y,ids,gpath,ypaths=load_data(data_dir)
    pred_path=out/"oof_predictions.csv"
    fold_path=out/"fold_metrics.csv"
    manifest_path=out/"split_manifest.csv"
    pred_df=pd.read_csv(pred_path,dtype={"Sample_ID":str}) if CONFIG["resume"] and pred_path.exists() else pd.DataFrame()
    fold_df=pd.read_csv(fold_path) if CONFIG["resume"] and fold_path.exists() else pd.DataFrame()
    manifest_rows=[]
    for rep in range(1,CONFIG["repeats"]+1):
        assignment,eligible=cv2_assignments(Y,CONFIG["folds"],CONFIG["seed"]+(rep-1)*10000)
        for i,e in np.argwhere(np.isfinite(Y)):
            manifest_rows.append({"Repeat":rep,"Sample_Index":int(i),"Sample_ID":str(ids[i]),
                "Environment":ENV_NAMES[e],"Test_Eligible":bool(eligible[i,e]),
                "Test_Fold":int(assignment[i,e]) if eligible[i,e] else 0})
    manifest=pd.DataFrame(manifest_rows)
    if manifest_path.exists() and CONFIG["resume"]:
        old=pd.read_csv(manifest_path,dtype={"Sample_ID":str})
        if not old.equals(manifest): raise RuntimeError("Existing CV2 split manifest differs from regenerated splits.")
    else: manifest.to_csv(manifest_path,index=False)

    done=set()
    if not fold_df.empty:
        done={(int(r.Repeat),int(r.Fold)) for r in fold_df.itertuples()}
    for rep in range(1,CONFIG["repeats"]+1):
        assignment,eligible=cv2_assignments(Y,CONFIG["folds"],CONFIG["seed"]+(rep-1)*10000)
        observed=np.isfinite(Y)
        for fold in range(1,CONFIG["folds"]+1):
            if (rep,fold) in done: continue
            test_mask=(assignment==fold)
            train_mask=observed & (~test_mask)
            tr,te=np.where(train_mask),np.where(test_mask)
            test_rows,test_envs=te
            # Match the original CV2 eligibility constraint.
            for i in np.unique(test_rows):
                if not train_mask[i].any(): raise AssertionError(f"CV2 sample {ids[i]} has no visible context.")
            scalers=fit_context_scalers(Y,train_mask,pooled=False)
            Ys=transform_context(Y,scalers)
            rng=np.random.default_rng(CONFIG["seed"]+rep*1000+fold)
            feats,targets,_,_=make_training_examples(Ys,train_mask,rng,CONFIG["context_dropout"])
            model=Ridge(alpha=float(CONFIG["ridge_alpha"]))
            model.fit(feats,targets)
            p_scaled=predict_cells(model,Ys,train_mask,test_rows,test_envs)
            p=np.empty_like(p_scaled)
            for e in np.unique(test_envs):
                ix=np.flatnonzero(test_envs==e)
                p[ix]=scalers[int(e)].inverse_transform(p_scaled[ix].reshape(-1,1)).ravel()
            records=[]
            for j,(i,e) in enumerate(zip(test_rows,test_envs)):
                context_envs=[ENV_NAMES[k] for k in range(4) if train_mask[i,k] and k!=e]
                records.append({"Protocol":"CV2","Scheme":"C_phenotype_context_only",
                    "Repeat":rep,"Fold":fold,"Sample_Index":int(i),"Sample_ID":str(ids[i]),
                    "Environment":ENV_NAMES[e],"Observed":float(Y[i,e]),"Predicted":float(p[j]),
                    "Context_Environments":";".join(context_envs),"N_Context_Environments":len(context_envs),
                    "Genotype_Used":False,"Target_Used_In_Context":False})
            new=pd.DataFrame(records)
            pred_df=pd.concat([pred_df,new],ignore_index=True)
            pred_df.to_csv(pred_path,index=False)
            env_records=[]
            for e in range(4):
                ix=np.flatnonzero(test_envs==e)
                if len(ix)>=2:
                    m=metrics(Y[test_rows[ix],e],p[ix])
                    env_records.append({"Protocol":"CV2","Scheme":"C_phenotype_context_only",
                        "Repeat":rep,"Fold":fold,"Environment":ENV_NAMES[e],"N_Test":len(ix),**m})
            fold_df=pd.concat([fold_df,pd.DataFrame(env_records)],ignore_index=True)
            fold_df.to_csv(fold_path,index=False)
            log(f"[CV2-C] repeat={rep}/{CONFIG['repeats']} fold={fold}/{CONFIG['folds']} test_cells={len(test_rows)}")

    repeat_rows=[]
    for (rep,env),g in pred_df.groupby(["Repeat","Environment"],sort=False):
        m=metrics(g.Observed.to_numpy(),g.Predicted.to_numpy())
        repeat_rows.append({"Repeat":int(rep),"Environment":env,"N_Test":len(g),**m})
    repeat_df=pd.DataFrame(repeat_rows)
    repeat_df.to_csv(out/"repeat_metrics_by_environment.csv",index=False)
    summary=repeat_df.groupby("Environment").agg(
        N_Repeats=("Repeat","nunique"),
        **{f"{m}_Mean":(m,"mean") for m in ["Pearson","Spearman","R2","RMSE","MAE","Bias"]},
        **{f"{m}_SD":(m,"std") for m in ["Pearson","Spearman","R2","RMSE","MAE","Bias"]}
    ).reset_index()
    summary.to_csv(out/"summary_by_environment.csv",index=False)
    write_json(out/"settings.json",{
        "Dataset":"Wheat599","Scheme":"C_phenotype_context_only","Protocol":"CV2",
        "N_Genotypes":int(len(Y)),"N_Environments":4,"SNP_Features_Used":False,
        "Folds":CONFIG["folds"],"Repeats":CONFIG["repeats"],"Split_Seed_Base":CONFIG["seed"],
        "Context_Dropout":CONFIG["context_dropout"],"Estimator":"Pooled Ridge(alpha=1.0)",
        "Features":"Four other-environment phenotype values plus four availability indicators.",
        "Scaling":"Per-environment StandardScaler fit only on training-visible cells in each fold.",
        "Leakage_Control":"Held-out cells excluded from training target, context and scaler fitting; each test target is explicitly removed from its context.",
        "Genotype_File_SHA256":sha256(gpath),"Phenotype_SHA256":{ENV_NAMES[i]:sha256(p) for i,p in enumerate(ypaths)}
    })
    log(f"CV2 Scheme C complete: {out}")

if __name__=="__main__": main()
