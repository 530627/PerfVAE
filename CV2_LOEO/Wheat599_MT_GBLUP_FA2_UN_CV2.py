# -*- coding: utf-8 -*-
"""Wheat599 MT-GBLUP (FA2-UN), observed-cell REML, paired CV2, Python standalone.
Genetic covariance: rank-2 factor analytic FA2 (Lambda Lambda' + diagonal Psi).
Residual covariance: unstructured (UN).
Primary prediction: conditional phenotype; secondary: fixed mean + genetic BLUP.
No test phenotype enters REML. See README for interpretation and run instructions.
"""
import os
from pathlib import Path
import json, hashlib, time, platform, argparse
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
import sklearn
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
CONFIG=dict(data_dir=str(ROOT/'data'), out_dir=str(ROOT/'Wheat599_MT_GBLUP_FA2_UN_CV2_v1'),
            folds=10, repeats=3, seed=42, threads=4, maxiter=300,
            ftol=1e-10, gtol=1e-5, min_cholesky=1e-4, max_cholesky=5., min_variance=1e-8, max_variance=25.,
            reference_oof=str(ROOT/'Wheat599_MT_GBLUP_CV2_v1'/'oof_predictions.csv'), reference_manifest=str(ROOT/'Wheat599_MT_GBLUP_CV2_v1'/'split_manifest.csv'))
ENVS=['Env1','Env2','Env3','Env4']; Q=4
LOW=np.tril_indices(Q); DIAG=LOW[0]==LOW[1]
METRICS=['Pearson','Spearman','R2','RMSE','MAE','Bias','AbsBias','Observed_SD','Predicted_SD','SD_Ratio',
         'Selection_Accuracy_Top10_Higher','Selection_Accuracy_Top20_Higher','Selection_Accuracy_Top10_Lower','Selection_Accuracy_Top20_Lower']

def log(s): print(s,flush=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def save_json(p,obj):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); t.replace(p)
def save_csv(p,df):
    t=p.with_suffix('.tmp'); df.to_csv(t,index=False,encoding='utf-8-sig'); t.replace(p)
def locate(root,name):
    a=[p for p in root.rglob('*') if p.is_file() and p.name.lower()==name.lower()]
    if len(a)!=1: raise ValueError(f'Expected exactly one {name}: {a}')
    return a[0]
def read_y(p):
    vals=[]; started=False
    for raw in p.read_text(encoding='utf-8-sig').splitlines():
        s=raw.strip().replace(',',' ').split()
        try:
            v=float(s[0]); vals.append(v if np.isfinite(v) else np.nan); started=True
        except (ValueError,IndexError):
            if started: vals.append(np.nan)
    return np.array(vals,dtype=np.float32).astype(float)
def load_data(root):
    files=[locate(root,'vmgp_wheat599_X.pkl.csv')]+[locate(root,f'vmgp_wheat{i}.Y') for i in range(1,5)]
    d=pd.read_csv(files[0],header=None,dtype={0:str}); ids=d.iloc[:,0].to_numpy(str)
    X=d.iloc[:,1:].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    Y=np.column_stack([read_y(p) for p in files[1:]])
    if X.shape!=(599,1279) or Y.shape!=(599,4) or len(set(ids))!=599: raise ValueError(f'Unexpected data shapes/IDs: {X.shape}, {Y.shape}')
    return X,Y,ids,files

def assignments(Y,folds,seed):
    # Same KFold ordering, seeds and rejection rule as Scheme A/B.
    obs=np.isfinite(Y); eligible=obs & (obs.sum(1)[:,None]>=2); pairs=np.argwhere(eligible)
    for attempt in range(1000):
        a=np.full(Y.shape,-1,dtype=np.int16)
        for f,(_,te) in enumerate(KFold(folds,shuffle=True,random_state=seed+attempt).split(pairs),1):
            p=pairs[te]; a[p[:,0],p[:,1]]=f
        if not any(np.any(eligible.any(1)&np.all((a==f)|~eligible,axis=1)) for f in range(1,folds+1)):
            return a,eligible,attempt
    raise RuntimeError('CV2 split rejection limit exceeded')

def kernel(X,fit):
    X=np.where(np.isfinite(X),X,np.nan); valid=np.isfinite(X[fit]).any(0)
    X=X[:,valid]; med=np.nanmedian(X[fit],axis=0); X=np.where(np.isfinite(X),X,med)
    mu=X[fit].mean(0); sd=X[fit].std(0); keep=sd>1e-8
    if not keep.any(): raise ValueError('No polymorphic markers')
    Z=(X[:,keep]-mu[keep])/sd[keep]; K=Z@Z.T/keep.sum()
    return (K+K.T)/2,int(keep.sum())

def unpack(v):
    L=np.zeros((Q,Q)); a=v.copy(); a[DIAG]=np.exp(a[DIAG]); L[LOW]=a
    return L,L@L.T

def pack(L):
    v=L[LOW].copy(); v[DIAG]=np.log(v[DIAG]); return v

def grad_chol(D,L):
    a=(2*D@L)[LOW]; a[DIAG]*=L.diagonal(); return a

# FA2 rank-2 genetic covariance parameterization.
# L = [[exp(a), 0], [b, exp(c)], [d, e], [f, g]], Psi = diag(exp(psi)).
# This triangular constraint identifies the factor rotation while retaining
# a positive-definite G = L L' + Psi.
FA2_N_LOAD = 7
FA2_N_PSI = Q
FA2_N_GEN = FA2_N_LOAD + FA2_N_PSI


def unpack_fa2(v):
    v = np.asarray(v, dtype=float)
    L = np.zeros((Q, 2), dtype=float)
    L[0, 0] = np.exp(v[0])
    L[1, 0] = v[1]
    L[1, 1] = np.exp(v[2])
    L[2, 0:2] = v[3:5]
    L[3, 0:2] = v[5:7]
    psi = np.exp(v[7:11])
    G = L @ L.T + np.diag(psi)
    return L, psi, G


def pack_fa2(L, psi):
    return np.r_[np.log(L[0, 0]), L[1, 0], np.log(L[1, 1]),
                 L[2, 0], L[2, 1], L[3, 0], L[3, 1], np.log(psi)]


def grad_fa2(D, L, psi):
    # D is the symmetric derivative d(REML)/dG.
    GL = 2.0 * D @ L
    return np.r_[GL[0, 0] * L[0, 0], GL[1, 0], GL[1, 1] * L[1, 1],
                 GL[2, 0], GL[2, 1], GL[3, 0], GL[3, 1],
                 np.diag(D) * psi]


class REML_FA2_UN:
    def __init__(self, K, rows, env, y):
        self.K = K[np.ix_(rows, rows)]
        self.I = (rows[:, None] == rows[None, :]).astype(float)
        self.env = env
        self.y = y
        self.F = np.eye(Q)[env]
        self.n = len(y)
        self.eye = np.eye(self.n)
        self.groups = [np.flatnonzero(env == e) for e in range(Q)]

    def evaluate(self, v, gradient=True):
        Lg, psi, G = unpack_fa2(v[:FA2_N_GEN])
        Lr, R = unpack(v[FA2_N_GEN:])
        e = self.env
        V = self.K * G[e[:, None], e[None, :]] + self.I * R[e[:, None], e[None, :]]
        cf = cho_factor(V, lower=True, check_finite=False)
        W = cho_solve(cf, self.F, check_finite=False)
        H = self.F.T @ W
        hf = cho_factor(H, lower=True, check_finite=False)
        Vy = cho_solve(cf, self.y, check_finite=False)
        beta = cho_solve(hf, self.F.T @ Vy, check_finite=False)
        alpha = Vy - W @ beta
        nll = .5 * (2*np.log(np.diag(cf[0])).sum()
                    + 2*np.log(np.diag(hf[0])).sum()
                    + self.y @ alpha + (self.n-Q)*np.log(2*np.pi))
        if not gradient:
            return float(nll), G, R, beta, alpha, Lg, psi
        P = cho_solve(cf, self.eye, check_finite=False) - W @ cho_solve(hf, W.T, check_finite=False)
        P -= np.outer(alpha, alpha)
        dg = np.zeros((Q, Q)); dr = np.zeros((Q, Q))
        for i in range(Q):
            for j in range(i+1):
                ix = np.ix_(self.groups[i], self.groups[j])
                b = P[ix]
                dg[i, j] = dg[j, i] = .5*np.sum(b*self.K[ix])
                dr[i, j] = dr[j, i] = .5*np.sum(b*self.I[ix])
        grad_g = grad_fa2(dg, Lg, psi)
        grad_r = grad_chol(dr, Lr)
        return float(nll), np.r_[grad_g, grad_r]


def fit_predict(X, Y, train, test, cfg):
    if np.any(train & test) or not np.all(train.any(1)[test.any(1)]):
        raise AssertionError('Invalid train/test masks')
    # Physically remove all test labels before fitting any transform/covariance.
    yt = np.where(train, Y, np.nan)
    mu = np.nanmean(yt, axis=0)
    sd = np.nanstd(yt, axis=0)
    if not np.all(np.isfinite(sd) & (sd > 1e-10)):
        raise ValueError('Invalid training phenotype variance')
    K, p = kernel(X, train.any(1))
    rows, env = np.where(train)
    trow, tenv = np.where(test)
    y = ((yt-mu)/sd)[rows, env]
    obj = REML_FA2_UN(K, rows, env, y)

    # Conservative non-degenerate starting point. FA2's diagonal uniquenesses
    # ensure positive definiteness even if initial loadings are small.
    L0 = np.array([[0.35, 0.0], [0.10, 0.30], [0.10, 0.10], [0.10, 0.10]], dtype=float)
    psi0 = np.full(Q, 0.35, dtype=float)
    init = np.r_[pack_fa2(L0, psi0), pack(np.eye(Q)*np.sqrt(.5))]

    bounds_g = [
        (np.log(cfg['min_cholesky']), np.log(cfg['max_cholesky'])),
        (-cfg['max_cholesky'], cfg['max_cholesky']),
        (np.log(cfg['min_cholesky']), np.log(cfg['max_cholesky'])),
        (-cfg['max_cholesky'], cfg['max_cholesky']),
        (-cfg['max_cholesky'], cfg['max_cholesky']),
        (-cfg['max_cholesky'], cfg['max_cholesky']),
        (-cfg['max_cholesky'], cfg['max_cholesky']),
    ] + [(np.log(cfg['min_variance']), np.log(cfg['max_variance']))]*Q
    bounds_r = [(np.log(cfg['min_cholesky']), np.log(cfg['max_cholesky'])) if d
                else (-cfg['max_cholesky'], cfg['max_cholesky']) for d in DIAG]
    bounds = bounds_g + bounds_r
    res = minimize(obj.evaluate, init, jac=True, method='L-BFGS-B', bounds=bounds,
                   options=dict(maxiter=cfg['maxiter'], ftol=cfg['ftol'],
                                gtol=cfg['gtol'], maxls=50, maxcor=20))
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f'FA2-UN REML failed: {res.message}; iterations={res.nit}, objective={res.fun}. No fallback.')
    nll, G, R, beta, alpha, Lg, psi = obj.evaluate(res.x, False)
    Cg = K[np.ix_(trow, rows)] * G[tenv[:, None], env[None, :]]
    Cr = (trow[:, None] == rows[None, :]) * R[tenv[:, None], env[None, :]]
    genetic = beta[tenv] + Cg @ alpha
    phenotype = genetic + Cr @ alpha
    if not np.isfinite(phenotype).all():
        raise FloatingPointError('Nonfinite predictions')
    pred = phenotype*sd[tenv] + mu[tenv]
    gpred = genetic*sd[tenv] + mu[tenv]
    diagnostics = dict(
        nll=nll, iterations=int(res.nit), evaluations=int(res.nfev),
        max_abs_gradient=float(np.max(np.abs(res.jac))), message=str(res.message),
        boundary_parameters=int(sum(abs(x-lo)<1e-5 or abs(x-hi)<1e-5 for x,(lo,hi) in zip(res.x,bounds))),
        genetic_eigenvalues=np.linalg.eigvalsh(G).tolist(),
        residual_eigenvalues=np.linalg.eigvalsh(R).tolist(), G=G.tolist(), R=R.tolist(),
        FA2_Loadings=Lg.tolist(), FA2_Uniqueness=psi.tolist(),
        fixed_effects_standardized=beta.tolist(), scaler_mean=mu.tolist(),
        scaler_sd=sd.tolist(), n_markers=p,
        genetic_rank=2, genetic_structure='FA2: Lambda Lambda.T + diagonal Psi',
        residual_structure='UN')
    return trow, tenv, pred, gpred, diagnostics

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float); sy=np.std(y); sp=np.std(p); err=p-y
    r=np.corrcoef(y,p)[0,1] if min(sy,sp)>1e-14 else np.nan
    rho=spearmanr(y,p).statistic if min(sy,sp)>1e-14 else np.nan
    d=dict(Pearson=r,Spearman=rho,R2=1-np.mean(err**2)/sy**2 if sy>0 else np.nan,RMSE=np.sqrt(np.mean(err**2)),MAE=np.mean(abs(err)),Bias=err.mean(),AbsBias=abs(err.mean()),Observed_SD=sy,Predicted_SD=sp,SD_Ratio=sp/sy if sy>0 else np.nan)
    for pct in (10,20):
        k=max(1,int(np.ceil(len(y)*pct/100)))
        for side in ('Higher','Lower'):
            a=np.argsort(y if side=='Lower' else -y,kind='stable')[:k]; b=np.argsort(p if side=='Lower' else -p,kind='stable')[:k]
            d[f'Selection_Accuracy_Top{pct}_{side}']=len(set(a)&set(b))/k
    return d

def keys(df,fold_col):
    return sorted(zip(df.Repeat.astype(int),df.Sample_Index.astype(int),df.Sample_ID.astype(str),df.Environment.astype(str),df[fold_col].astype(int)))

def run(cfg,X,Y,ids,hashes):
    out=Path(cfg['out_dir']); out.mkdir(parents=True,exist_ok=True); parts=out/'fold_checkpoints'; parts.mkdir(exist_ok=True)
    identity=dict(config={k:v for k,v in cfg.items() if k not in ('reference_oof','reference_manifest','out_dir','data_dir','threads')},hashes=hashes,version='FA2_UN_1.0',numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    metadata=out/'settings.json'
    if metadata.exists() and json.loads(metadata.read_text(encoding='utf-8'))['Config_ID']!=signature: raise RuntimeError('Existing results incompatible; use new output directory')
    if not metadata.exists() and any(parts.iterdir()): raise RuntimeError('Checkpoint exists without settings; use new output directory')
    save_json(metadata,dict(Config_ID=signature,Dataset='Wheat599',Protocol='CV2',Method='MT-GBLUP_FA2_UN',genetic_covariance='FA2 rank 2: Lambda Lambda.T + diagonal Psi (11 parameters)',residual_covariance='UN (10 parameters)',identity=identity,Python=platform.python_version(),primary='Conditional phenotype prediction (G + R cross-covariance)',secondary='Fixed environment mean + genetic BLUP',threads=cfg['threads']))
    aa={}; manifest=[]
    for rep in range(1,cfg['repeats']+1):
        a,eligible,attempt=assignments(Y,cfg['folds'],cfg['seed']+(rep-1)*10000); aa[rep]=a
        for i,e in np.argwhere(np.isfinite(Y)):
            manifest.append(dict(Repeat=rep,Sample_Index=int(i),Sample_ID=str(ids[i]),Environment=ENVS[e],Test_Eligible=bool(eligible[i,e]),Test_Fold=int(a[i,e]) if eligible[i,e] else 0))
        log(f'Repeat {rep}: CV2 split accepted at seed offset {attempt}')
    mf=pd.DataFrame(manifest); eligible=mf[mf.Test_Eligible]; save_csv(out/'split_manifest.csv',mf)
    checks={}
    for field,col in [('reference_oof','Fold'),('reference_manifest','Test_Fold')]:
        path=cfg.get(field)
        if path:
            ref=pd.read_csv(path,dtype={'Sample_ID':str}); ref=ref[ref[col]>0]
            if keys(ref,col)!=keys(eligible,'Test_Fold'): raise RuntimeError(f'{field}: sample/environment/fold keys differ')
            checks[field]='MATCH'
        else: checks[field]='NOT_PROVIDED'
    preds=[]; audits=[]; covs=[]
    for rep,a in aa.items():
        for f in range(1,cfg['folds']+1):
            test=a==f; train=np.isfinite(Y)&~test; path=parts/f'R{rep:02d}_F{f:02d}.json'
            if path.exists():
                rec=json.loads(path.read_text(encoding='utf-8'))
                if rec['Config_ID']!=signature: raise RuntimeError('Checkpoint signature mismatch')
                log(f'R{rep} F{f}: resume')
            else:
                start=time.perf_counter(); i,e,p,g,d=fit_predict(X,Y,train,test,cfg)
                # Test truth accessed for scoring only after prediction is complete.
                records=[dict(Config_ID=signature,Protocol='CV2',Method='MT-GBLUP_FA2_UN',Repeat=rep,Fold=f,Sample_Index=int(r),Sample_ID=str(ids[r]),Environment=ENVS[t],Observed=float(Y[r,t]),Predicted=float(v),Predicted_Genetic=float(w),Context_Environments=';'.join(ENVS[j] for j in range(Q) if train[r,j]),N_Context_Environments=int(train[r].sum())) for r,t,v,w in zip(i,e,p,g)]
                rec=dict(Config_ID=signature,predictions=records,audit=dict(Repeat=rep,Fold=f,N_Train=int(train.sum()),N_Test=int(test.sum()),N_Training_Lines=int(train.any(1).sum()),N_Overlap=int((train&test).sum()),REML_Success=True,Seconds=time.perf_counter()-start,**d))
                save_json(path,rec); log(f'R{rep} F{f}: REML converged ({d["iterations"]} iterations), {rec["audit"]["Seconds"]:.1f}s')
            preds.extend(rec['predictions']); audit=rec['audit']; audits.append({k:v for k,v in audit.items() if k not in ('G','R')})
            for typ in ('G','R'):
                mat=np.array(audit[typ]); corr=mat/np.sqrt(np.outer(mat.diagonal(),mat.diagonal()))
                for i in range(Q):
                    for j in range(Q): covs.append(dict(Repeat=rep,Fold=f,Matrix=typ,Environment_1=ENVS[i],Environment_2=ENVS[j],Covariance=mat[i,j],Correlation=corr[i,j]))
    pred=pd.DataFrame(preds); expected=keys(eligible,'Test_Fold')
    if keys(pred,'Fold')!=expected: raise RuntimeError('OOF completeness or duplicate failure')
    save_csv(out/'oof_predictions.csv',pred); save_csv(out/'fold_reml_diagnostics.csv',pd.DataFrame(audits)); save_csv(out/'covariance_by_fold.csv',pd.DataFrame(covs))
    for col,suffix in [('Predicted',''),('Predicted_Genetic','_genetic')]:
        for group,name in [(['Repeat','Fold','Environment'],'fold_metrics_by_environment'),(['Repeat','Environment'],'repeat_metrics_by_environment')]:
            rows=[]
            for k,g in pred.groupby(group): rows.append(dict(zip(group,k),N_Test=len(g),**metrics(g.Observed,g[col])))
            tab=pd.DataFrame(rows); save_csv(out/(name+suffix+'.csv'),tab)
            if len(group)==2:
                summary=tab.groupby('Environment').agg(N_Repeats=('Repeat','nunique'),N_Test_Per_Repeat_mean=('N_Test','mean'),**{m+'_mean':(m,'mean') for m in METRICS},**{m+'_std':(m,'std') for m in METRICS}).reset_index()
                save_csv(out/('summary_by_environment'+suffix+'.csv'),summary)
                log(summary[['Environment','Pearson_mean','R2_mean','RMSE_mean']].to_string(index=False))
    save_json(out/'audit.json',dict(Config_ID=signature,Completed_Folds=len(audits),Expected_Folds=cfg['folds']*cfg['repeats'],OOF_Rows=len(pred),Expected_OOF_Rows=len(expected),Exact_OOF_Key_Check=True,Reference_Checks=checks,All_REML_Converged=True,Total_Training_Test_Overlap=sum(a['N_Overlap'] for a in audits),Upstream_Phenotype_Scaling='Unknown; source .Y values retained for evaluation',Interpretation='Phenotype prediction, not independently validated breeding value accuracy'))
    log(f'COMPLETE: {out}')

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--reference-oof'); parser.add_argument('--reference-manifest'); parser.add_argument('--threads',type=int); parser.add_argument('--maxiter',type=int); args=parser.parse_args(); cfg=CONFIG.copy()
    for k,v in vars(args).items():
        if v is not None: cfg[k]=v
    with threadpool_limits(limits=cfg['threads']):
        X,Y,ids,files=load_data(Path(cfg['data_dir'])); run(cfg,X,Y,ids,{p.name:sha(p) for p in files})
if __name__=='__main__': main()
