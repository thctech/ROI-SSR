"""Isolated per-ROI model format. No production model or app state is changed."""
from __future__ import annotations
import importlib.util
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
SCHEMA='roi_ssr_individual_components_v1'
PARAMETERS=('scaler_F_mean','scaler_F_scale','pca_F_components','pca_F_mean',
    'scaler_param_f_mean','scaler_param_f_scale','scaler_Y_mean','scaler_Y_scale',
    'pca_Y_components','pca_Y_mean','scaler_param_Y_mean','scaler_param_Y_scale',
    'W','intercept','best_alphas')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def json_save(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8'); temp.replace(path)


def npz_save(path,arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


@lru_cache(maxsize=1)
def original_trainer():
    sys.path.insert(0,str(ROOT/'training-baseline'))
    path=ROOT/'training-roi/scripts/02_train_final_models.py'
    spec=importlib.util.spec_from_file_location('original_roi_final_trainer',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def fit_roi(features,structure,kf,kp):
    """Original exact-dimensional final training recipe, independently per ROI."""
    F=np.asarray(features); Y=np.asarray(structure)
    if F.ndim!=2 or Y.ndim!=2 or len(F)!=len(Y) or not np.isfinite(F).all() or not np.isfinite(Y).all():
        raise ValueError('Training arrays must be finite 2D matrices with matching subjects')
    if not (1<=kf<=min(len(F)-1,F.shape[1]) and 1<=kp<=min(len(Y)-1,Y.shape[1])):
        raise ValueError(f'Invalid PCA dimensions Kf={kf}, Kp={kp}, F={F.shape}, Y={Y.shape}')
    sx=StandardScaler().fit(F); x=sx.transform(F)
    px=PCA(n_components=kf,random_state=42).fit(x)
    spx=StandardScaler().fit(px.transform(x)); latent_x=spx.transform(px.transform(x))
    sy=StandardScaler().fit(Y); y=sy.transform(Y)
    py=PCA(n_components=kp,random_state=42).fit(y)
    spy=StandardScaler().fit(py.transform(y)); latent_y=spy.transform(py.transform(y))
    W,b,alphas=original_trainer().fit_vectorized_ridge_cv(latent_x,latent_y)
    return dict(scaler_F_mean=sx.mean_,scaler_F_scale=sx.scale_,
        pca_F_components=px.components_,pca_F_mean=px.mean_,
        scaler_param_f_mean=spx.mean_,scaler_param_f_scale=spx.scale_,
        scaler_Y_mean=sy.mean_,scaler_Y_scale=sy.scale_,pca_Y_components=py.components_,pca_Y_mean=py.mean_,
        scaler_param_Y_mean=spy.mean_,scaler_param_Y_scale=spy.scale_,W=W,intercept=b,best_alphas=alphas)


def predict_roi(aligned_features,arrays):
    x=(np.asarray(aligned_features)-arrays['scaler_F_mean'])/arrays['scaler_F_scale']
    x=(x-arrays['pca_F_mean'])@arrays['pca_F_components'].T
    x=(x-arrays['scaler_param_f_mean'])/arrays['scaler_param_f_scale']
    y=(x@arrays['W']+arrays['intercept'])*arrays['scaler_param_Y_scale']+arrays['scaler_param_Y_mean']
    y=y@arrays['pca_Y_components']+arrays['pca_Y_mean']
    return y*arrays['scaler_Y_scale']+arrays['scaler_Y_mean']


def validate_assembly(indices,vertex_count):
    if not indices or vertex_count<1:
        raise ValueError('Empty assembly')
    values=np.concatenate([np.asarray(v) for v in indices.values()])
    if not np.issubdtype(values.dtype,np.integer) or not np.array_equal(np.sort(values),np.arange(vertex_count)):
        raise ValueError('ROI indices must cover every vertex once without overlaps')


def validate_config(config):
    if config.get('schema')!=SCHEMA:
        raise ValueError('Not an independent per-ROI model; old shared models are not accepted')
    rois=config.get('assembly_rois',[]); configs=config.get('roi_configurations',{})
    if not rois or len(rois)!=len(set(rois)) or set(rois)!=set(configs):
        raise ValueError('Missing or unexpected ROI configuration')
    n=config.get('num_features',0)
    if n<3:
        raise ValueError('Need at least 3 landmarks')
    for roi in rois:
        c=configs[roi]
        if not (1<=c.get('best_kf',0)<=n*3 and c.get('best_kp',0)>=1):
            raise ValueError(f'Invalid components for {roi}')


class PerROIModel:
    def __init__(self,config,arrays):
        validate_config(config)
        self.config=config; self.arrays=arrays
        self.n=int(config['num_features']); self.vertex_count=int(config['output_vertices'])
        self.rois=config['assembly_rois']; self.faces=np.asarray(arrays['faces'])
        self.indices={r:np.asarray(arrays[r+'__indices']) for r in self.rois}
        validate_assembly(self.indices,self.vertex_count)
        if self.faces.ndim!=2 or self.faces.shape[1]!=3 or not np.issubdtype(self.faces.dtype,np.integer) or np.any(self.faces<0) or np.any(self.faces>=self.vertex_count):
            raise ValueError('Invalid face topology')
        self.parts={r:{key:arrays[r+'__'+key] for key in PARAMETERS} for r in self.rois}
        reference=None
        for roi,p in self.parts.items():
            c=config['roi_configurations'][roi]; kf,kp=c['best_kf'],c['best_kp']; dim=3*len(self.indices[roi])
            shapes=dict(scaler_F_mean=(3*self.n,),scaler_F_scale=(3*self.n,),pca_F_components=(kf,3*self.n),
                pca_F_mean=(3*self.n,),scaler_param_f_mean=(kf,),scaler_param_f_scale=(kf,),
                scaler_Y_mean=(dim,),scaler_Y_scale=(dim,),pca_Y_components=(kp,dim),pca_Y_mean=(dim,),
                scaler_param_Y_mean=(kp,),scaler_param_Y_scale=(kp,),W=(kf,kp),intercept=(kp,),best_alphas=(kp,))
            for key,expected in shapes.items():
                if p[key].shape!=expected or not np.isfinite(p[key]).all():
                    raise ValueError(f'{roi}/{key}: expected {expected}, found {p[key].shape}')
                if key.endswith('_scale') and np.any(p[key]<=0):
                    raise ValueError(f'{roi}/{key}: invalid scale')
            if reference is None:
                reference=p['scaler_F_mean']
            elif not np.array_equal(reference,p['scaler_F_mean']):
                raise ValueError('ROIs were fitted with different feature training data')
        self.reference=reference.reshape(self.n,3)

    @classmethod
    def load(cls,folder):
        folder=Path(folder)
        config=json.loads((folder/'config.json').read_text())
        if config.get('status')!='READY' or digest(folder/'model_artifacts.npz')!=config.get('artifacts_sha256'):
            raise ValueError(f'Incomplete/corrupted model: {folder}')
        with np.load(folder/'model_artifacts.npz',allow_pickle=False) as raw:
            arrays={key:raw[key] for key in raw.files}
        return cls(config,arrays)

    def predict_aligned(self,features):
        F=np.asarray(features).reshape(1,-1)
        if F.shape!=(1,self.n*3) or not np.isfinite(F).all():
            raise ValueError('Wrong aligned feature dimension')
        full=np.empty((self.vertex_count,3),dtype=np.float32)  # same assembly precision as both apps
        for roi in self.rois:
            full[self.indices[roi]]=predict_roi(F,self.parts[roi]).reshape(-1,3)
        if not np.isfinite(full).all():
            raise ValueError('Nonfinite prediction')
        return full

    def predict(self,points_m,mode='GUI'):
        """Return metres in the original input coordinate basis, never fit to GT."""
        if mode not in ('GUI','VR'):
            raise ValueError('Mode must be GUI or VR')
        points=np.asarray(points_m,float)
        if points.shape!=(self.n,3) or not np.isfinite(points).all():
            raise ValueError('Wrong input landmark shape')
        sys.path.insert(0,str(ROOT/'desktop-workstation'))
        from app.model.preprocessing import find_optimal_rigid_alignment,auto_correct_bilateral_pairs
        aligned,rotation,translation,orientation=find_optimal_rigid_alignment(points,self.reference)
        corrected=[]
        if mode=='GUI':
            fixed,corrected,did_swap=auto_correct_bilateral_pairs(points,self.reference,aligned)
            if did_swap:
                aligned,rotation,translation,orientation=find_optimal_rigid_alignment(fixed,self.reference)
        full=self.predict_aligned(aligned.reshape(1,-1))
        restored=((full-translation)@rotation)@orientation
        if mode=='VR':
            if np.any(restored < -2.) or np.any(restored > 2.):
                raise ValueError('VR prediction exceeds existing server bounds [-2,2] metres')
            # Server JSON export rounds metre coordinates to six decimals.
            restored=np.array([round(float(v),6) for v in restored.ravel()]).reshape(-1,3)
        return restored,dict(mode=mode,corrected_bilateral_pairs=corrected,
            alignment_rotation=rotation.tolist(),alignment_translation_m=translation.tolist(),orientation=orientation.tolist())
