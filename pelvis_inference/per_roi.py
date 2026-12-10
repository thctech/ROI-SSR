"""Frozen per-ROI runtime, using the verified final-model reconstruction recipe."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
SCHEMA = 'roi_ssr_individual_components_v1'
PARAMETERS = ('scaler_F_mean','scaler_F_scale','pca_F_components','pca_F_mean',
    'scaler_param_f_mean','scaler_param_f_scale','scaler_Y_mean','scaler_Y_scale',
    'pca_Y_components','pca_Y_mean','scaler_param_Y_mean','scaler_param_Y_scale',
    'W','intercept','best_alphas')

def default_models_directory(app_root):
    override = os.environ.get('PELVIS_ROI_MODELS_DIR')
    if override:
        return Path(override).expanduser().resolve()
    app_root = Path(app_root)
    candidates = [
        Path(getattr(sys, '_MEIPASS', app_root)) / 'resources/models/per_roi_models',
        Path(getattr(sys, '_MEIPASS', app_root)) / 'models/per_roi_models',
        app_root / 'resources/models/per_roi_models',
        app_root / 'models/per_roi_models',
        Path(sys.executable).parent / 'models/per_roi_models',
        app_root.parent / 'training-roi/Data/NewRun2/FinalModels_PerROI_v1',
    ]
    return next((p for p in candidates if p.is_dir()), candidates[-1])

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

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


