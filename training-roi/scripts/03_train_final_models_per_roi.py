"""Fit separate final models from existing per-ROI CV optima. Never run a CV search."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

# Set before numerical imports; the CLI may override with --threads.
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from threadpoolctl import threadpool_limits
import per_roi_model as pm

ROOT=pm.ROOT
COUNTS=(3,4,5,6,7,9,11,13,15,17,19,21,23,24,26,28,30,32,34,36,38)
DEFAULT_OUTPUT=ROOT/'training-roi/Data/NewRun2/FinalModels_PerROI_v1'
BEST=ROOT/'training-roi/Data/NewRun2/CrossValidation/ROIBased/StatisticalShapeRegression/BestConfig'


def preflight(counts,best_dir=BEST):
    sys.path.insert(0,str(ROOT/'desktop-workstation'))
    from app.model.model_loader import DEFAULT_ASSEMBLY_ROIS
    data=ROOT/'training-baseline/Data'
    template=data/'Template/PelvisBonesMuscles'
    subject_path=data/'SubjectIDs.txt'
    all_ids=subject_path.read_text().split()
    if len(all_ids)!=484 or len(set(all_ids))!=484:
        raise ValueError('Expected original 484 unique IDs; do not substitute a different population')
    train_ids=all_ids[:384]
    files={subject_path,template/'TempPelvisBoneMuscles.ply',
        template/'FeatureSelectionProtocol/AllFeaturePoints.pp',
        template/'FeatureSelectionProtocol/FeatureSelectionIndexStrategies.txt',
        ROOT/'desktop-workstation/resources/models/roi_assembly_indices.npz',
        ROOT/'desktop-workstation/resources/template/template_faces.npy',
        ROOT/'desktop-workstation/app/model/model_loader.py',ROOT/'desktop-workstation/app/config.py',
        Path(__file__).resolve(),Path(pm.__file__),
        ROOT/'training-roi/scripts/02_train_final_models.py',
        ROOT/'training-baseline/SupportingTools/SupportingTools.py'}
    splits=ROOT/'training-roi/Data/NewRun2/CrossValidation/TrainTestSplits'
    validation=[]; min_fold_train=384
    for fold in range(10):
        tr_path=splits/f'TrainIDs_Fold_{fold}.txt'; va_path=splits/f'ValidIDs_Fold_{fold}.txt'
        tr=tr_path.read_text().split(); va=va_path.read_text().split()
        if len(tr)!=len(set(tr)) or len(va)!=len(set(va)) or set(tr)&set(va) or set(tr)|set(va)!=set(train_ids):
            raise ValueError(f'Fold {fold}: invalid/disjointness/population mismatch')
        validation.extend(va); files.update((tr_path,va_path))
        min_fold_train=min(min_fold_train,len(tr))
    if sorted(validation)!=sorted(train_ids):
        raise ValueError('10-fold validation coverage is not exactly once per training subject')
    mesh_paths=[data/'NormalizedStructures'/f'{sid}-NormalizedPelvicBoneMuscle.ply' for sid in train_ids]
    for path in mesh_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    files.update(mesh_paths)
    strategies=[[int(x.strip()) for x in line.split(',') if x.strip()]
                for line in (template/'FeatureSelectionProtocol/FeatureSelectionIndexStrategies.txt').read_text().splitlines() if line.strip()]
    if tuple(map(len,strategies))!=COUNTS:
        raise ValueError('Canonical 21 strategy ordering changed')
    for selected in strategies:
        if len(set(selected))!=len(selected) or min(selected)<0 or max(selected)>=38:
            raise ValueError('Invalid canonical strategy')
    rois=list(DEFAULT_ASSEMBLY_ROIS)
    with np.load(ROOT/'desktop-workstation/resources/models/roi_assembly_indices.npz',allow_pickle=False) as raw:
        indices={roi:raw[roi+'_indices'].copy() for roi in rois}
        for roi in rois:
            if int(raw[roi+'_count'])!=len(indices[roi]):
                raise ValueError(f'ROI count mismatch: {roi}')
    pm.validate_assembly(indices,17851)
    faces=np.load(ROOT/'desktop-workstation/resources/template/template_faces.npy',allow_pickle=False)
    if faces.shape!=(35734,3) or np.any(faces<0) or np.any(faces>=17851):
        raise ValueError('Invalid canonical faces')
    configs={}
    for n in counts:
        idx=COUNTS.index(n); path=Path(best_dir)/f'BestConfig_Strategy_{idx}.json'
        cv=json.loads(path.read_text())
        if cv['strategy_index']!=idx or cv['num_features']!=n or cv['num_folds']!=10 or set(cv['roi_configurations'])!=set(rois):
            raise ValueError(f'Incomplete/incompatible per-ROI CV optimum: {path}')
        for roi,c in cv['roi_configurations'].items():
            if not (1<=c['best_kf']<=min(min_fold_train-1,n*3) and 1<=c['best_kp']<=min(min_fold_train-1,len(indices[roi])*3)):
                raise ValueError(f'N{n}/{roi}: mathematically invalid PCA rank')
        configs[n]=(path,cv); files.add(path)
    # Use the same landmark reconstruction implementation as the original final trainer.
    sp=pm.original_trainer().sp
    mesh=sp.readMesh(str(template/'TempPelvisBoneMuscles.ply'))
    features=sp.readPointsFromPPFile(str(template/'FeatureSelectionProtocol/AllFeaturePoints.pp'))
    if np.asarray(mesh.vertices).shape!=(17851,3) or np.asarray(features).shape!=(38,3):
        raise ValueError('Unexpected canonical mesh/landmark dimensions')
    hashes={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.resolve()):pm.digest(p) for p in sorted(files)}
    # CV files are bound separately per strategy, so adding other Ns later remains resumable.
    common_hashes={k:v for k,v in hashes.items() if Path(k).name not in {f'BestConfig_Strategy_{i}.json' for i in range(21)}}
    recipe=dict(schema=pm.SCHEMA,training_subject_ids=train_ids,excluded_subject_ids=all_ids[384:],
                training_subject_count=384,feature_count=38,source_hashes=common_hashes,
                python=sys.version,packages={name:importlib.metadata.version(name) for name in
                    ('numpy','scipy','scikit-learn','trimesh','pymeshlab')})
    print(f'PREFLIGHT OK: 484 IDs; 384 training meshes; 100 external IDs excluded; 10 valid folds; {len(counts)} strategies; 7 ROIs.',flush=True)
    return dict(recipe=recipe,train_ids=train_ids,mesh_paths=mesh_paths,strategies=strategies,
                rois=rois,indices=indices,faces=faces,template=mesh,features=features,configs=configs)


def ensure_inputs(path,expected):
    if path.exists():
        if json.loads(path.read_text())!=expected:
            raise ValueError(f'Incompatible existing experiment, preserved: {path}. Use a NEW output folder.')
    else:
        pm.json_save(path,expected)


def train(args):
    context=preflight(args.counts,args.best_dir)
    if args.check_only:
        return
    output=args.output.resolve()
    # Prevent accidental replacement of the production models.
    forbidden=(ROOT/'training-roi/Data/NewRun2/FinalModels',ROOT/'desktop-workstation/resources',ROOT/'vr-backend/models')
    if any(output==p.resolve() or output.is_relative_to(p.resolve()) for p in forbidden):
        raise ValueError('Choose a separate experiment output folder, outside production models/resources')
    if output.exists() and any(output.iterdir()) and not (output/'Training_Recipe.json').exists():
        raise ValueError('Nonempty output is not a per-ROI experiment; choose a NEW folder')
    output.mkdir(parents=True,exist_ok=True)
    ensure_inputs(output/'Training_Recipe.json',context['recipe'])
    # Validate and skip complete models before loading the full mesh matrix.
    pending=[]
    for n in args.counts:
        cv_path,cv=context['configs'][n]
        expected=dict(training_recipe_sha256=pm.digest(output/'Training_Recipe.json'),
                      cv_config_sha256=pm.digest(cv_path),num_features=n,
                      selected_feature_indices=context['strategies'][COUNTS.index(n)])
        folder=output/f'N{n:02d}'
        ensure_inputs(folder/'Training_Inputs.json',expected)
        if (folder/'config.json').exists():
            model=pm.PerROIModel.load(folder)
            if model.config['training_inputs']!=expected:
                raise ValueError(f'Incompatible complete model: {folder}')
            print(f'N{n:02d}: complete model validated; skip',flush=True)
        else:
            pending.append((n,folder,expected,cv))
    if not pending:
        print('All requested final models are already valid.'); return
    sp=pm.original_trainer().sp
    subjects=np.empty((384,17851,3),dtype=np.float32)
    for i,path in enumerate(context['mesh_paths']):
        vertices=np.asarray(sp.readMesh(str(path)).vertices,dtype=np.float32)
        if vertices.shape!=(17851,3) or not np.isfinite(vertices).all():
            raise ValueError(f'Invalid normalized subject: {path}')
        subjects[i]=vertices
    for n,folder,expected,cv in pending:
        selected=expected['selected_feature_indices']
        bary_coords,bary_idxs=sp.computeBarycentricCoordinates(context['template'],context['features'][selected])
        dummy=sp.cloneMesh(context['template']); F=np.empty((384,n*3),dtype=np.float64)
        for i in range(384):
            dummy.vertices=subjects[i]
            F[i]=sp.reconstructPointsFromBaryCentric(dummy,bary_coords,bary_idxs).reshape(-1)
        arrays=dict(faces=context['faces'],bary_coords=bary_coords,bary_idxs=bary_idxs)
        for roi in context['rois']:
            c=cv['roi_configurations'][roi]; kf,kp=c['best_kf'],c['best_kp']
            shard=folder/'TrainingParts'/f'{roi}.npz'; marker=shard.with_suffix('.json')
            shard_inputs=dict(**expected,roi=roi,kf=kf,kp=kp)
            try:
                if marker.exists():
                    saved=json.loads(marker.read_text())
                    if saved['inputs']!=shard_inputs or pm.digest(shard)!=saved['sha256']:
                        raise ValueError(f'Invalid ROI checkpoint, preserved: {shard}')
                    with np.load(shard,allow_pickle=False) as raw:
                        fitted={key:raw[key] for key in raw.files}
                    print(f'N{n:02d}/{roi}: checkpoint validated; skip',flush=True)
                else:
                    tick=time.time(); print(f'N{n:02d}/{roi}: fitting Kf={kf}, Kp={kp}',flush=True)
                    Y=subjects[:,context['indices'][roi],:].reshape(384,-1).copy()
                    fitted=pm.fit_roi(F,Y,kf,kp)
                    pm.npz_save(shard,fitted)
                    pm.json_save(marker,dict(inputs=shard_inputs,sha256=pm.digest(shard)))
                    print(f'N{n:02d}/{roi}: saved in {time.time()-tick:.1f}s',flush=True)
                arrays[roi+'__indices']=context['indices'][roi]
                arrays.update({roi+'__'+key:value for key,value in fitted.items()})
            except Exception as ex:
                raise RuntimeError(f'N={n}, ROI={roi}, Kf={kf}, Kp={kp}: {type(ex).__name__}: {ex}') from ex
        config=dict(schema=pm.SCHEMA,status='READY',num_features=n,strategy_index=COUNTS.index(n),
                    output_vertices=17851,assembly_rois=context['rois'],selected_feature_indices=selected,
                    roi_configurations=cv['roi_configurations'],training_inputs=expected,
                    n_training_subjects=384,coordinate_unit='metres',
                    recipe='Original StandardScaler/PCA(random_state=42)/parameter scaling/vectorized 5-fold RidgeCV; exact Kf/Kp fit per ROI')
        pm.PerROIModel(config,arrays)  # fail before publishing a READY model if any shape is wrong
        artifact=folder/'model_artifacts.npz'; pm.npz_save(artifact,arrays)
        config['artifacts_sha256']=pm.digest(artifact)
        pm.json_save(folder/'config.json',config)  # READY marker is written last
        pm.PerROIModel.load(folder)
        print(f'N{n:02d}: final independent per-ROI model READY: {folder}',flush=True)
    print('Requested model training complete. No production model/app was modified.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts',nargs='+',type=int,choices=COUNTS,default=list(COUNTS))
    parser.add_argument('--best-dir',type=Path,default=BEST)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--check-only',action='store_true',help='Validate real inputs; do not fit or write models')
    args=parser.parse_args()
    if args.threads<1 or len(set(args.counts))!=len(args.counts):
        parser.error('threads must be positive; counts must be unique')
    with threadpool_limits(limits=args.threads):
        train(args)


if __name__=='__main__':
    main()
