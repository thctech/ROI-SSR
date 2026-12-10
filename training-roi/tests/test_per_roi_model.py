import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import per_roi_model as m


class PerROIModelTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(50)
        self.F=rng.normal(size=(24,9))
        self.Y=rng.normal(size=(24,12))

    def test_exact_fit_matches_reference(self):
        fitted=m.fit_roi(self.F,self.Y,3,5)
        sx=StandardScaler().fit(self.F)
        px=PCA(n_components=3,random_state=42).fit(sx.transform(self.F))
        spx=StandardScaler().fit(px.transform(sx.transform(self.F)))
        sy=StandardScaler().fit(self.Y)
        py=PCA(n_components=5,random_state=42).fit(sy.transform(self.Y))
        spy=StandardScaler().fit(py.transform(sy.transform(self.Y)))
        W,b,alpha=m.original_trainer().fit_vectorized_ridge_cv(
            spx.transform(px.transform(sx.transform(self.F))),spy.transform(py.transform(sy.transform(self.Y))))
        expected=sy.inverse_transform(py.inverse_transform(spy.inverse_transform(
            spx.transform(px.transform(sx.transform(self.F[:2])))@W+b)))
        np.testing.assert_allclose(m.predict_roi(self.F[:2],fitted),expected,atol=1e-10)
        self.assertEqual(fitted['W'].shape,(3,5))
        np.testing.assert_array_equal(fitted['best_alphas'],alpha)

    def test_different_dimensions_are_preserved(self):
        a=m.fit_roi(self.F,self.Y,2,3)
        b=m.fit_roi(self.F,self.Y,7,8)
        self.assertEqual(a['W'].shape,(2,3))
        self.assertEqual(b['W'].shape,(7,8))
        self.assertEqual(m.predict_roi(self.F[:1],a).shape,(1,12))
        self.assertEqual(m.predict_roi(self.F[:1],b).shape,(1,12))

    def test_reject_invalid_rank(self):
        for kf,kp in ((10,5),(3,13),(0,2),(3,24)):
            with self.assertRaises(ValueError):
                m.fit_roi(self.F,self.Y,kf,kp)

    def test_assembly_rejects_overlap_and_missing_vertices(self):
        m.validate_assembly({'a':np.array([0,1]),'b':np.array([2,3])},4)
        for mapping in ({'a':np.array([0,1]),'b':np.array([1,2,3])},{'a':np.array([0,1])}):
            with self.assertRaises(ValueError):
                m.validate_assembly(mapping,4)

    def test_schema_requires_every_roi_configuration(self):
        with self.assertRaises(ValueError):
            m.validate_config(dict(schema=m.SCHEMA,num_features=3,assembly_rois=['a','b'],
                                   roi_configurations={'a':{'best_kf':2,'best_kp':3}}))

    def test_heterogeneous_model_roundtrip(self):
        fits={'a':m.fit_roi(self.F,self.Y[:,:6],2,3),'b':m.fit_roi(self.F,self.Y[:,6:],7,5)}
        config=dict(schema=m.SCHEMA,status='READY',num_features=3,output_vertices=4,assembly_rois=['a','b'],
                    roi_configurations={'a':dict(best_kf=2,best_kp=3),'b':dict(best_kf=7,best_kp=5)})
        arrays={'faces':np.array([[0,1,2],[1,2,3]])}
        for roi,ids in (('a',[0,1]),('b',[2,3])):
            arrays[roi+'__indices']=np.array(ids)
            arrays.update({roi+'__'+key:value for key,value in fits[roi].items()})
        model=m.PerROIModel(config,arrays)
        expected=np.vstack([m.predict_roi(self.F[:1],fits[r]).reshape(-1,3) for r in ('a','b')]).astype(np.float32)
        np.testing.assert_array_equal(model.predict_aligned(self.F[:1]),expected)
        with tempfile.TemporaryDirectory(dir=m.ROOT/'.internal',prefix='per_roi_test_') as directory:
            path=Path(directory);m.npz_save(path/'model_artifacts.npz',arrays)
            config['artifacts_sha256']=m.digest(path/'model_artifacts.npz');m.json_save(path/'config.json',config)
            loaded=m.PerROIModel.load(path)
            np.testing.assert_array_equal(loaded.predict_aligned(self.F[:1]),expected)
            config['roi_configurations']['b']['best_kf']=2
            with self.assertRaises(ValueError):
                m.PerROIModel(config,arrays)


if __name__=='__main__':
    unittest.main()
