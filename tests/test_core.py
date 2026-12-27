"""Offline unit and integration tests using synthetic test data only."""
import io
import unittest
import zipfile
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from brain_mri.imaging import read_upload, preprocess, restore_mask, overlay, to_gif, letterbox, normalize
from brain_mri.inference import analyze
from brain_mri import CLASSES
from brain_mri.refine import tta_transforms,apply_transform,refine_mask

def sample():
    a=np.zeros((80,120),dtype=np.uint8); a[20:60,30:90]=170
    return Image.fromarray(a)
def data(im):
    b=io.BytesIO(); im.save(b,format="PNG"); return b.getvalue()

class FakeModel:
    """Test double only; never used by the UI or model loader."""
    def __init__(self,mode): self.mode=mode; self.calls=0
    def predict(self,x,verbose=0):
        self.calls+=len(x)
        if self.mode=="classification":
            return np.tile([5,1,0,-3],(len(x),1))
        if self.mode=="normal":
            return np.tile([0,0,0,8],(len(x),1))
        out=np.zeros((len(x),256,256,1),dtype=np.float32)
        out[:,100:150,100:150,0]=1
        return out

class CoreTests(unittest.TestCase):
    def test_zip_order_and_corrupt_input(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z:
            z.writestr("slice10.png",data(sample())); z.writestr("slice2.png",data(sample()))
            z.writestr("unreadable.jpg","broken"); z.writestr("ignored.txt","ignore")
        slices,skipped=read_upload(b.getvalue(),"scan.zip")
        self.assertEqual([s.name for s in slices],["slice2.png","slice10.png"])
        self.assertEqual(skipped,["unreadable.jpg"])
    def test_mask_geometry(self):
        im=sample(); x,g=preprocess(im,256,True)
        self.assertEqual(x.shape,(256,256,1))
        p=x>0; mask=restore_mask(p.astype(np.float32),g,.5)
        truth=np.asarray(im)>0
        self.assertEqual(mask.shape,truth.shape)
        self.assertGreater(np.logical_and(mask,truth).sum()/np.logical_or(mask,truth).sum(),.97)
        self.assertEqual(overlay(im,mask).size,im.size)
    def test_16bit(self):
        a=np.zeros((32,32),dtype=np.uint16); a[8:24,8:24]=2000
        b=normalize(Image.fromarray(a))
        self.assertEqual(np.asarray(b).max(),255)
        self.assertEqual(np.asarray(b)[0,0],0)
    def test_inference_and_gate(self):
        slices,_=read_upload(data(sample()),"scan.png")
        clf,seg=FakeModel("classification"),FakeModel("segmentation")
        args=(clf,seg,{"temperature":1.},{"threshold":.5})
        rs,p,t=analyze(slices,args)
        self.assertEqual(rs[0]["prediction"],"glioma")
        self.assertEqual(rs[0]["mask"].shape,(80,120))
        self.assertEqual(seg.calls,1)
        self.assertAlmostEqual(float(p.sum()),1.,places=5)
        normal=FakeModel("normal")
        rs,p,t=analyze(slices,(normal,seg,{"temperature":1.},{"threshold":.5}))
        self.assertIsNone(rs[0]["mask"])
        self.assertEqual(seg.calls,1)
        rs,p,t=analyze(slices,(normal,seg,{"temperature":1.},{"threshold":.5}),segment_all=True)
        self.assertIsNotNone(rs[0]["mask"])
        self.assertEqual(seg.calls,2)
    def test_refinement(self):
        x=np.arange(32).reshape(1,4,8,1)
        for t in tta_transforms("flip4"):
            np.testing.assert_array_equal(apply_transform(apply_transform(x,t),t),x)
        mask=np.zeros((32,32),dtype=bool)
        mask[4:20,4:20]=True; mask[8:10,8:10]=False; mask[30,30]=True
        result=refine_mask(mask,"small_02_fill")
        self.assertTrue(result[8,8])
        self.assertFalse(result[30,30])
        self.assertEqual(result.sum(),256)
    def test_export(self):
        gif=to_gif([sample(),overlay(sample(),np.asarray(sample())>0)])
        im=Image.open(io.BytesIO(gif)); self.assertEqual(im.format,"GIF"); self.assertEqual(im.n_frames,2)
    def test_invalid_upload(self):
        with self.assertRaises(ValueError): read_upload(b"123","scan.exe")
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z: z.writestr("notes.txt","no images")
        with self.assertRaises(ValueError): read_upload(b.getvalue(),"empty.zip")

if __name__=="__main__": unittest.main()
