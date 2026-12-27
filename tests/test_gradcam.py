"""Unit checks for native-grid restoration and zero-evidence overlays."""
import unittest
import numpy as np
from PIL import Image
from brain_mri.gradcam import _restore_cam,heatmap_images
from brain_mri.imaging import preprocess
from brain_mri import CLF_SIZE

class GradCAMGeometryTests(unittest.TestCase):
    def test_native_geometry(self):
        image=Image.fromarray(np.full((72,140),145,dtype=np.uint8))
        _,geo=preprocess(image,CLF_SIZE)
        heat=_restore_cam(np.ones((4,4),dtype=np.float32),geo)
        self.assertEqual(heat.shape,(72,140))
        np.testing.assert_allclose(heat,1.0)
    def test_zero_evidence_preserves_mri(self):
        image=Image.fromarray(np.full((32,64),200,dtype=np.uint8))
        _,overlay=heatmap_images(image,np.zeros((32,64),dtype=np.float32))
        self.assertEqual(overlay.size,image.size)
        self.assertTrue(np.array_equal(np.asarray(overlay),np.full((32,64,3),255,dtype=np.uint8)))
    def test_distinct_evidence_colors(self):
        image=Image.fromarray(np.full((2,2),100,dtype=np.uint8))
        cam=np.array([[0.,0.2],[0.8,1.]],dtype=np.float32)
        heat,overlay=heatmap_images(image,cam)
        self.assertEqual(heat.size,(2,2))
        self.assertNotEqual(heat.getpixel((0,0)),heat.getpixel((1,1)))
        self.assertEqual(overlay.getpixel((0,0)),(255,255,255))

if __name__=="__main__":unittest.main()
