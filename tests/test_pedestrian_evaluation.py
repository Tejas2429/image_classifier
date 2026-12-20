import unittest
import numpy as np
from PIL import Image
from evaluate_pedestrians import boxes_from_mask, iou, match
class PedestrianEvaluationTests(unittest.TestCase):
    def test_mask_boxes_and_iou(self):
        mask=np.zeros((5,6),dtype=np.uint8); mask[1:4,2:5]=1
        self.assertEqual(boxes_from_mask(Image.fromarray(mask)),[[2,1,5,4]])
        self.assertEqual(iou([0,0,2,2],[0,0,2,2]),1)
        self.assertEqual(iou([0,0,1,1],[2,2,3,3]),0)
    def test_duplicate_predictions_are_false_positives(self):
        gt=[[0,0,10,10],[20,20,30,30]]
        detections=[{'box':[0,0,10,10],'score':.9},{'box':[0,0,10,10],'score':.8}]
        self.assertEqual(match(detections,gt),(1,1,1))
if __name__=='__main__': unittest.main()
