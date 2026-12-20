import unittest
from unittest.mock import patch
import torch
from PIL import Image
from detect import detect_with_timing, load_detector

class DetectorTests(unittest.TestCase):
    def test_threshold_filters_detections_and_preserves_boxes(self):
        class FakeModel:
            def __call__(self, inputs):
                self.inputs=inputs
                return [{'labels':torch.tensor([1,2]),'scores':torch.tensor([0.8,0.2]),'boxes':torch.tensor([[1,2,3,4],[5,6,7,8]])}]
        model=FakeModel()
        with patch('detect.load_detector',return_value=(model,['background','person','dog'])):
            result=detect_with_timing(Image.new('RGB',(10,10)),0.35)
        self.assertEqual(len(result['detections']),1)
        self.assertEqual(result['detections'][0]['label'],'person')
        self.assertEqual(result['detections'][0]['box'],[1.,2.,3.,4.])
        self.assertGreaterEqual(result['inference_seconds'],0)
    def test_yolo_adapter_returns_labels_scores_and_boxes(self):
        class Boxes:
            cls=torch.tensor([0.,1.]); conf=torch.tensor([0.8,0.2]); xyxy=torch.tensor([[1,2,3,4],[5,6,7,8]])
        class Output:
            boxes=Boxes()
        class FakeYolo:
            def predict(self, **kwargs):
                self.kwargs=kwargs
                return [Output()]
        model=FakeYolo()
        with patch('detect.load_detector',return_value=(model,{0:'person',1:'dog'})):
            result=detect_with_timing(Image.new('RGB',(10,10)),0.35,'yolo26n')
        self.assertEqual(len(result['detections']),1)
        self.assertEqual(result['detections'][0]['label'],'person')
        self.assertEqual(result['detections'][0]['box'],[1.,2.,3.,4.])
        self.assertEqual(model.kwargs['conf'],0.35)
        self.assertEqual(model.kwargs['device'],'cpu')
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError): detect_with_timing(Image.new('RGB',(10,10)),1.1)
        with self.assertRaises(ValueError): load_detector('not-a-model')

if __name__=='__main__': unittest.main()
