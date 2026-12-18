import unittest
import numpy as np
import torch
from project import CLASSES, diagnosis, limited, make_model, transform
from PIL import Image

class PipelineTests(unittest.TestCase):
    def test_shapes_and_features(self):
        model=make_model(pretrained=False).eval()
        image=transform()(Image.new('RGB',(32,32)))
        with torch.no_grad(): output=model(image.unsqueeze(0))
        self.assertEqual(tuple(output.shape),(1,10))
        self.assertEqual(model.fc.in_features,512)
    def test_stratified_subset(self):
        labels=np.repeat(np.arange(10),20); idx=limited(np.arange(200),labels,50,42)
        self.assertEqual(len(idx),50); self.assertEqual(len(set(idx)),50)
        self.assertEqual(set(labels[idx]),set(range(10)))
    def test_diagnosis_uses_best_validation_loss(self):
        history=[dict(epoch=1,train_accuracy=.9,val_accuracy=.6,val_loss=.4),dict(epoch=2,train_accuracy=.2,val_accuracy=.2,val_loss=.9)]
        self.assertEqual(diagnosis(history)['assessment'],'possible overfitting')
        self.assertEqual(diagnosis(history)['best_epoch'],1)
if __name__=='__main__': unittest.main()
