# Image classification: from dataset to neural network

A reproducible CIFAR-10 image classification project using a pretrained ResNet-18 convolutional neural network. It downloads the data, creates a stratified validation split, trains a classifier, extracts 512-dimensional learned features, evaluates the best validation checkpoint, and provides a prediction CLI and Streamlit demo.

## Research and project choices

**Problem:** classify an image into airplane, automobile, bird, cat, deer, dog, frog, horse, ship, or truck. CIFAR-10 has 60,000 32Ã—32 color images; its official split is 50,000 training and 10,000 test images. This is a benchmark, not a general-purpose recognition system. [Dataset details](https://www.cs.toronto.edu/~kriz/cifar.html); [TensorFlow dataset card](https://www.tensorflow.org/datasets/catalog/cifar10).

**Considered:** (1) CNN from scratch: educational but needs substantial training; (2) pretrained ResNet-18: efficient transfer learning and inspectable embeddings; (3) vision transformer: powerful alternative but generally more compute-intensive. This implementation uses option 2; `--finetune` optionally trains the backbone too. With a frozen backbone, the pretrained weights are the feature extractor and the final linear layer learns the ten classes. [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

**Process:** acquire official data â†’ inspect labels and class balance â†’ stratified training/validation split â†’ resize and normalize; apply horizontal flips only during training â†’ pretrained convolutional layers learn spatial representations â†’ average pooling gives 512 features â†’ linear classifier predicts logits â†’ cross-entropy and AdamW train the head â†’ choose the checkpoint with lowest validation loss and early stop â†’ compare train and validation curves â†’ evaluate once on held-out test data â†’ export metrics, confusion matrix, features and inference interface.

The downloaded data and pretrained weights require internet. The dataset is provided by its creators; review the [original dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) and any applicable rights before redistributing or commercial use. Test images are 32Ã—32 and the model is not suitable for safety-critical decisions. The network resizes them to 64Ã—64 for a practical CPU baseline; resizing adds no image detail.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch installation differs by operating system and GPU; see [official installation instructions](https://pytorch.org/get-started/locally/). CPU is supported; CUDA is selected automatically when available. An isolated environment avoids changing your existing Python installation.

## Run

```powershell
# Quick real-data experiment; downloads approximately 162 MiB of data and pretrained weights
python project.py --epochs 4 --train-limit 2000 --val-limit 500 --test-limit 500 --output runs/cpu_experiment

# Full dataset: 45,000 training, 5,000 validation, 10,000 test images
python project.py --epochs 10 --output runs/default

# Optional end-to-end fine-tuning (much slower, and may require lower learning rate)
python project.py --finetune --lr 0.0001 --output runs/finetune

python predict.py path/to/image.jpg --checkpoint runs/default/best.pt
python -m streamlit run app.py
python -m unittest discover -s tests
```

Use a separate `--output` per experiment. Default learning rate and thresholds are starting points, not promises of performance. Compare configurations on validation only; reserve the official test split for the final chosen configuration. Small `--test-limit` runs are pipeline checks, not benchmark scores. Randomly chosen subset indices are saved for audit and are stratified by label. Change `--seed`, limits, epochs, batch size, or patience with CLI arguments (`python project.py --help`). Full CPU runs can take a long time.

## Outputs

- `best.pt`: checkpoint selected solely by minimum validation loss.
- `history.csv`, `learning_curves.png`: accuracy and loss per epoch; training scores use the same non-augmented preprocessing as validation.
- `report.json`: settings, sample counts, test loss and accuracy, per-class precision/recall/F1, macro F1, confusion matrix and cautious fit assessment.
- `test_embeddings.npz`: each test image's 512 learned features, true labels, and predicted labels. `split_indices.npz` records the selected original dataset indices in the same test order.

## Reading the result

Low train and validation accuracy can indicate underfitting; high training accuracy with much lower validation accuracy can indicate overfitting. A small gap alone does not prove good generalization. The automatic report flags training and validation accuracy both below 60% or a train-minus-validation gap above 15 percentage points at the best validation-loss epoch. These arbitrary heuristics depend on the task, baseline, sample size and training stage; interpret them alongside both loss curves and the per-class results. A small or early run does not establish the final model's fit. See [scikit-learn's discussion](https://scikit-learn.org/stable/modules/learning_curve.html).

Seeds are recorded, but identical results across hardware or library versions are not guaranteed. See [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html). Confidence scores need calibration and do not identify out-of-distribution images. The model always chooses among the ten classes. Treat checkpoints as trusted files only.

## Next steps

Evaluate the full-data baseline, inspect confused categories and misclassified examples, try multiple seeds and fine-tuning, compare with a CNN trained from scratch, assess calibration and dataset shift, and document results before deployment. The project can be uploaded to your GitHub repository once you provide it; data, checkpoints and generated results are excluded from Git by default.

If the torchvision download is slow, install `datasets>=4,<5` and add `--huggingface` to use the [Hugging Face CIFAR-10 mirror](https://huggingface.co/datasets/uoft-cs/cifar10). Both sources retain their own original row indices; do not mix index files between sources.

## People and common objects in the app

The main app uses torchvision's pretrained Faster R-CNN MobileNet detector, trained on COCO categories including person. Its weights download on first use (about 74 MiB) and are cached by PyTorch. It draws boxes and reports detected objects above a 35% confidence threshold; a missing detection does not prove an object is absent. The original ten-class CIFAR-10 classifier remains accessible in the app as an experimental option; it cannot recognize a person and should not be used for images outside its categories. Detection is a separate pretrained model, not a newly trained extension of the CIFAR-10 classifier. See [torchvision model documentation](https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection).
