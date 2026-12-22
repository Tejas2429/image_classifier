![ResNet-18 · Image classification and object detection](docs/project-banner.svg)

**What is in this image, and where is it?** The Streamlit app offers two ways to answer that question. Choose a model based on the output you need.

[Setup](#setup) · [Training](#run) · [CPU results](RESULTS.md) · [Detector comparison](#comparing-object-detectors)

| Task | Model | Output |
| --- | --- | --- |
| Classify a CIFAR-10 image | ResNet-18 with a trained classification head | One of ten labels and a 512-dimensional feature vector |
| Locate people and common objects | Pretrained Faster R-CNN MobileNet by default | Bounding boxes, labels, and confidence scores |

## CPU experiment

The [recorded four-epoch run](RESULTS.md) used a frozen backbone with 2,000 training images and 500 validation images. These results cover a **500-image test subset** only.

| Validation accuracy | Test accuracy | Test macro F1 |
| ---: | ---: | ---: |
| 66.4% | 65.8% | 65.14% |

## Setup

Run these commands in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch installation differs by operating system and GPU; see [official installation instructions](https://pytorch.org/get-started/locally/). CPU is supported; CUDA is selected automatically when available. An isolated environment avoids changing your existing Python installation.

Launch the app with `python -m streamlit run app.py`. The default detector downloads its weights on first use. To train your own classifier, follow the steps below.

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

## Comparing object detectors

The app supports the original Faster R-CNN 320, high-resolution Faster R-CNN, and SSDLite 320, all with COCO pretrained weights. Choose several detectors for side-by-side results and adjust the confidence threshold. Weights download the first time each model is selected. Published Torchvision COCO val2017 box mAP values are 22.8, 32.8, and 21.3 respectively; these are not measurements on your own images. See [Torchvision model results](https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection).

The high-resolution model trades additional computation for higher reported accuracy. SSDLite uses approximately 3.44 million parameters versus 19.39 million for either Faster R-CNN variant, but a smaller model does not guarantee faster inference on a given computer. All three use the COCO label set; they cannot detect arbitrary object types. They are pretrained models, not newly trained here. Confidence scores are not calibrated guarantees.

To benchmark model execution on your computer, use:

```powershell
python benchmark_detectors.py path/to/image.jpg --runs 3 --output runs/benchmark.json
```

This records first and warmed inference times with four CPU threads by default. It includes image-to-tensor conversion and model processing, excluding image decoding, weight loading, and rendering. A timing test is not an accuracy evaluation. Benchmark multiple representative images under the same conditions; use a separately labeled holdout dataset and detection metrics to compare accuracy. First use downloads weights; cached models consume memory.

For a repeatable multi-image timing check run `python benchmark_suite.py path/to/image1.jpg path/to/image2.jpg --runs 5 --threads 4`. The command saves per-image timings and predictions to `runs/suite_report.json`. This is not a labeled accuracy evaluation. The four-image laptop check and its limitations are documented in RESULTS.md.

## Labeled person-detection baseline

Download the Penn-Fudan dataset separately (see the [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html)) and place `PNGImages/` and `PedMasks/` under `data/PennFudanPed/`. Run `python evaluate_pedestrians.py`. This compares the three pretrained detectors on the same seeded 40-image sample using person precision/recall/F1 at confidence 0.35 and IoU 0.50. It does not train the models or compute mAP. The baseline result, limitations, and link to per-image JSON are in `RESULTS.md`.

## Optional YOLO26n detector

YOLO26n is an optional fourth detector. To use it in the same Python environment as the app, install the optional requirements and launch Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-yolo.txt
python -m streamlit run app.py
```

Select **YOLO26n (optional)** from Choose detectors. The first use downloads pretrained weights into the ignored `runs/` directory; an internet connection is needed for that download. The detector runs locally on CPU and retains the COCO class list. Without the optional package, other models continue to work and selecting YOLO reports how to install it. [Ultralytics licensing](https://www.ultralytics.com/license) describes the AGPL-3.0 and enterprise license options; review the applicable terms before distribution.

The benchmark tools use the three original detectors by default. Include YOLO explicitly, for example:

```powershell
python benchmark_detectors.py path/to/image.jpg --models fasterrcnn_320 ssdlite yolo26n
python benchmark_suite.py path/to/image1.jpg path/to/image2.jpg --models fasterrcnn_320 ssdlite yolo26n
python evaluate_pedestrians.py --models fasterrcnn_320 ssdlite yolo26n --per-site 10 --seed 22 --exclude-report reports/pedestrian_baseline.json --output runs/pedestrian_holdout.json
```

YOLO timing includes its predictor preprocessing, inference and postprocessing; Torchvision timing includes tensor conversion and model processing and excludes subsequent output filtering. App timings exclude model loading and rendering; timings are approximate and can vary with CPU load. See `RESULTS.md` and `MODEL_RESEARCH.md` for measurements and limitations.

## Research and project choices

**Problem:** classify an image into airplane, automobile, bird, cat, deer, dog, frog, horse, ship, or truck. CIFAR-10 has 60,000 32×32 color images; its official split is 50,000 training and 10,000 test images. This is a benchmark, not a general-purpose recognition system. [Dataset details](https://www.cs.toronto.edu/~kriz/cifar.html); [TensorFlow dataset card](https://www.tensorflow.org/datasets/catalog/cifar10).

**Considered:** (1) CNN from scratch: educational but needs substantial training; (2) pretrained ResNet-18: efficient transfer learning and inspectable embeddings; (3) vision transformer: powerful alternative but generally more compute-intensive. This implementation uses option 2; `--finetune` optionally trains the backbone too. With a frozen backbone, the pretrained weights are the feature extractor and the final linear layer learns the ten classes. [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

The downloaded data and pretrained weights require internet. The dataset is provided by its creators; review the [original dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) and any applicable rights before redistributing or commercial use. Test images are 32×32 and the model is not suitable for safety-critical decisions. The network resizes them to 64×64 for a practical CPU baseline; resizing adds no image detail.
