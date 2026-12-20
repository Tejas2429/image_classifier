# Initial CPU experiment

Run locally with `python project.py --huggingface --epochs 4 --train-limit 2000 --val-limit 500 --test-limit 500 --output runs/cpu_experiment` using the cached Hugging Face CIFAR-10 mirror, pretrained ResNet-18, frozen feature extractor, seed 42, and 64×64 inputs. This is a small experiment, not a full-data benchmark. The test subset was accessed for this experiment; use a fresh independent holdout for an unbiased final estimate after further tuning.

| Metric | Result |
|---|---:|
| Training images | 2,000 |
| Validation images | 500 |
| Test images | 500 |
| Selected epoch | 4 of 4 |
| Training accuracy at selected epoch | 75.4% |
| Validation accuracy at selected epoch | 66.4% |
| Test accuracy | 65.8% |
| Test macro F1 | 65.14% |

Validation loss fell from 1.241 to 0.967 across four epochs and the training–validation accuracy gap at the selected epoch was 9.0 percentage points. The predefined simple heuristic flags neither strong underfitting nor strong overfitting, but the gap suggests some generalization difference, and validation was still improving when training stopped. More epochs and a larger dataset are needed before drawing a reliable conclusion. A single held-out image was correctly classified as an automobile; that is a functionality check, not a measure of reliability.

Generated artifacts, including the checkpoint, feature vectors, curves and detailed report, are in `runs/cpu_experiment/` on this machine. They are excluded from Git because of their size. Three unit checks passed; inference and the shape of the exported 500×512 test feature matrix were verified. The interactive Streamlit UI and a full-data training run have not been verified.

## Initial object detector comparison

On the local Intel i5-1235U CPU, PyTorch CPU, four threads, one 810×1080 bus-and-pedestrians photograph from the [Ultralytics public sample assets](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg), three warmed runs per model, confidence threshold 0.35. Times include tensor conversion and model inference, exclude image decoding, loading, and drawing. They are medians from this short single-image check, not a performance benchmark across images. The image is not an independent labeled accuracy test.

| Model | Median warm inference | Published COCO box mAP | Parameters |
|---|---:|---:|---:|
| Faster R-CNN MobileNetV3 320 | 0.143 s | 22.8 | 19.39 million |
| Faster R-CNN MobileNetV3 high resolution | 0.804 s | 32.8 | 19.39 million |
| SSDLite MobileNetV3 320 | 0.099 s | 21.3 | 3.44 million |

Each detector identified the bus and multiple people in this example. High resolution was about 5.6 times slower than the 320 baseline on this run; its higher published COCO mAP does not prove it will perform better on a particular image. The timings varied in another run and are not guaranteed. The downloaded image and JSON timing records are locally stored under ignored `runs/`; they are not included in the repository. Published metrics come from [Torchvision](https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection). Test on a representative labeled dataset before selecting a model for real use.

## Four-image CPU check

The suite was rerun on the local Intel i5-1235U, CPU-only PyTorch 2.12.1 and torchvision 0.27.1, with four CPU threads, threshold 0.35 and five warmed runs for each of four images. Images: the public Ultralytics bus example plus astronaut, cat and coffee from scikit-image sample data. Timing includes RGB-to-tensor conversion and model forward/postprocessing; it excludes image decoding, initial loading, output filtering, visualization, and network transfer. P95 is an illustrative nearest-rank percentile over only 20 timings, not a production service-level measure.

| Model | Median across 20 runs | P95 across 20 runs |
|---|---:|---:|
| SSDLite 320 | 82.69 ms | 162.73 ms |
| Faster R-CNN 320 | 144.75 ms | 225.18 ms |
| Faster R-CNN high resolution | 673.37 ms | 993.47 ms |

All detected the main person, cat, cup and bus in their respective images. The high-resolution detector also returned a false positive `carrot` on the cat image (score 0.61). These four examples do not establish precision, recall, mAP or general accuracy. Confidence scores are model outputs, not reliable proof. The app was tested in the browser with the bus image; the separately reported suite runs use four threads, while the app's PyTorch process uses its own thread settings, so timings are not directly comparable. Full output with per-image predictions and samples is in ignored `runs/suite_report.json`. Re-run using `python benchmark_suite.py IMAGE1 IMAGE2 --runs 5 --threads 4`.

Recommended next work: evaluate all detectors against an independently labeled holdout with per-class AP, false positives and small-object recall; collect representative images and avoid leakage by splitting related photos by source; measure model size, peak memory and latency under realistic app workloads; then test a lightweight newer model and/or text-prompt detection in an isolated environment. Fine-tuning the detectors requires bounding-box annotations and separate train/validation/test sets; classifier training metrics cannot validate detection.
