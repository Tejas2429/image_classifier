# Detector model research and comparison

## Recommendation

Keep SSDLite 320 as the measured lightweight pedestrian baseline, and evaluate YOLO26n as the next candidate for a faster, broader object detector. YOLO26n is now integrated as an optional app detector; initial research and implementation checks used an isolated local environment under ignored `runs/`. The subsequent 20-image evaluation excludes the earlier 40 images, but is from the same dataset; evaluate on a new independently labeled dataset before choosing a final default. RF-DETR Nano is a promising Apache-2.0 alternative to benchmark separately. OWLv2 is an open-vocabulary option when users need text-specified objects, with different functionality and computational cost.

## Same pedestrian images, fixed operating point

All four models were run on the same 40 Penn-Fudan images and the same 93 mask-derived person annotations, confidence 0.35, IoU >= 0.50, CPU, 4 threads. The torchvision results are in `reports/pedestrian_baseline.json`; YOLO26n uses Ultralytics 8.4.250, 640 input size and default predictor settings with class restricted to person. YOLO results are in `reports/yolo26n_pedestrian_results.json`.

| Model | TP | Unmatched | Missed | Precision | Recall | F1 | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Faster R-CNN 320 | 92 | 39 | 1 | 70.2% | 98.9% | 82.1% | 87.7 |
| Faster R-CNN high-resolution | 92 | 86 | 1 | 51.7% | 98.9% | 67.9% | 503.1 |
| SSDLite 320 | 91 | 17 | 2 | 84.3% | 97.8% | 90.5% | 65.7 |
| YOLO26n | 93 | 31 | 0 | 75.0% | 100% | 85.7% | 47.0 |

Times use one pass per image after warmup. YOLO timing includes its prediction call (preprocessing, model and postprocessing); torchvision timing includes tensor conversion and model forward, but excludes our later output filtering. Neither includes file reading, weight loading or UI drawing. Because timing boundaries differ, comparisons are approximate. The two experiments were not interleaved and machine load may differ. Unmatched predictions can include unannotated people. Equal confidence thresholds do not necessarily mean equal operating points or calibrated scores. This is a small pedestrian-only check; it does not calculate mAP and is not a broad object-recognition benchmark. The candidate models' pretraining overlap with Penn-Fudan is unknown. The dataset has already been used for comparison and must not be described as a fresh final holdout.

## Research

* [YOLO26n](https://docs.ultralytics.com/tasks/detect/) is documented at 40.9 COCO box mAP50-95 and 2.4M parameters; Ultralytics software and model weights are AGPL-3.0 or an enterprise license, see [license](https://www.ultralytics.com/license). Review licensing before integration or distribution.
* [RF-DETR Nano](https://github.com/roboflow/rf-detr) is reported at 48.4 COCO box mAP50-95 and 30.5M parameters for the repository's listed checkpoint, with Apache-2.0 licensing for the nano model. Reported GPU latency is not this laptop's CPU latency; it has not been tested here.
* [OWL-ViT / OWLv2](https://huggingface.co/docs/transformers/tasks/zero_shot_object_detection) supports text-prompted categories. It was not evaluated here and cannot guarantee finding arbitrary objects.

Published COCO metrics, local pedestrian F1, and latency measured in differing runtimes are not interchangeable. Pick using accuracy, per-class failure cases, memory, latency, functionality and licensing, not a single score.
