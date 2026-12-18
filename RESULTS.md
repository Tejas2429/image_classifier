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
