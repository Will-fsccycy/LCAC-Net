# LCAC-Net

LCAC-Net classifies pediatric chest radiographs as **NORMAL** or **PNEUMONIA**. Its ResNet-50 backbone uses a Convolutional Block Attention Module (CBAM) in each bottleneck. During training, the network processes two views of the same radiograph. The second view receives local blur or noise in predefined left, central, and right strips. Both views then undergo the same geometric and photometric transformations and pass through the shared backbone.

The first view supplies the binary classification loss. A training-only projection head maps both views to embeddings for an instance-level contrastive loss (NT-Xent). At inference, a single radiograph passes through the backbone and diagnosis head. Grad-CAM visualizes which regions contribute to the pneumonia score.

![LCAC-Net architecture and paired-view generation](Figure_1_paired_views.png)

## Installation

Run the following commands on the GPU server from the directory containing `main.py`. The installation below targets Ubuntu, Python 3.12, and the [PyTorch 2.8.0 CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v280).

```bash
conda create -n lcac-net python=3.12 pip -y
conda activate lcac-net
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy pillow matplotlib scikit-learn tqdm
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python main.py --help
```

The CUDA check should end in `True` for GPU training. The default ImageNet initialization requires cached torchvision weights or internet access on the first run. If loading the weights fails, the code issues a warning and falls back to random initialization.

## Dataset

Use the pediatric chest radiographs released by [Kermany et al. on Mendeley Data](https://doi.org/10.17632/rscbjbr9sj.3). Supply an already prepared split with the following case-sensitive directory names. Place image files directly inside the class directories.

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The manuscript used the original 624-image test set (390 pneumonia and 234 normal) and a fixed, approximately 90:10 training/validation split of the remaining 5,232 radiographs. The loader reads the directories as supplied. Keep the same split across seeds. The exact training/validation file lists are outside this release.

## Train, evaluate, and generate Grad-CAM

Select `cbam_resnet50` to run LCAC-Net. This example uses the manuscript's batch size of 64 and contrastive loss weight of 0.5. The command-line defaults for these two settings are 16 and 0.1. The script selects a checkpoint using validation loss, evaluates it on the test set, and generates one pneumonia-class Grad-CAM overlay per test image.

```bash
SEED=42
python -u main.py \
  --models cbam_resnet50 --data-dir ./chest_xray \
  --output-dir "outputs/seed_${SEED}" --seed "$SEED" \
  --image-size 512 --batch-size 64 --learning-rate 1e-4 \
  --contrast-alpha 0.5 --contrast-temperature 0.2 --threshold 0.50 \
  --device cuda --num-workers 4 --generate-grad-cam --grad-cam-splits test
```

For repeated runs, change `SEED` and rerun the command. A separate output directory for each seed preserves its checkpoint, metrics, and heatmaps. `--threshold` is the pneumonia **classification** cutoff.

To regenerate test overlays from the seed-42 checkpoint without retraining:

```bash
python main.py --models cbam_resnet50 --data-dir ./chest_xray \
  --output-dir outputs/seed_42 --device cuda --image-size 512 \
  --grad-cam-only --grad-cam-splits test
```

## Outputs

For the example above, files are written under `outputs/seed_42/cbam_resnet50/`.

| Path | Contents |
| --- | --- |
| `best_model.pt`, `run_config.json` | Selected checkpoint, run settings, and training/validation class counts |
| `training_history.json`, `training_curves.png` | Epoch-level training and validation results |
| `test/test_metrics.json` | Accuracy, AUROC, per-class precision, recall and F1, and the confusion matrix |
| `test/auroc_curve.png`, `test/confusion_matrix.png` | Test-set evaluation plots |
| `gradcam/test/<class>/`, `gradcam/gradcam_manifest.csv` | Overlay PNGs grouped by true class, plus image paths, predictions, and pneumonia probabilities |

With pneumonia as the positive class, use `precision.PNEUMONIA`, `recall.PNEUMONIA` and `f1.PNEUMONIA` for precision, sensitivity and F1. Specificity is `recall.NORMAL`. The paper's Lung Focus Ratio (LFR) additionally requires numerical activation maps and reference lung-field masks. This release exports visualization overlays and a manifest and does not include the masks or an LFR evaluation script.

The [examples](examples/) directory contains five model-generated Grad-CAM overlays. Each filename records the predicted class and pneumonia probability.

<img src="examples/person15_virus_46_pred-PNEUMONIA_pneumonia-prob-0.9651.png" alt="Example pneumonia-class Grad-CAM overlay" width="360">
