# Ship Detection in Aerial Imagery with Modified YOLO11n (`PHPC0`: `PConv` + P2–P4 Head)

This repository implements **PHPC0**, a modified **YOLO11n** architecture featuring **Pinwheel-shaped Convolution (`PConv`)** at **layer 0 (`P1/2`)** and a higher-resolution **detection head** (**P2, P3, P4**) for detecting ultra-dense small ships in the **SODA-A** aerial imagery dataset (class `ship`).

The modified `ultralytics/` package (v8.4.92) is bundled directly inside this repository, and [train.py](train.py) automatically imports the local `ultralytics` folder without relying on a global installation in `site-packages`.

---

## Final Results (`PHPC0` — Hyperparameter Tuned)

Trained for **100 epochs** from scratch (`batch=2`, `lr0=0.005`, `AdamW`, `imgsz=640`, `seed=42`) on an NVIDIA Tesla T4 GPU:

| Split | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | `max_det` | Latency / FPS* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Validation** (Best Fitness, Ep 100)** | **0.8570** | **0.8487** | **0.8528** | **0.8859** | **0.4492** | `3000` | — |
| **Test** (`best.pt`) | **0.8018** | **0.7763** | **0.7888** | **0.8405** | **0.4234** | `10000` | `97.48 ms` / `10.26 FPS` |

- **Training time (100 epochs, Tesla T4):** `3,539.68 s` (`58.99 min`) total (incl. evaluation) — avg. **`16.72 s/epoch`** (fastest `14.58 s`, slowest `27.12 s`).
- **Inference breakdown (Test, RTX 4060 Laptop GPU, `batch=16`):** Pre-process `3.98 ms` · Inference `46.34 ms` · Post-process `47.16 ms`.
- **Peak loss convergence (Ep 100):** Train `box=1.8210`, `cls=1.0331`, `dfl=1.0337` · Val `box=1.6083`, `cls=0.9143`, `dfl=0.9826`.
- **Comparison with the standard YOLO11n baseline:** see the table below.

### Comparison with YOLO11n (Test split)

| Model | `batch` / `lr0` | Parameters | mAP@50 | mAP@50-95 |
| :--- | :--- | ---: | ---: | ---: |
| YOLO11n baseline | `1` / `0.001` | `2,590,035` | `0.5893` | `0.1942` |
| `PHPC0` before tuning | `1` / `0.001` | `1,948,139` | `0.6594` | `0.2571` |
| **`PHPC0` after tuning (GS6, this repository)** | `2` / `0.005` | `1,948,139` | **`0.8405`** | **`0.4234`** |

- **Same settings (effect of the architecture):** `-24.8%` parameters, `+0.0701` (`+11.9%`) mAP@50 and `+0.0629` (`+32.4%`) mAP@50-95 over the baseline.
- **After hyperparameter tuning:** GS6 is the best `PHPC0` model. The baseline in this table uses the `1` / `0.001` settings, so the GS6 result should not be read as the effect of the architecture alone.

> *\*Test latency measured on NVIDIA GeForce RTX 4060 Laptop GPU.*  
> *\*\*Peak Val mAP@50 was `0.8865` at epoch 91 (`mAP@50-95: 0.4412`, `P: 0.8601`, `R: 0.8452`). The table reports epoch 100, selected by Ultralytics fitness (`0.1 × mAP50 + 0.9 × mAP50-95`).*

---

## Repository Structure

```text
.
├── dataset/
│   ├── dataset.yaml          # Dataset config (path resolves automatically)
│   ├── images/
│   │   ├── train/            # Training images (.jpg)
│   │   ├── val/              # Validation images (.jpg)
│   │   └── test/             # Test images (.jpg)
│   └── labels/
│       ├── train/            # YOLO labels (.txt)
│       ├── val/              # YOLO labels (.txt)
│       └── test/             # YOLO labels (.txt)
├── ultralytics/              # Bundled Ultralytics v8.4.92 with custom APConv / PConv
│   └── nn/
│       ├── modules/
│       │   ├── APConv.py     # PConv & asymmetric-padding block implementations
│       │   └── __init__.py   # Custom module exports
│       └── tasks.py          # Custom module registration in parse_model
├── train.py                  # Main training script (forces local ultralytics import)
├── train.yaml                # PHPC0 model architecture configuration
└── README.md
```

---

## Architecture (`PHPC0`)

| Attribute | Value (`imgsz=640`, verified from `best.pt`) |
| :--- | :--- |
| **Variant Name** | **`PHPC0`** |
| **Backbone Modification** | `PConv [64, 3, 2]` at **layer 0 (`P1/2`)** |
| **Detection Head (`from`)** | `[19, 22, 25]` |
| **Actual Output Strides** | **`[4, 8, 16]` (P2, P3, P4)** — P5 scale (`stride 32`) removed |
| **Scale (`n`)** | `depth=0.50`, `width=0.25`, `max_channels=1024` |
| **Layers / Total Modules** | `197` / `345` |
| **Parameters / GFLOPs** | `1,948,139` / `10.01` |
| **`best.pt` Size** | `4.17 MB` |

- Custom module **`PConv`** (`ultralytics/nn/modules/APConv.py`) applies four asymmetric zero-padding operations (`nn.ZeroPad2d`), horizontal `(1, k)` and vertical `(k, 1)` convolutions concatenated with `torch.cat`, and compression via `Conv(2×2, stride=1)`.
- No custom loss function modifications were made; `PConv` (along with `APBottleneck`, `APC2f`, `APC3`, `APC3k`, `APC3k2`) is exported in `ultralytics/nn/modules/__init__.py` and registered in `ultralytics/nn/tasks.py` (`parse_model`).
- *Note:* The comment on the last line of `train.yaml` still reads `# Detect(P3, P4, P5)`, while the actual output strides of `best.pt` are **`[4.0, 8.0, 16.0]` (P2, P3, P4)**.

---

## Dataset (`ship` — SODA-A Processed)

Processed subset of sliced aerial images from **SODA-A** containing a single class (`ship`) with ultra-dense small objects (avg. **310.3 objects/image**).

- **Dataset used in this research (Kaggle):** [fakhrellaz/soda-a-processed](https://www.kaggle.com/datasets/fakhrellaz/soda-a-processed)
- **Original source dataset:** [SODA-A](https://shaunyuan22.github.io/SODA/) (**CC BY-NC 4.0** — academic/non-commercial use only)

| Split | Images (`.jpg`) | Labels (`.txt`) | Total Bounding Boxes | Avg. Objects / Image |
| :--- | ---: | ---: | ---: | ---: |
| `train` | 240 (80%) | 240 | 71,819 | 299.2 |
| `val` | 30 (10%) | 30 | 9,922 | 330.7 |
| `test` | 30 (10%) | 30 | 11,352 | 378.4 |
| **Total** | **300 (100%)** | **300** | **93,093** | **310.3** |

- **Classes:** `nc: 1`, `names: {0: "ship"}`
- **Label format:** YOLO normalized bounding box (`class_id x_center y_center width height`), e.g. `0 0.296143 0.910554 0.016785 0.020254`.

### Changing / Using a Custom Dataset

1. **Replace files** in `dataset/images/{train,val,test}/` and `dataset/labels/{train,val,test}/` (matching base filenames, YOLO normalized `.txt`). Delete any old `*.cache` files in `dataset/labels/` so Ultralytics rescans the new data.
2. **Update [dataset/dataset.yaml](dataset/dataset.yaml):** set `nc` and `names` to match your classes. Leave `path:` omitted if data stays inside `dataset/`, or uncomment and set `path:` if stored elsewhere.
3. **Update `nc` in [train.yaml](train.yaml)** (line 8) to match `dataset.yaml`.
4. **Update `data=` in [train.py](train.py)** (optional) if `dataset.yaml` is moved outside `dataset/`.
5. **Adjust parameters if needed:** set `cache=False` for large datasets, tune `batch`/`workers` for your hardware, adjust `flipud`/`fliplr`/`degrees` if object orientation matters, and lower `max_det` back to `300` for sparser scenes.

---

## Training Parameters (Tuned `PHPC0`)

Hyperparameters used to produce the final tuned **`PHPC0`** model (with defaults in [train.py](train.py) noted where different):

| Group | Parameter | Tuned Value (`PHPC0`) |
| :--- | :--- | :--- |
| **Core** | `model` / `data` | `train.yaml` (`PHPC0`) / `dataset/dataset.yaml` |
| **Core** | `epochs` / `patience` | `100` / `50` (completed all 100 epochs) |
| **Core** | `batch` / `imgsz` | `2` / `640` |
| **Optimizer** | `optimizer` / `cos_lr` | `AdamW` / `False` |
| **Optimizer** | `lr0` / `lrf` | `0.005` / `0.01` |
| **Optimizer** | `weight_decay` / `momentum` | `0.0005` / `0.937` |
| **Augmentation** | `hsv_h` / `hsv_s` / `hsv_v` | `0.015` / `0.7` / `0.4` |
| **Augmentation** | `translate` / `scale` | `0.1` / `0.5` |
| **Augmentation** | `degrees` / `shear` / `perspective` | `0.0` / `0.0` / `0.0` |
| **Augmentation** | `flipud` / `fliplr` | `0.5` / `0.5` |
| **Augmentation** | `mosaic` / `close_mosaic` | `0.8` / `20` |
| **Augmentation** | `mixup` / `copy_paste` | `0.0` / `0.0` |
| **Misc** | `workers` / `cache` / `amp` | `2` (`8`) / `False` (`True`) / `True` |
| **Misc** | `seed` / `deterministic` / `pretrained` | `42` / `True` / `False` (*scratch*; `True` in `train.py`) |
| **Evaluation** | `max_det` (val / test) | `3000` / `10000` (raised from default `300` for dense ships) |

---

## Installation & Usage

```bash
git clone <YOUR_REPOSITORY_URL>
cd <REPOSITORY_FOLDER_NAME>

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install torch torchvision numpy pandas matplotlib pillow pyyaml psutil opencv-python polars tqdm requests ultralytics-thop
```

> Do **not** run `pip install ultralytics` — [train.py](train.py) automatically prepends this repository directory to `sys.path` and validates that `ultralytics` is imported from `./ultralytics/`.

Place the dataset files in `dataset/images/` and `dataset/labels/`, then start training:

```bash
python train.py
```

The script confirms the local import at startup:

```text
[INFO] Menggunakan ultralytics dari: ...\ultralytics\__init__.py
```

Outputs (`best.pt`, `last.pt`, `results.csv`, plots, `epoch_times.txt`, and `training_summary.txt`) are saved to `runs/detect/Coba/YOLO11n_L0_P2/`.

---

## Environment

| Component | Training (Kaggle Tesla T4) | `test` Evaluation (Local) |
| :--- | :--- | :--- |
| **GPU** | NVIDIA Tesla T4 | NVIDIA GeForce RTX 4060 Laptop GPU |
| **Python** | `3.12.13` | `3.12.6` |
| **PyTorch** | `2.10.0+cu128` | `2.6.0+cu124` |
| **CUDA / cuDNN** | `12.8` / `91002` | `12.4` |
| **Ultralytics** | `8.4.92` (`ultralytics-pconv` / bundled) | `8.4.92` (bundled locally) |
| **OS** | Kaggle (not recorded in logs) | Windows |

---

## License & Attribution

- The bundled `ultralytics/` codebase follows the **AGPL-3.0** license (`https://ultralytics.com/license`).
- The **Pinwheel-shaped Convolution (`PConv`)** module in `ultralytics/nn/modules/APConv.py` is based on Yang et al. (AAAI 2025) — [JN-Yang/PConv-SDloss-Data](https://github.com/JN-Yang/PConv-SDloss-Data) ([arXiv:2412.16986](https://arxiv.org/abs/2412.16986)).
- The processed dataset ([fakhrellaz/soda-a-processed](https://www.kaggle.com/datasets/fakhrellaz/soda-a-processed)) is derived from **SODA-A** ([https://shaunyuan22.github.io/SODA/](https://shaunyuan22.github.io/SODA/)), licensed under **CC BY-NC 4.0**.
- Prepared for thesis research and intellectual property (HKI) registration.

### Citations

```bibtex
@inproceedings{yang2025pinwheel,
  title={Pinwheel-shaped Convolution and Scale-based Dynamic Loss for Infrared Small Target Detection},
  author={Yang, Jiangnan and Liu, Shuangli and Wu, Jingjun and Su, Xinyu and Hai, Nan and Huang, Xueli},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={9},
  pages={9202--9210},
  year={2025}
}

@ARTICLE{SODA,
  author={Cheng, Gong and Yuan, Xiang and Yao, Xiwen and Yan, Kebing and Zeng, Qinghua and Xie, Xingxing and Han, Junwei},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  title={Towards Large-Scale Small Object Detection: Survey and Benchmarks},
  year={2023},
  volume={45},
  number={11},
  pages={13467-13488},
  doi={10.1109/TPAMI.2023.3289505}
}
```
