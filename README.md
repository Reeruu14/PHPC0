# Ship Detection in Aerial Imagery with Modified YOLO11n (`PHPC0`: `PConv` + P2–P4 Head)

This repository contains the implementation of **PHPC0** — a modified **YOLO11n** architecture featuring **Pinwheel-shaped Convolution (`PConv`)** at **layer 0 (`P1/2`)** and a shifted **detection head** operating at higher spatial resolutions (**P2, P3, P4**) — designed to detect ultra-dense small ship objects in the **SODA-A** aerial imagery dataset (class `ship`).

The modified `ultralytics/` package is bundled directly inside this repository, and [train.py](train.py) is configured to automatically import the local `ultralytics` package without relying on a global installation in `site-packages`.

---

## Key Results Summary (`PHPC0`)

| Configuration | `batch` | `lr0` | Params | GFLOPs | Val mAP@50 | Val mAP@50-95 | Test mAP@50 (`max_det=10000`) | Test mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PHPC0** (Default HP) | 1 | 0.001 | 1,948,139 | 10.01 | 0.7751 | 0.3120 | 0.6594 | 0.2571 |
| **PHPC0 — GS6** (Best Final) | **2** | **0.005** | **1,948,139** | **10.01** | **0.8859*** | **0.4492** | **0.8405** | **0.4234** |

> *\*The peak Val mAP@50 for `PHPC0 — GS6` was reached at epoch 91 at **0.8865** (mAP@50-95: `0.4412`). Values in the table correspond to the best epoch selected by Ultralytics fitness (`0.1 × mAP50 + 0.9 × mAP50-95`), which is epoch 100.*
>
> *For reference, standard YOLO11n (`2,590,035` parameters, `6.44` GFLOPs, P3–P5 head) achieved Val mAP@50 `0.6216` and Test mAP@50 `0.5893` (`mAP@50-95: 0.1942`) under the same `max_det` setting. Accordingly, `PHPC0 — GS6` reduces parameters by **24.8%** while improving Test mAP@50 by **+0.2512 (+42.6%)** and mAP@50-95 by **+0.2292 (+118.0%)**.*

---

## Repository Structure

```text
.
├── dataset/
│   ├── dataset.yaml          # Dataset configuration (path automatically resolves to this folder)
│   ├── images/
│   │   ├── train/            # Place training images (.jpg) here
│   │   ├── val/              # Place validation images (.jpg) here
│   │   └── test/             # Place test images (.jpg) here
│   └── labels/
│       ├── train/            # YOLO training labels (.txt)
│       ├── val/              # YOLO validation labels (.txt)
│       └── test/             # YOLO test labels (.txt)
├── ultralytics/              # Bundled Ultralytics v8.4.92 with custom APConv / PConv modules
│   └── nn/
│       ├── modules/
│       │   ├── APConv.py     # PConv and asymmetric-padding block implementations
│       │   └── __init__.py   # Custom module exports
│       └── tasks.py          # Custom module registration in parse_model
├── train.py                  # Main training script (forces local ultralytics import)
├── train.yaml                # PHPC0 model architecture configuration
└── README.md
```

---

## `PHPC0` Architecture Specifications

### 1. Custom Modules in `ultralytics/`

No custom loss function modifications were made; all modifications reside in the convolution module and its registration:

| File | Symbol | Description |
| :--- | :--- | :--- |
| `ultralytics/nn/modules/APConv.py` | `PConv` | *Pinwheel-shaped Convolution* using 4 asymmetric padding operations (`nn.ZeroPad2d`), horizontal `(1, k)` and vertical `(k, 1)` convolutions concatenated via `torch.cat`, and compressed with `Conv(2×2, stride=1)`. |
| `ultralytics/nn/modules/APConv.py` | `APBottleneck`, `APC2f`, `APC3`, `APC3k`, `APC3k2` | Asymmetric-padding bottleneck / CSP block variants (available in the custom module; in `PHPC0`, the active custom module used is `PConv`). |
| `ultralytics/nn/modules/__init__.py` | import & `__all__` | Exports all custom modules so they can be referenced in YAML configurations. |
| `ultralytics/nn/tasks.py` | `parse_model` | Registers `PConv`, `APC2f`, `APC3`, `APC3k`, and `APC3k2` in `base_modules` / `repeat_modules`. |

### 2. Model Summary (`train.yaml` — `PHPC0`)

| Attribute | Value (`imgsz=640`, verified from `best.pt`) |
| :--- | :--- |
| **Variant Name** | **`PHPC0`** |
| **Backbone Modification** | `PConv [64, 3, 2]` at **layer 0 (`P1/2`)** |
| **Detection Head (`from`)** | `[19, 22, 25]` |
| **Actual Output Strides** | **`[4, 8, 16]` (P2, P3, P4)** — P5 scale (`stride 32`) removed |
| **Scale (`n`)** | `depth=0.50`, `width=0.25`, `max_channels=1024` |
| **Layers (Ultralytics)** | `197` |
| **Total Modules** | `345` |
| **Parameters** | `1,948,139` |
| **GFLOPs** | `10.01` |
| **`best.pt` File Size** | `4.17 MB` |

> **Technical note:** The comment on the final line of `train.yaml` still reads `# Detect(P3, P4, P5)`, but inspection of the trained `best.pt` checkpoint confirms the actual output strides are **`[4.0, 8.0, 16.0]` (P2, P3, P4)**.

---

## Dataset (`ship` — SODA-A Processed)

The dataset is a processed subset of sliced aerial images from **SODA-A** containing a single class (`ship`), characterized by ultra-dense small objects (an average of **310.3 objects per image**).

- **Dataset used in this research (Kaggle):** [fakhrellaz/soda-a-processed](https://www.kaggle.com/datasets/fakhrellaz/soda-a-processed)
- **Original source dataset:** [SODA-A](https://shaunyuan22.github.io/SODA/) (licensed under **CC BY-NC 4.0** — academic/non-commercial use only)

| Split | Images (`.jpg`) | Label Files (`.txt`) | Empty Labels | Total Objects / Bboxes | Avg. Objects / Image |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 240 (80%) | 240 | 0 | 71,819 | 299.2 |
| `val` | 30 (10%) | 30 | 0 | 9,922 | 330.7 |
| `test` | 30 (10%) | 30 | 0 | 11,352 | 378.4 |
| **Total** | **300 (100%)** | **300** | **0** | **93,093** | **310.3** |

- **Number of classes (`nc`):** `1`
- **Class names (`names`):** `{0: "ship"}`
- **Label format:** YOLO normalized bounding box (`class_id x_center y_center width height`), for example:
  ```text
  0 0.296143 0.910554 0.016785 0.020254
  ```
- Place the dataset files inside `dataset/images/` and `dataset/labels/` separately if they are not included in the GitHub repository.

### Changing / Using a Custom Dataset

To train **`PHPC0`** with your own dataset:

1. **Replace images and labels** inside `dataset/images/{train,val,test}/` and `dataset/labels/{train,val,test}/`. Each label `.txt` file must have the same base filename as its corresponding image and use normalized YOLO format (`class_id x_center y_center width height`, with `class_id` starting from `0`).
   - If you previously ran training on this folder, **delete any old `.cache` files** inside `dataset/labels/` (e.g., `train.cache`, `val.cache`) so Ultralytics rescans the new dataset.
2. **Update [dataset/dataset.yaml](dataset/dataset.yaml):**
   ```yaml
   # Optional: uncomment and set `path:` only if your dataset lives outside this folder
   # path: /absolute/or/relative/path/to/your_dataset
   train: images/train
   val: images/val
   test: images/test

   nc: 2          # Update to match your number of classes
   names:
     0: class_a   # Replace with your class names
     1: class_b
   ```
   - Leave `path:` omitted if images and labels are inside `dataset/` — Ultralytics automatically resolves paths relative to `dataset.yaml`.
3. **Update `nc` in [train.yaml](train.yaml):**
   - Change `nc: 1` (line 8) to match the exact number of classes (`nc`) in your `dataset.yaml`.
4. **Point [train.py](train.py) to a different YAML (optional):**
   - If your `dataset.yaml` is stored elsewhere, update the `data=` argument in `main()`:
     ```python
     data=r"/path/to/your/dataset.yaml",
     ```
5. **Adjust dataset-dependent parameters (optional):**
   - **`cache`**: set `cache=False` if the new dataset is large and does not fit in RAM.
   - **`batch` / `workers`**: adjust based on your GPU VRAM and CPU cores.
   - **`max_det`**: keep a high value (e.g., `3000` / `10000`) for ultra-dense scenes; for sparser datasets, the default (`300`) is usually sufficient.
   - **Augmentations**: if object orientation matters or classes are asymmetric, adjust `flipud` / `fliplr` / `degrees` accordingly.

---

## Full Training Parameters

All parameters used in [train.py](train.py) alongside the differences from the best run **`PHPC0 — GS6`** (Kaggle Tesla T4):

### Training & Optimizer

| Parameter | Default in `train.py` | Final Best (`PHPC0 — GS6`) | Description |
| :--- | :--- | :--- | :--- |
| `model` | `train.yaml` | `train.yaml` (`PHPC0`) | `PHPC0` architecture |
| `data` | `dataset/dataset.yaml` | `dataset/dataset.yaml` | `ship` dataset configuration |
| `epochs` | `100` | `100` | Total training epochs |
| `patience` | `50` | `50` | Early stopping patience (not triggered) |
| `batch` | `1` | **`2`** | Batch size |
| `imgsz` | `640` | `640` | Input resolution (`640×640`) |
| `optimizer` | `"AdamW"` | `"AdamW"` | Optimizer algorithm |
| `lr0` | `0.001` | **`0.005`** | Initial learning rate |
| `lrf` | `0.01` | `0.01` | Final learning rate factor |
| `weight_decay` | `0.0005` | `0.0005` | L2 regularization |
| `momentum` | default (`0.937`) | `0.937` | Momentum / $\beta_1$ |
| `cos_lr` | default (`False`) | `False` | Cosine learning rate scheduling |

### Data Augmentation

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `hsv_h` | `0.015` | Hue augmentation fraction |
| `hsv_s` | `0.7` | Saturation augmentation fraction |
| `hsv_v` | `0.4` | Value / brightness augmentation fraction |
| `degrees` | `0.0` | Random rotation disabled |
| `translate` | `0.1` | Random translation (±10%) |
| `scale` | `0.5` | Random scaling (±50%) |
| `shear` | `0.0` | Shear disabled |
| `perspective` | `0.0` | Perspective transform disabled |
| `flipud` | `0.5` | Vertical flip probability (50%) |
| `fliplr` | `0.5` | Horizontal flip probability (50%) |
| `mosaic` | `0.8` | Mosaic augmentation probability (80%) |
| `mixup` | `0.0` | MixUp disabled |
| `copy_paste` | `0.0` | Copy-paste disabled |
| `close_mosaic` | `20` | Disable mosaic during the last 20 epochs (starting at epoch 80) |

### Miscellaneous & Evaluation Settings

| Parameter | Default in `train.py` | Final Best (`PHPC0 — GS6`) | Description |
| :--- | :--- | :--- | :--- |
| `workers` | `8` | `2` | Number of dataloader workers |
| `cache` | `True` | `False` | In-RAM image caching |
| `amp` | `True` | `True` | Automatic Mixed Precision |
| `seed` | `42` | `42` | Random seed for reproducibility |
| `deterministic` | `True` | `True` | PyTorch deterministic mode |
| `pretrained` | `True` | `False` | Trained from scratch in GS6 |
| `project` / `name` | `"Coba"` / `"YOLO11n_L0_P2"` | — | Output directory for training artifacts |
| `exist_ok` | `True` | `True` | Allow overwriting an existing run folder |
| `verbose` / `val` / `plots` / `save` | `True` | `True` | Detailed logs, validation, plots, checkpoint saving |
| `save_period` | `10` | — | Save checkpoint every 10 epochs |
| `max_det` (val / test) | Ultralytics default (`300`) | **`3000`** (val) / **`10000`** (test) | Must be raised due to avg. 310.3 ships/image |

> **Important note on `max_det`:** Ultralytics' default `max_det=300` truncates detections on images containing more than 300 ships (the `test` split averages **378.4 objects per image**). For accurate evaluation, use `max_det=3000` during validation and `max_det=10000` during `test` evaluation. To reproduce **`PHPC0 — GS6`**, set `batch=2` and `lr0=0.005` in [train.py](train.py).

---

## Installation & Usage

### 1. Clone the Repository & Install Dependencies

Make sure Python 3.12 and PyTorch with CUDA support are installed, then install the supporting dependencies for Ultralytics:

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

> **Important:** You do **not** need to run `pip install ultralytics`. [train.py](train.py) automatically prepends this repository directory to `sys.path` and validates that `ultralytics` is loaded from the local `./ultralytics/` folder.

### 2. Run Training

After placing the dataset in `dataset/images/{train,val,test}` and `dataset/labels/{train,val,test}`:

```bash
python train.py
```

When started, the script prints the active module path to confirm it uses the local copy:

```text
[INFO] Menggunakan ultralytics dari: ...\ultralytics\__init__.py
```

Training outputs (`best.pt`, `last.pt`, `results.csv`, evaluation plots, `epoch_times.txt`, and `training_summary.txt`) will be saved under `runs/detect/Coba/YOLO11n_L0_P2/`.

---

## `PHPC0` Experimental Results

All **`PHPC0`** runs completed the full **100/100 epochs** without early stopping. **F1** is computed as $2PR / (P + R)$, and *Best Epoch* follows Ultralytics' fitness criterion (`0.1 × mAP50 + 0.9 × mAP50-95`).

### 1. Validation Results — `PHPC0` Hyperparameter Tuning (Kaggle Tesla T4)

| Run | Config (`bs, lr0`) | Best Ep | Best P | Best R | Best F1 | Best mAP@50 | Best mAP@50-95 | Ep100 mAP@50 / 50-95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `PHPC0` (Default HP, `max_det=3000`) | `1, 0.001` | 78* | 0.7685 | 0.7623 | 0.7654 | 0.7751* | 0.3120 | 0.7734 / 0.3096 |
| `GS1` | `1, 0.0005` | 98 | 0.6882 | 0.6923 | 0.6902 | 0.6956 | 0.2450 | 0.6864 / 0.2387 |
| `GS3` | `1, 0.005` | 96* | 0.8384 | 0.8175 | 0.8278 | 0.8570* | 0.3985 | 0.8600 / 0.3980 |
| `GS4` | `2, 0.0005` | 100 | 0.7483 | 0.7612 | 0.7547 | 0.7615 | 0.3009 | 0.7615 / 0.3009 |
| `GS5` | `2, 0.001` | 100 | 0.8268 | 0.7984 | 0.8124 | 0.8376 | 0.3752 | 0.8376 / 0.3752 |
| **`GS6` (Best Final)** | **`2, 0.005`** | **100*** | **0.8570** | **0.8487** | **0.8528** | **0.8859*** | **0.4492** | **0.8859 / 0.4492** |

*\*Peak mAP@50: `PHPC0` default at ep 79 (`0.7756`); `GS3` at ep 93 (`0.8601`, mAP@50-95 `0.3979`); `GS6` at ep 91 (`0.8865`, mAP@50-95 `0.4412`, P `0.8601`, R `0.8452`). Run `GS2` was not recorded.*

> *Note on initial local run (`RTX 4060 Laptop GPU`, Ultralytics default `max_det=300`):* `YOLO11n_L0_P2` (`PHPC0`, `bs=1, lr0=0.001`) achieved Val P `0.7838`, R `0.5896`, F1 `0.6730`, mAP@50 `0.5689`, mAP@50-95 `0.2420` (ep 98) and Test mAP@50 `0.4731`. Lower Recall/mAP values are caused by `max_det=300` truncating predictions on dense images.

### 2. `test` Split Evaluation (`best.pt`, RTX 4060 Laptop GPU, `imgsz=640, batch=16, max_det=10000`)

| Run (`PHPC0`) | Config (`bs, lr0`) | P | R | F1 | mAP@50 | mAP@50-95 | Pre / Inf / Post (ms) | Total (ms/img) | FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`GS6` (Best Final)** | **`2, 0.005`** | **0.8018** | **0.7763** | **0.7888** | **0.8405** | **0.4234** | `3.98 / 46.34 / 47.16` | **97.48** | **10.26** |
| `GS3` | `1, 0.005` | 0.7395 | 0.7333 | 0.7364 | 0.7787 | 0.3489 | `2.24 / 52.59 / 46.02` | 100.85 | 9.92 |
| `GS5` | `2, 0.001` | 0.7284 | 0.7083 | 0.7182 | 0.7514 | 0.3217 | `2.86 / 65.50 / 62.17` | 130.52 | 7.66 |
| `GS4` | `2, 0.0005` | 0.6518 | 0.6518 | 0.6518 | 0.6603 | 0.2567 | `3.11 / 72.18 / 74.54` | 149.82 | 6.67 |
| Default HP | `1, 0.001` | 0.6445 | 0.6533 | 0.6489 | 0.6594 | 0.2571 | `2.70 / 42.18 / 49.48` | 94.36 | 10.60 |
| `GS1` | `1, 0.0005` | 0.5861 | 0.5918 | 0.5889 | 0.5706 | 0.1966 | `2.65 / 40.92 / 104.21` | 147.78 | 6.77 |

### 3. Loss & Convergence Summary

| Run (`PHPC0`) | Stage (Ep) | Train box | Train cls | Train dfl | Val box | Val cls | Val dfl |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`GS6`** | Best / Last (100) | 1.8210 | 1.0331 | 1.0337 | 1.6083 | 0.9143 | 0.9826 |
| `GS3` | Best (96) | 2.0454 | 1.1447 | 1.0582 | 1.7779 | 1.0012 | 1.0200 |
| `GS3` | Last (100) | 1.9824 | 1.1482 | 1.0544 | 1.7757 | 0.9988 | 1.0172 |
| Default HP | Best (78) | 2.3950 | 1.5071 | 1.1953 | 2.0192 | 1.1646 | 1.1020 |
| Default HP | Last (100) | 2.2841 | 1.4625 | 1.1543 | 2.0112 | 1.1590 | 1.0971 |

- For **`PHPC0 — GS6`**, mAP@50 climbed steadily from `0.0369` (ep 1) → `0.3166` (ep 10) → `0.6921` (ep 25) → `0.8328` (ep 50) → `0.8776` (ep 80, when mosaic was disabled) → `0.8859` (ep 100), with both train and validation losses decreasing without signs of overfitting.
- For **`PHPC0` (Default HP)**, mAP@50 peaked around epochs 78–79 (`0.7751–0.7756`) and remained stable in the `0.753–0.773` range through epoch 100.

### 4. Training Time (100 Epochs)

| Run (`PHPC0`) | GPU | Total Time* | Avg. / Epoch | Fastest | Slowest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`GS6`** | Tesla T4 | 3,539.68 s (58.99 min) | 16.72 s | 14.58 s | 27.12 s |
| `GS5` | Tesla T4 | 4,458.82 s (74.31 min) | 16.21 s | 14.24 s | 27.25 s |
| `GS4` | Tesla T4 | 4,544.84 s (75.75 min) | 16.02 s | 13.73 s | 26.82 s |
| `GS3` | Tesla T4 | 4,658.47 s (77.64 min) | 26.18 s | 24.56 s | 38.01 s |
| Default HP | Tesla T4 | 4,671.24 s (77.85 min) | 22.61 s | 21.19 s | 31.89 s |
| `GS1` | Tesla T4 | 5,338.14 s (88.97 min) | 23.37 s | 22.08 s | 32.96 s |
| `YOLO11n_L0_P2` (Local) | RTX 4060 Laptop | 5,674.95 s (94.58 min) | 51.01 s | 34.21 s | 77.31 s |

*\*Total time for Kaggle (Tesla T4) runs includes evaluation, while average per-epoch time covers training only.*

---

## Hardware & Software Environment

| Component | Kaggle Training (Tesla T4) | Local & `test` Split Evaluation |
| :--- | :--- | :--- |
| **GPU** | NVIDIA Tesla T4 | NVIDIA GeForce RTX 4060 Laptop GPU |
| **Python** | `3.12.13` | `3.12.6` |
| **PyTorch** | `2.10.0+cu128` | `2.6.0+cu124` |
| **CUDA / cuDNN** | `12.8` / `91002` | `12.4` |
| **Ultralytics** | `8.4.92` (`ultralytics-pconv` / bundled) | `8.4.92` (bundled locally) |
| **OS** | Not recorded in logs (Kaggle) | Windows |

---

## License & Attribution

- The bundled `ultralytics/` codebase follows the original **AGPL-3.0** license from Ultralytics (`https://ultralytics.com/license`).
- The **Pinwheel-shaped Convolution (`PConv`)** module in `ultralytics/nn/modules/APConv.py` is based on the work of Yang et al. (AAAI 2025) — official repository: [JN-Yang/PConv-SDloss-Data](https://github.com/JN-Yang/PConv-SDloss-Data) ([arXiv:2412.16986](https://arxiv.org/abs/2412.16986)).
- The processed dataset ([fakhrellaz/soda-a-processed](https://www.kaggle.com/datasets/fakhrellaz/soda-a-processed)) is derived from **SODA-A** ([https://shaunyuan22.github.io/SODA/](https://shaunyuan22.github.io/SODA/)), licensed under **CC BY-NC 4.0** (academic, research, and non-commercial use only).
- Documentation and experimental results in this repository are prepared for research / thesis and intellectual property (HKI) registration purposes.

### Citations

#### Pinwheel-shaped Convolution (`PConv`)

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
```

#### Original SODA-A Dataset

```bibtex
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
