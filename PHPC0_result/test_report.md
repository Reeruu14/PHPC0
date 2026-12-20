# 🧪 YOLO Model Test Evaluation Report
Generated on: **2026-09-20 05:14:36**  
Run Directory: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1`  
Model Weights Evaluated: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1\weights\best.pt`  

---

## ⚙️ Model & Evaluation Configuration
| Parameter | Value |
| --- | --- |
| **Project / Run Name** | `/kaggle/working/Coba` / `YOLO11n_L0_P2_seed42` |
| **Model Architecture** | `/kaggle/working/yolo11n-P2-pinwheel.yaml` |
| **Weights File** | `best.pt` (4.17 MB) |
| **Epochs Trained** | 100 |
| **Test Dataset Path** | `C:\document\SKRIPSI\pinwheel-uav-yolo12\dataset\images/test` |
| **Evaluation Image Size** | 640 |
| **Batch Size** | 16 |
| **Device Used** | GPU 0: NVIDIA GeForce RTX 4060 Laptop GPU |

## 🏆 Overall Test Performance Metrics
| Metric | Score (Decimal) | Percentage |
| --- | --- | --- |
| **mAP@50** | `0.65939` | **65.94%** |
| **mAP@50-95** | `0.25708` | **25.71%** |
| **Precision (P)** | `0.64450` | **64.45%** |
| **Recall (R)** | `0.65330` | **65.33%** |
| **F1-Score** | `0.64887` | **64.89%** |

## 🏷️ Class-wise Test Performance
| Class ID | Class Name | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | **ship** | `0.64450` | `0.65330` | `0.64887` | `0.65939` | `0.25708` |

## ⚡ Inference Speed & Latency Benchmarks
| Pipeline Stage | Time per Image (ms) |
| --- | --- |
| **Pre-process** | 2.70 ms |
| **Inference** | 42.18 ms |
| **Post-process** | 49.48 ms |
| **Total Latency** | **94.36 ms** |
| **Throughput** | **10.60 FPS** |

## 📁 Saved Artifacts & Plots
Evaluation results and plots are saved in directory: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1\test_eval`
- 📊 **Confusion Matrix:** `test_eval/confusion_matrix.png`
- 📈 **Precision-Recall Curve:** `test_eval/PR_curve.png`
- 📈 **F1 Curve:** `test_eval/F1_curve.png`
- 🖼️ **Sample Predictions:** `test_eval/val_batch0_pred.jpg`
