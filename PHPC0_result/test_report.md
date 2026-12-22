# 🧪 YOLO Model Test Evaluation Report
Generated on: **2026-09-20 20:00:43**  
Run Directory: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6`  
Model Weights Evaluated: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6\weights\best.pt`  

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
| **mAP@50** | `0.84053` | **84.05%** |
| **mAP@50-95** | `0.42339` | **42.34%** |
| **Precision (P)** | `0.80184` | **80.18%** |
| **Recall (R)** | `0.77625` | **77.63%** |
| **F1-Score** | `0.78884` | **78.88%** |

## 🏷️ Class-wise Test Performance
| Class ID | Class Name | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | **ship** | `0.80184` | `0.77625` | `0.78884` | `0.84053` | `0.42339` |

## ⚡ Inference Speed & Latency Benchmarks
| Pipeline Stage | Time per Image (ms) |
| --- | --- |
| **Pre-process** | 3.98 ms |
| **Inference** | 46.34 ms |
| **Post-process** | 47.16 ms |
| **Total Latency** | **97.48 ms** |
| **Throughput** | **10.26 FPS** |

## 📁 Saved Artifacts & Plots
Evaluation results and plots are saved in directory: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6\test_eval`
- 📊 **Confusion Matrix:** `test_eval/confusion_matrix.png`
- 📈 **Precision-Recall Curve:** `test_eval/PR_curve.png`
- 📈 **F1 Curve:** `test_eval/F1_curve.png`
- 🖼️ **Sample Predictions:** `test_eval/val_batch0_pred.jpg`
