# YOLO Training Summary Report
Generated on: 2026-09-20 19:36:03
Run Path: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6`

## ⚙️ Training Configuration
| Parameter | Value |
| --- | --- |
| **Project Name** | /kaggle/working/Coba |
| **Model / Architecture** | /kaggle/working/yolo11n-P2-pinwheel.yaml |
| **Dataset Config** | `/kaggle/working/data.yaml` |
| **Epochs Configured** | 100 |
| **Epochs Completed** | 100 |
| **Batch Size** | 2 |
| **Image Size** | 640 |
| **Optimizer** | AdamW |
| **Initial LR (lr0)** | 0.005 |
| **Device** | 0 |

## 🏆 Best Performance Metrics (Based on mAP@50)
- **Best Epoch:** 91
- **mAP@50:** `0.88654`
- **mAP@50-95:** `0.44116`
- **Precision:** `0.86009`
- **Recall:** `0.84523`

## 🏁 Final Epoch Performance
- **Final Epoch:** 100
- **mAP@50:** `0.88585`
- **mAP@50-95:** `0.44924`
- **Precision:** `0.85698`
- **Recall:** `0.84867`

## 📉 Loss Metrics Summary
| Stage / Loss Type | Box Loss | Cls Loss | DFL Loss |
| --- | --- | --- | --- |
| **First Epoch (Train)** | 4.68403 | 3.15878 | 2.49482 |
| **First Epoch (Val)** | 3.99610 | 2.35913 | 2.00934 |
| **Best Epoch (Train)** | 1.86077 | 1.05711 | 1.02373 |
| **Best Epoch (Val)** | 1.63321 | 0.93339 | 0.98680 |
| **Last Epoch (Train)** | 1.82097 | 1.03306 | 1.03374 |
| **Last Epoch (Val)** | 1.60827 | 0.91432 | 0.98263 |

## 💾 Save Locations & Artifacts
- **Best Weights (`best.pt`):** `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6\weights\best.pt`
- **Last Weights (`last.pt`):** `C:\document\SKRIPSI\pinwheel-uav-yolo12\HYPERTUNING\GS6\weights\last.pt`
- **Key Plots Available:** `results.png`, `confusion_matrix.png`
