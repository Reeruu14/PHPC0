# YOLO Training Summary Report
Generated on: 2026-09-18 23:36:31
Run Path: `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1_2`

## ⚙️ Training Configuration
| Parameter | Value |
| --- | --- |
| **Project Name** | /kaggle/working/Coba |
| **Model / Architecture** | /kaggle/working/yolo11n-P2-pinwheel.yaml |
| **Dataset Config** | `/kaggle/working/data.yaml` |
| **Epochs Configured** | 100 |
| **Epochs Completed** | 100 |
| **Batch Size** | 1 |
| **Image Size** | 640 |
| **Optimizer** | AdamW |
| **Initial LR (lr0)** | 0.001 |
| **Device** | 0 |

## 🏆 Best Performance Metrics (Based on mAP@50)
- **Best Epoch:** 79
- **mAP@50:** `0.77564`
- **mAP@50-95:** `0.30669`
- **Precision:** `0.77418`
- **Recall:** `0.76385`

## 🏁 Final Epoch Performance
- **Final Epoch:** 100
- **mAP@50:** `0.77342`
- **mAP@50-95:** `0.30961`
- **Precision:** `0.76972`
- **Recall:** `0.7682`

## 📉 Loss Metrics Summary
| Stage / Loss Type | Box Loss | Cls Loss | DFL Loss |
| --- | --- | --- | --- |
| **First Epoch (Train)** | 4.56238 | 3.28904 | 2.42291 |
| **First Epoch (Val)** | 4.11884 | 2.98277 | 2.33931 |
| **Best Epoch (Train)** | 2.40885 | 1.46435 | 1.19259 |
| **Best Epoch (Val)** | 2.04819 | 1.16256 | 1.10944 |
| **Last Epoch (Train)** | 2.28407 | 1.46254 | 1.15432 |
| **Last Epoch (Val)** | 2.01115 | 1.15900 | 1.09714 |

## 💾 Save Locations & Artifacts
- **Best Weights (`best.pt`):** `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1_2\weights\best.pt`
- **Last Weights (`last.pt`):** `C:\document\SKRIPSI\pinwheel-uav-yolo12\HASIL_BARU\PHPC1_2\weights\last.pt`
- **Key Plots Available:** `results.png`, `confusion_matrix.png`
