import os
import sys
import time
import statistics
import platform
from datetime import datetime
from pathlib import Path

# Pastikan menggunakan folder ultralytics lokal di dalam folder proyek ini
BASE_DIR = Path(__file__).resolve().parent
LOCAL_ULTRALYTICS = BASE_DIR / "ultralytics"

if not LOCAL_ULTRALYTICS.is_dir():
    raise FileNotFoundError(
        f"Folder ultralytics lokal tidak ditemukan di: {LOCAL_ULTRALYTICS}"
    )

sys.path[:] = [str(BASE_DIR)] + [p for p in sys.path if p != str(BASE_DIR)]

# Hapus cache modul ultralytics jika sebelumnya sempat ter-import dari lokasi lain
for mod_name in list(sys.modules):
    if mod_name == "ultralytics" or mod_name.startswith("ultralytics."):
        del sys.modules[mod_name]

import ultralytics
from ultralytics import YOLO

if not Path(ultralytics.__file__).resolve().is_relative_to(LOCAL_ULTRALYTICS):
    raise RuntimeError(
        f"Ultralytics yang ter-import bukan dari folder proyek: {ultralytics.__file__}"
    )

# ==========================
# Variabel Global
# ==========================
epoch_times = []
epoch_start = None


# ==========================
# Callback
# ==========================
def on_train_epoch_start(trainer):
    global epoch_start
    epoch_start = time.time()


def on_train_epoch_end(trainer):
    global epoch_start

    elapsed = time.time() - epoch_start
    epoch_times.append(elapsed)

    print(f"[TIME] Epoch {trainer.epoch + 1} : {elapsed:.2f} sec")


# ==========================
# Main
# ==========================
def main():
    print(f"[INFO] Menggunakan ultralytics dari: {ultralytics.__file__}")

    model = YOLO(
        str(BASE_DIR / "train.yaml")
    )

    # Tambahkan callback
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)

    training_start = time.time()

    results = model.train(

        data=str(BASE_DIR / "dataset" / "dataset.yaml"),

        # Training
        epochs=100,
        patience=50,
        batch=2,
        imgsz=640,

        # Optimizer
        optimizer="AdamW",
        lr0=0.005,
        lrf=0.01,
        weight_decay=0.0005,

        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,

        flipud=0.5,
        fliplr=0.5,

        mosaic=0.8,
        mixup=0.0,
        copy_paste=0.0,

        close_mosaic=20,

        # Misc
        workers=8,
        cache=True,
        amp=True,

        project="Coba",
        name="YOLO11n_L0_P2",
        exist_ok=True,

        seed=42,
        deterministic=True,

        pretrained=True,
        verbose=True,
        val=True,
        max_det=3000,
        plots=True,
        save=True,
        save_period=10,
    )

    training_end = time.time()

    # ==========================================
    # Simpan hasil
    # ==========================================

    save_dir = results.save_dir

    total_time = training_end - training_start

    avg_epoch = statistics.mean(epoch_times)
    fastest = min(epoch_times)
    slowest = max(epoch_times)

    # ------------------------------------------
    # epoch_times.txt
    # ------------------------------------------
    with open(os.path.join(save_dir, "epoch_times.txt"), "w") as f:

        f.write("=========== EPOCH TIMES ===========\n\n")

        for i, t in enumerate(epoch_times):
            f.write(f"Epoch {i+1:03d} : {t:.2f} sec\n")

        f.write("\n")
        f.write(f"Average : {avg_epoch:.2f} sec\n")
        f.write(f"Fastest : {fastest:.2f} sec\n")
        f.write(f"Slowest : {slowest:.2f} sec\n")

    # ------------------------------------------
    # training_summary.txt
    # ------------------------------------------
    with open(os.path.join(save_dir, "training_summary.txt"), "w") as f:

        f.write("=" * 60 + "\n")
        f.write("TRAINING SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        f.write("MODEL\n")
        f.write("--------------------------------------------\n")
        f.write(f"Model           : yolo11n-P2-pinwheel\n")
        f.write(f"Epoch           : 100\n")
        f.write(f"Batch Size      : 2\n")
        f.write(f"Image Size      : 640\n")
        f.write(f"Optimizer       : AdamW\n")
        f.write(f"Learning Rate   : 0.005\n\n")

        f.write("TIME\n")
        f.write("--------------------------------------------\n")
        f.write(f"Start           : {datetime.fromtimestamp(training_start)}\n")
        f.write(f"Finish          : {datetime.fromtimestamp(training_end)}\n")
        f.write(f"Total Time      : {total_time:.2f} sec\n")
        f.write(f"Total Time      : {total_time/60:.2f} min\n")
        f.write(f"Average Epoch   : {avg_epoch:.2f} sec\n")
        f.write(f"Fastest Epoch   : {fastest:.2f} sec\n")
        f.write(f"Slowest Epoch   : {slowest:.2f} sec\n\n")

        f.write("ENVIRONMENT\n")
        f.write("--------------------------------------------\n")
        f.write(f"Python          : {platform.python_version()}\n")
        f.write(f"PyTorch         : {__import__('torch').__version__}\n")
        f.write(f"CUDA            : {__import__('torch').version.cuda}\n")

        if __import__('torch').cuda.is_available():
            f.write(f"GPU             : {__import__('torch').cuda.get_device_name(0)}\n")

        f.write("\nTraining completed successfully.\n")

    print("\n======================================")
    print("Training selesai!")
    print(f"Hasil disimpan di : {save_dir}")
    print("======================================")


if __name__ == "__main__":
    main()
