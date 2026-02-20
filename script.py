import yaml
import os
import shutil
import torch
from ultralytics import YOLO


def main():
    # ============================================
    # CHANGE THIS PATH TO YOUR DATASET LOCATION
    # ============================================
    DATASET_ROOT = r"C:\Users\rishi\OneDrive\Desktop\yashProject\Yash_Project\Segmentation_Weed"

    TRAIN_IMAGES = os.path.join(DATASET_ROOT, "images", "train")
    VAL_IMAGES   = os.path.join(DATASET_ROOT, "images", "val")

    # Verify paths exist
    if not os.path.exists(TRAIN_IMAGES):
        print(f"ERROR: Train path not found: {TRAIN_IMAGES}")
        return
    if not os.path.exists(VAL_IMAGES):
        print(f"ERROR: Val path not found: {VAL_IMAGES}")
        return

    print(f"Train images: {TRAIN_IMAGES}")
    print(f"Val images: {VAL_IMAGES}")

    # ============================================
    # CREATE data.yaml
    # ============================================
    data_yaml = {
        "train": TRAIN_IMAGES,
        "val":   VAL_IMAGES,
        "nc":    3,
        "names": ["Bean", "Soybean", "Weed"]
    }

    with open("data.yaml", "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False)

    print("data.yaml created!")

    # ============================================
    # CHECK GPU OR CPU
    # ============================================
    if torch.cuda.is_available():
        DEVICE = 0
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        DEVICE = "cpu"
        print("Using CPU (training will be slower)")

    # ============================================
    # TRAINING CONFIGURATION
    # ============================================
    EPOCHS    = 100
    PATIENCE  = 20
    IMG_SIZE  = 640
    BATCH     = 8
    CONF      = 0.25

    # ============================================
    # TRAIN MODEL
    # ============================================
    model = YOLO("yolov8s-seg.pt")

    model.train(
        data="data.yaml",
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=0,                  # ← WINDOWS FIX
        project="runs/segment",
        name="weed_train",
        exist_ok=True,

        # ---- Save & Logging ----
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,

        # ---- Data Augmentation ----
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,

        # ---- Optimizer Settings ----
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        weight_decay=0.0005,
    )

    print("=" * 50)
    print("Training Complete!")
    print("=" * 50)

    # ============================================
    # SAVE BEST MODEL
    # ============================================
    os.makedirs("best_model", exist_ok=True)
    shutil.copy(
        "runs/segment/weed_train/weights/best.pt",
        "best_model/best.pt"
    )
    shutil.copy(
        "runs/segment/weed_train/weights/last.pt",
        "best_model/last.pt"
    )
    print("Best model saved to: best_model/best.pt")
    print("Last model saved to: best_model/last.pt")

    # ============================================
    # VALIDATE MODEL
    # ============================================
    best_model = YOLO("best_model/best.pt")
    metrics = best_model.val(data="data.yaml", split="val")

    print("\n" + "=" * 50)
    print("VALIDATION RESULTS")
    print("=" * 50)
    print(f"  mAP50     : {metrics.seg.map50:.4f}")
    print(f"  mAP50-95  : {metrics.seg.map:.4f}")
    print(f"  Precision : {metrics.seg.mp:.4f}")
    print(f"  Recall    : {metrics.seg.mr:.4f}")
    print("=" * 50)

    # ============================================
    # PREDICT ON VALIDATION IMAGES
    # ============================================
    best_model.predict(
        source=VAL_IMAGES,
        save=True,
        conf=CONF,
        project="runs/segment",
        name="weed_predict",
        exist_ok=True
    )

    print("\nPredictions saved to: runs/segment/weed_predict/")
    print("\nALL DONE!")


# ============================================
# THIS LINE IS REQUIRED FOR WINDOWS
# ============================================
if __name__ == '__main__':
    main()