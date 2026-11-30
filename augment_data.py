"""
Augment Hypertension images to fix class imbalance.
Generates flipped, rotated, and brightness-adjusted copies.
Target: ~800 Hypertension images (from original 128)
"""
import os
import cv2
import numpy as np

SOURCE_DIR = "dataset_hypertension/Hypertension"
TARGET_DIR = "dataset_hypertension/Hypertension"  # augmented files go in same folder
TARGET_COUNT = 800

def augment(img):
    """Return a list of augmented variants of an image."""
    out = []
    h, w = img.shape[:2]

    # 1. Horizontal flip
    out.append(cv2.flip(img, 1))

    # 2. Vertical flip
    out.append(cv2.flip(img, 0))

    # 3. Rotate 90°
    M = cv2.getRotationMatrix2D((w//2, h//2), 90, 1)
    out.append(cv2.warpAffine(img, M, (w, h)))

    # 4. Rotate 270°
    M = cv2.getRotationMatrix2D((w//2, h//2), 270, 1)
    out.append(cv2.warpAffine(img, M, (w, h)))

    # 5. Brightness +40
    bright = np.clip(img.astype(np.int32) + 40, 0, 255).astype(np.uint8)
    out.append(bright)

    # 6. Brightness -40
    dark = np.clip(img.astype(np.int32) - 40, 0, 255).astype(np.uint8)
    out.append(dark)

    return out

# ── Collect originals ────────────────────────────────────────────
orig_files = [f for f in os.listdir(SOURCE_DIR)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))
              and "_aug" not in f]

print(f"[INFO] Found {len(orig_files)} original Hypertension images.")
print(f"[INFO] Target: {TARGET_COUNT} images. Generating augmentations...")

count = len(orig_files)
idx   = 0

for fname in orig_files:
    if count >= TARGET_COUNT:
        break
    img_path = os.path.join(SOURCE_DIR, fname)
    img = cv2.imread(img_path)
    if img is None:
        continue
    variants = augment(img)
    for v_idx, aug_img in enumerate(variants):
        if count >= TARGET_COUNT:
            break
        stem = os.path.splitext(fname)[0]
        out_name = f"{stem}_aug{v_idx+1}.jpg"
        cv2.imwrite(os.path.join(TARGET_DIR, out_name), aug_img)
        count += 1
    idx += 1
    if idx % 10 == 0:
        print(f"  Processed {idx}/{len(orig_files)} originals → {count} total images")

print(f"\n[DONE] Hypertension folder now has {count} images.")
print("You can now retrain using these augmented images.")
