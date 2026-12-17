import os
import json
import shutil
import tempfile
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = r"D:\intern\lea-dis-det"
GOOGLE_DATA_DIR = os.path.join(PROJECT_ROOT, "google_images")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

PRIOR_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "google_prior_model.keras")
PRIOR_CLASSES_PATH = os.path.join(ARTIFACTS_DIR, "google_class_names.json")

IMG_SIZE = (128, 128)
BATCH_SIZE = 8
EPOCHS = 15
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def prepare_clean_staging_dir(src_root: str, dst_root: str) -> list[str]:
    if os.path.exists(dst_root):
        shutil.rmtree(dst_root)
    os.makedirs(dst_root, exist_ok=True)

    usable_classes = []
    for cname in sorted(os.listdir(src_root)):
        cdir = os.path.join(src_root, cname)
        if not os.path.isdir(cdir):
            continue

        valid_count = 0
        out_cdir = os.path.join(dst_root, cname)
        for fname in os.listdir(cdir):
            if not fname.lower().endswith(VALID_EXTS):
                continue
            fpath = os.path.join(cdir, fname)
            try:
                with Image.open(fpath) as im:
                    im = im.convert("RGB")
                    if valid_count == 0:
                        os.makedirs(out_cdir, exist_ok=True)
                    save_name = os.path.splitext(fname)[0] + ".jpg"
                    im.save(os.path.join(out_cdir, save_name), format="JPEG", quality=92)
                    valid_count += 1
            except (UnidentifiedImageError, OSError, ValueError):
                print(f"[SKIP CORRUPT] {cname}\\{fname}")

        if valid_count > 0:
            print(f"[READY] {cname:45s} -> {valid_count} valid images")
            usable_classes.append(cname)
        else:
            print(f"[SKIP EMPTY] {cname} (0 valid images)")

    return usable_classes


def main():
    if not os.path.isdir(GOOGLE_DATA_DIR):
        raise RuntimeError(f"Folder not found: {GOOGLE_DATA_DIR}")

    staging_dir = os.path.join(tempfile.gettempdir(), "lea_dis_det_google_clean")
    try:
        usable_classes = prepare_clean_staging_dir(GOOGLE_DATA_DIR, staging_dir)
        if len(usable_classes) < 2:
            raise RuntimeError(
                f"Need at least 2 non-empty class folders with valid images, found {len(usable_classes)}."
            )

        raw_ds = tf.keras.utils.image_dataset_from_directory(
            staging_dir,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=42,
        )
        class_names = raw_ds.class_names

        augmenter = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.25),
            tf.keras.layers.RandomZoom(0.2),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomContrast(0.2),
            tf.keras.layers.RandomBrightness(0.15),
        ])

        def prep(x, y):
            x = augmenter(x, training=True)
            x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
            return x, y

        train_ds = (
            raw_ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )

        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(128, 128, 3),
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False

        inputs = tf.keras.Input(shape=(128, 128, 3))
        x = base_model(inputs, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.35)(x)
        outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)

        model = tf.keras.Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        steps_per_epoch = max(12, len(raw_ds) * 3)
        model.fit(
            train_ds.repeat(),
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCHS,
            verbose=1,
        )

        model.save(PRIOR_MODEL_PATH)
        with open(PRIOR_CLASSES_PATH, "w") as f:
            json.dump(class_names, f)

        print("\nSaved new Google prior model to:", PRIOR_MODEL_PATH)
        print("Saved Google class names to:    ", PRIOR_CLASSES_PATH)
        print("Classes trained (" + str(len(class_names)) + "):", class_names)
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


if __name__ == "__main__":
    main()