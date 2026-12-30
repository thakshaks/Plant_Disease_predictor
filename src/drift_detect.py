import numpy as np
import os
import tensorflow as tf
import pandas as pd
from pathlib import Path

CUR_PATH = "E:/P2/Python/Plant_Dataset"
TRAIN_DIR = Path(CUR_PATH + "/Validation")
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".jfif")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CONF_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.15

def run_batch_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: list[str],
    output_csv: Path,
)-> pd.DataFrame:
  
    rows = []

    for img_batch, label_batch, path_batch in dataset:
        probs_batch = model(img_batch, training=False).numpy()
        true_indices = label_batch.numpy()
        raw_paths = path_batch.numpy()

        for probs, true_idx, raw_path in zip(probs_batch, true_indices, raw_paths):
            file_path = Path(raw_path.decode("utf-8"))
            sorted_idx = np.argsort(probs)[::-1]

            top1_idx = int(sorted_idx[0])
            top2_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top1_idx

            top1_conf = float(probs[top1_idx])
            top2_conf = float(probs[top2_idx])
            margin = round(top1_conf - top2_conf, 4)

            folder_label = class_names[int(true_idx)]
            predicted_class = class_names[top1_idx]
            is_correct = predicted_class == folder_label
            below_threshold = top1_conf < CONF_THRESHOLD
            needs_review = below_threshold or (margin < MARGIN_THRESHOLD)

            rows.append({
                "image_name": file_path.name,
                "folder_label": folder_label,
                "predicted_class": predicted_class,
                "confidence": round(top1_conf, 4),
                "top2_margin": margin,
                "is_correct": is_correct,
                "below_threshold": below_threshold,
                "needs_review": needs_review,
            })
    
    df = pd.DataFrame(rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, (224, 224))
    return img, label, path

def build_validation_dataset(
    CUR_PATH,
    data_dir, 
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
):
    paths = []
    labels = []
    d1={}
    class_names=[]
    i=0
    for item in data_dir.iterdir():
        if item.is_dir():
            d1[item.name] = i
            class_names.append(item.name)
            i+=1

    len1=len(d1)

    for item in data_dir.iterdir():
        if item.is_dir():
            k=item.name
            dir_path=CUR_PATH+"/Validation/"+k
            for a in os.listdir(dir_path):
                if not a.lower().endswith(VALID_EXT):
                    continue
                paths.append(dir_path + '/' + a)
                labels.append(d1[k])


    paths=np.array(paths)
    labels=np.array(labels)
    print(f"Length of paths: {len(paths)}, Length of class_names: {len(class_names)}")

    AUTOTUNE = tf.data.AUTOTUNE
    BATCH = 32

    ds = tf.data.Dataset.from_tensor_slices((
      np.array(paths, dtype=object),
      np.array(labels, dtype=np.int64),
    ))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 2000), seed=42)

    ds = (
        ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE))

    return ds, class_names

if __name__ == "__main__":
    val_ds, class_names = build_validation_dataset(CUR_PATH, TRAIN_DIR, IMG_SIZE, BATCH_SIZE, shuffle=False)
    print(f"Found {len(class_names)} classes.", class_names)
    
    # for img_batch, label_batch, path_batch in val_ds.take(1):
    #     print("Batch shapes:", img_batch.shape, label_batch.shape, path_batch.shape)

    
    # model = tf.keras.models.load_model(CUR_PATH + "/model.keras")

    # df= run_batch_predictions(
    #     model=model,
    #     dataset=val_ds,
    #     class_names=class_names,
    #     output_csv=CUR_PATH + "/reports/validation_results_2.csv"
    # )

    # eval_ds = val_ds.map(lambda img, label, path: (img, label))

    # results = model.evaluate(eval_ds, return_dict=True)
    # print(results)
 