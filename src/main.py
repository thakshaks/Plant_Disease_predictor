import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
import os
from PIL import Image
import pandas as pd
from pathlib import Path
import mlflow
import mlflow.keras
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
from keras import layers
from logger import mlflow_log
from metrics import metric_calculation

epochs = 15
cur_path="E:/P2/Python/Plant_Dataset"
directory = Path(cur_path+"/Train")
db_path = Path(cur_path + "/mlflow.db").resolve().as_uri()



def cnn_model(X_train, y_train, X_test, y_test, class_names, cur_path):

    base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False   # stage 1: train only the new head

    model = tf.keras.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(len(class_names), activation="softmax"),
        ])


    # Build a CNN Model from scratch
    # model = Sequential()
    # model.add(Conv2D(filters=64, kernel_size=(3, 3), activation="relu", input_shape=X_train.shape[1:]))
    # model.add(Conv2D(filters=64, kernel_size=(3, 3), activation="relu"))
    # model.add(MaxPool2D(pool_size=(2, 2)))
    # model.add(Dropout(rate=0.25))
    # model.add(Conv2D(filters=64, kernel_size=(3, 3), activation="relu"))
    # model.add(Conv2D(filters=64, kernel_size=(3, 3), activation="relu"))
    # model.add(MaxPool2D(pool_size=(2, 2)))
    # model.add(Dropout(rate=0.25))
    # model.add(Flatten())
    # model.add(Dense(256, activation="relu"))
    # model.add(Dropout(rate=0.5))
    # model.add(Dense(len(class_names), activation="softmax"))

    model.compile(
        loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"]
    )

    return model


def train_and_log_model(X_train, y_train, X_test, y_test, class_names, cur_path, model):
    
    mlflow.set_tracking_uri(f"sqlite:///{db_path.split(':///')[1]}")
    exp_name = "plant_disease_experiment_6"
    exp = mlflow.get_experiment_by_name(exp_name)
    if exp is None:
        exp_id = mlflow.create_experiment(exp_name, artifact_location=cur_path + "/mlruns6")
    else:
        exp_id = exp.experiment_id

    mlflow.set_experiment(experiment_id=exp_id)

    
    with mlflow.start_run(run_name="Plant_Disease_Classification_6"):
        history=model.fit(X_train, y_train, batch_size=64, epochs=epochs, validation_data=(X_test, y_test))
        y_probs = model.predict(X_test, batch_size=64, verbose=0) #create a 2d array of probabilities for each class
        y_pred = np.argmax(y_probs, axis=1) #select the class with the highest probability for each sample

        confidences = np.max(y_probs, axis=1)
        correct_mask = y_pred == y_test
        low_conf_threshold = 0.70

        print(y_probs.shape, y_pred.shape, y_test.shape)

        metrics = metric_calculation(y_test, y_pred, confidences , low_conf_threshold)
        mlflow_log(history, metrics, y_test, y_pred, confidences, correct_mask, class_names, low_conf_threshold)

        num_classes = len(class_names)
        y_test_bin = label_binarize(y_test, classes=list(range(num_classes)))
        
        roc_auc_macro = roc_auc_score(y_test_bin, y_probs, average="macro", multi_class="ovr")
        roc_auc_weighted = roc_auc_score(y_test_bin, y_probs, average="weighted", multi_class="ovr")
        
        mlflow.log_metrics({
            "val_roc_auc_macro": float(roc_auc_macro),
            "val_roc_auc_weighted": float(roc_auc_weighted),
        })

        mlflow.keras.log_model(model, name="2D CNN_Plant_Disease_Model", registered_model_name="2D_CNN_Plant_Disease_Model")

        # report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        # for cls_name in class_names:
        #     safe_name = cls_name.replace(" ", "_")
        #     mlflow.log_metric(f"f1_{safe_name}", report[cls_name]["f1-score"])
        #     mlflow.log_metric(f"recall_{safe_name}", report[cls_name]["recall"])


def main():
    data=[]
    labels=[]

    d1={}
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.jiff')  


    print(directory)
    class_names=[]
    i=0
    for item in directory.iterdir():
        if item.is_dir():
            d1[item.name] = i
            class_names.append(item.name)
            i+=1

    len1=len(d1)

    for item in directory.iterdir():
        if item.is_dir():
            k=item.name
            dir_path=cur_path+"/Train/"+k
            images=os.listdir(dir_path)
            for a in images:
                if not a.lower().endswith(valid_ext):
                    continue
                try:
                    image=Image.open(dir_path+'/'+a).convert("RGB")
                    image=image.resize((224,224))
                    image=np.array(image)
                    data.append(image)
                    labels.append(d1[k])
                except Exception as e:
                    print(f"Error loading {a}: {e}")


    data=np.array(data)
    labels=np.array(labels)
    print(len(data), len(class_names))

    X = np.array(data, dtype=np.uint8)
    del data

    X_train, X_test, y_train, y_test=train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)

    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    # X_train = X_train / 255.0
    # X_test = X_test / 255.0

    model = cnn_model(X_train, y_train, X_test, y_test, class_names, cur_path)
    train_and_log_model(X_train, y_train, X_test, y_test, class_names, cur_path, model)

if __name__ == "__main__":
    main()