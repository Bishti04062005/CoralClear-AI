import os
import json
import tensorflow as tf

from data_pipeline import load_split, create_tf_dataset
from build_model import build_model


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32
EPOCHS = 10

MODEL_DIR = "ml/models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "coral_efficientnetb0_stage1.keras"
)

CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "class_names.json"
)


# ============================================================
# CREATE MODEL DIRECTORY
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train_paths, train_labels = load_split("train")

val_paths, val_labels = load_split("validation")


print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))


# ============================================================
# CREATE TF.DATA PIPELINES
# ============================================================

train_dataset = create_tf_dataset(
    train_paths,
    train_labels,
    shuffle=True
)

val_dataset = create_tf_dataset(
    val_paths,
    val_labels,
    shuffle=False
)


# ============================================================
# CALCULATE CLASS WEIGHTS
# ============================================================

num_class_0 = train_labels.count(0)
num_class_1 = train_labels.count(1)

total = len(train_labels)
num_classes = 2

class_weight = {
    0: total / (num_classes * num_class_0),
    1: total / (num_classes * num_class_1)
}

print("\nClass weights:")

print(
    f"Healthy Hard Coral (0): "
    f"{class_weight[0]:.4f}"
)

print(
    f"Bleached Hard Coral (1): "
    f"{class_weight[1]:.4f}"
)


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 60)
print("BUILDING MODEL")
print("=" * 60)

model = build_model()


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),

    loss=tf.keras.losses.BinaryCrossentropy(),

    metrics=[
        tf.keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="recall"
        ),

        tf.keras.metrics.AUC(
            name="auc"
        )
    ]
)


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=3,

    restore_best_weights=True,

    verbose=1
)


model_checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=MODEL_PATH,

    monitor="val_loss",

    save_best_only=True,

    verbose=1
)


# ============================================================
# SAVE CLASS NAMES
# ============================================================

class_names = {
    "0": "Healthy Hard Coral",
    "1": "Bleached Hard Coral"
}

with open(
    CLASS_NAMES_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        class_names,
        file,
        indent=4
    )


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 60)
print("STARTING TRAINING")
print("=" * 60)

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weight,

    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)


# ============================================================
# TRAINING COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"\nBest model saved to:\n{MODEL_PATH}"
)

print(
    f"\nClass names saved to:\n{CLASS_NAMES_PATH}"
)