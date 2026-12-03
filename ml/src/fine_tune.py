import tensorflow as tf

from data_pipeline import load_split, create_tf_dataset


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 32

STAGE1_MODEL_PATH = "ml/models/coral_efficientnetb0_stage1.keras"
STAGE2_MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"

EPOCHS = 10

# Keep the first 100 EfficientNet layers frozen.
# Fine-tune the remaining upper layers.
FROZEN_LAYERS = 100

FINE_TUNE_LEARNING_RATE = 1e-5


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("STAGE 2 - EFFICIENTNETB0 FINE-TUNING")
print("=" * 60)

print("\nLoading datasets...")

train_paths, train_labels = load_split("train")

val_paths, val_labels = load_split("validation")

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

print(f"\nTraining images   : {len(train_paths)}")
print(f"Validation images : {len(val_paths)}")


# ============================================================
# LOAD STAGE 1 MODEL
# ============================================================

print("\nLoading Stage 1 model...")

model = tf.keras.models.load_model(
    STAGE1_MODEL_PATH
)

print("Stage 1 model loaded successfully.")


# ============================================================
# INSPECT MODEL
# ============================================================

print("\nModel layers:")

for i, layer in enumerate(model.layers):

    print(
        f"{i:3d} | "
        f"{layer.name:35s} | "
        f"{layer.__class__.__name__}"
    )


# ============================================================
# FIND EFFICIENTNETB0
# ============================================================

try:

    base_model = model.get_layer("efficientnetb0")

except ValueError:

    raise ValueError(
        "Could not find the EfficientNetB0 layer named "
        "'efficientnetb0'. Check the model layer names printed above."
    )


print("\nEfficientNetB0 backbone found:")
print(base_model.name)


# ============================================================
# UNFREEZE BACKBONE
# ============================================================

base_model.trainable = True

print("\nConfiguring fine-tuning...")

# First make all EfficientNet layers trainable.

for layer in base_model.layers:

    layer.trainable = True


# Freeze the lower layers.

for layer in base_model.layers[:FROZEN_LAYERS]:

    layer.trainable = False


# ============================================================
# KEEP BATCH NORMALIZATION FROZEN
# ============================================================

for layer in base_model.layers:

    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):

        layer.trainable = False


# ============================================================
# COUNT PARAMETERS
# ============================================================

trainable_count = sum(
    tf.keras.backend.count_params(weight)
    for weight in model.trainable_weights
)

non_trainable_count = sum(
    tf.keras.backend.count_params(weight)
    for weight in model.non_trainable_weights
)

total_count = trainable_count + non_trainable_count


print("\nMODEL PARAMETERS")
print("-" * 40)

print(
    f"Trainable parameters    : {trainable_count:,}"
)

print(
    f"Non-trainable parameters: {non_trainable_count:,}"
)

print(
    f"Total parameters        : {total_count:,}"
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

total = len(train_labels)

healthy_count = train_labels.count(0)

bleached_count = train_labels.count(1)

class_weight = {

    0: total / (2 * healthy_count),

    1: total / (2 * bleached_count)

}


print("\nCLASS WEIGHTS")
print("-" * 40)

print(
    f"Healthy Hard Coral : "
    f"{class_weight[0]:.4f}"
)

print(
    f"Bleached Hard Coral: "
    f"{class_weight[1]:.4f}"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_TUNE_LEARNING_RATE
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

callbacks = [

    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=3,

        restore_best_weights=True,

        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(

        STAGE2_MODEL_PATH,

        monitor="val_loss",

        save_best_only=True,

        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=2,

        min_lr=1e-7,

        verbose=1
    )

]


# ============================================================
# START FINE-TUNING
# ============================================================

print("\n" + "=" * 60)
print("STARTING STAGE 2 FINE-TUNING")
print("=" * 60)

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weight,

    callbacks=callbacks

)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    STAGE2_MODEL_PATH
)


print("\n" + "=" * 60)
print("STAGE 2 COMPLETE")
print("=" * 60)

print(
    f"\nModel saved to:\n"
    f"{STAGE2_MODEL_PATH}"
)