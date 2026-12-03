import tensorflow as tf

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 2


# ============================================================
# BUILD EFFICIENTNETB0
# ============================================================

def build_model():

    # --------------------------------------------------------
    # Data augmentation
    # --------------------------------------------------------

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal"
            ),

            tf.keras.layers.RandomRotation(
                0.05
            ),

            tf.keras.layers.RandomZoom(
                0.10
            ),

            tf.keras.layers.RandomContrast(
                0.10
            ),
        ],
        name="data_augmentation"
    )

    # --------------------------------------------------------
    # Pretrained EfficientNetB0
    # --------------------------------------------------------

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # --------------------------------------------------------
    # Classification model
    # --------------------------------------------------------

    inputs = tf.keras.Input(
        shape=(224, 224, 3),
        name="image"
    )

    x = data_augmentation(inputs)

    x = base_model(
        x,
        training=False
    )

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = tf.keras.layers.Dropout(
        0.30,
        name="dropout"
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="bleaching_probability"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="Coral_EfficientNetB0"
    )

    return model


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CORAL REEF EFFICIENTNETB0")
    print("=" * 60)

    model = build_model()

    model.summary()

    print("\nModel created successfully!")

    print(
        "\nTotal parameters:",
        model.count_params()
    )

    print(
        "Trainable parameters:",
        sum(
            tf.keras.backend.count_params(weight)
            for weight in model.trainable_weights
        )
    )

    print(
        "Non-trainable parameters:",
        sum(
            tf.keras.backend.count_params(weight)
            for weight in model.non_trainable_weights
        )
    )