import tensorflow as tf

MODEL_PATH = "ml/models/coral_efficientnetb0_stage2.keras"

print("=" * 60)
print("STAGE 3 - INSPECT MODEL LAYERS")
print("=" * 60)

print("\nLoading Stage 2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")

print("\nTop-level layers:")
print("-" * 60)

for i, layer in enumerate(model.layers):
    print(
        f"{i:3d} | "
        f"{layer.name:40s} | "
        f"{layer.__class__.__name__}"
    )

print("\nEfficientNetB0 layers:")
print("-" * 80)

base_model = model.get_layer("efficientnetb0")

for i, layer in enumerate(base_model.layers):
    print(
        f"{i:3d} | "
        f"{layer.name:45s} | "
        f"{layer.__class__.__name__} | "
        f"Output: {layer.output.shape}"
    )