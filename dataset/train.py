import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────
IMG_SIZE = (224, 224)
BATCH    = 32
EPOCHS_1 = 10    # frozen base
EPOCHS_2 = 5     # fine-tuning
DATA_DIR = "dataset/"

# ── Data Generators ─────────────────────────────────────────────
train_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2]
)

train_data = train_gen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
    class_mode="binary", subset="training", seed=42
)
val_data = train_gen.flow_from_directory(
    DATA_DIR, target_size=IMG_SIZE, batch_size=BATCH,
    class_mode="binary", subset="validation", seed=42
)

print("Classes:", train_data.class_indices)
# Expected: {'biodegradable': 0, 'non_biodegradable': 1}

# ── Model ───────────────────────────────────────────────────────
base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
output = layers.Dense(1, activation="sigmoid")(x)

model = Model(inputs=base.input, outputs=output)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# ── Phase 1: Train custom head ───────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("best_model.h5", save_best_only=True)
]

history1 = model.fit(
    train_data, validation_data=val_data,
    epochs=EPOCHS_1, callbacks=callbacks
)

# ── Phase 2: Fine-tune top layers ────────────────────────────────
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy", metrics=["accuracy"]
)

history2 = model.fit(
    train_data, validation_data=val_data,
    epochs=EPOCHS_2, callbacks=callbacks
)

# ── Evaluate ─────────────────────────────────────────────────────
val_data.reset()
preds = (model.predict(val_data) > 0.5).astype(int).flatten()
labels = val_data.classes
print(classification_report(labels, preds, target_names=["biodegradable", "non_biodegradable"]))

# ── Save ─────────────────────────────────────────────────────────
model.save("waste_classifier.h5")
print("✅ Model saved as waste_classifier.h5")