
import tensorflow as tf

DATASET_PATH = "datasets/PlantVillage/PlantVillage"

train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=32
)

val_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32
)

print("\nTotal Classes:", len(train_data.class_names))
print("Classes:", train_data.class_names)
print("Training batches:", len(train_data))
print("Validation batches:", len(val_data))


# is file ka kame TensorFlow k through PlantVillage dataset ko verify aur training ke liye load karna.

# Is file mein 4 important kaam honge:
# 1. Dataset read: 15 disease/healthy folders ko read karegi.
# 2. Image resizing: Har image ko 224 × 224 pixels mein convert karegi.
# 3. Dataset splitting:
#    - 80% images model training ke liye.
#    - 20% images model validation/testing ke liye.
# 4. Class verification: Confirm karegi ke TensorFlow ne tamam 15 disease classes correctly identify ki hain.

# Ye kyun zaroori hai?
# Agar dataset properly load nahi hua, to model training start karne ka faida nahi. Pehle data verify karna hai.