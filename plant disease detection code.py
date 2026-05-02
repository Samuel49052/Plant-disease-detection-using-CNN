import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# Load class names
_, info = tfds.load("plant_village", with_info=True, as_supervised=True)
class_names = info.features["label"].names

# Load trained model
model = tf.keras.models.load_model("plant_disease_cnn.h5")
print("Model Loaded")

# ------------------------------
def readable(label):
    parts = label.split("_")
    if len(parts)==2:
        plant, cond = parts
        if cond.lower()=="healthy":
            return f"{plant} leaf is Healthy 🌱"
        else:
            return f"{plant} leaf has Disease: {cond}"
    return label

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128,128))
    img = image.img_to_array(img)/255.0
    img = np.expand_dims(img,0)

    pred = model.predict(img)
    idx = np.argmax(pred)
    return readable(class_names[idx])

# ------------------------------
img_path = "virus.JPG"   # change image name
result = predict_image(img_path)

print("Prediction:", result)

img_show = image.load_img(img_path)
plt.imshow(img_show)
plt.title(result)
plt.axis("off")
plt.show()