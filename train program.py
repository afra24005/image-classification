import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
import numpy as np
from PIL import Image
import tensorflow as tf


# Load labels
labels_df = pd.read_csv('C:/Users/akram/OneDrive/Desktop/IIT/train.csv.')  # Update with correct path
print(labels_df.head())

le = LabelEncoder()
labels_df['label_encoded'] = le.fit_transform(labels_df['TARGET'])
print(labels_df.head())  # Now includes 'label_encoded


def load_image(image_name, img_folder, img_size=(224, 224)):
    path = os.path.join(img_folder, image_name)
    img = Image.open(path).convert('RGB').resize(img_size)
    return np.array(img) / 255.0  # Normalized

print(os.listdir('C:/Users/akram/OneDrive/Desktop/IIT/train'))

images = [
    load_image(name, 'C:/Users/akram/OneDrive/Desktop/IIT/train') 
    for name in labels_df['ID']
]
X = np.array(images, dtype=np.float32)
y = labels_df['label_encoded'].values


from sklearn.model_selection import train_test_split

# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training set size:", X_train.shape[0])
print("Validation set size:", X_val.shape[0])

num_classes = len(set(y))  # Number of unique labels

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(224, 224, 3)),  # Adapt to your image size
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

val_loss, val_acc = model.evaluate(X_val, y_val)
print("Validation loss:", val_loss)
print("Validation accuracy:", val_acc)

model.save('rice_classifier_model.h5')
print("Model has been saved!")

import os

# Use the first 3 images from your training folder as test images for prediction
test_files = os.listdir('C:/Users/akram/OneDrive/Desktop/IIT/train/')[3:6]
new_images = [load_image(name, 'C:/Users/akram/OneDrive/Desktop/IIT/train/') for name in test_files]
new_X = np.array(new_images, dtype=np.float32)

# Predict classes
predictions = model.predict(new_X)
predicted_classes = np.argmax(predictions, axis=1)
print("Predicted class numbers:", predicted_classes)

# If you have a LabelEncoder (le) from before, decode to actual class names
class_names = le.inverse_transform(predicted_classes)
print("Predicted class names:", class_names)


import matplotlib.pyplot as plt

def show_images_with_predictions(images, class_names):
    plt.figure(figsize=(10, 5))
    for i in range(len(images)):
        plt.subplot(1, len(images), i+1)
        plt.imshow(images[i])
        plt.title(f"Predicted:\n{class_names[i]}")
        plt.axis('off')
    plt.show()

# Convert normalized images to uint8
display_images = (new_X * 255).astype('uint8')

# Show predicted images with labels
show_images_with_predictions(display_images, class_names)

model.save('rice_classifier_model.h5')  # Save your model weights and architecture in HDF5 format
print("Model has been saved!")

import pickle

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("Label encoder has been saved!")



