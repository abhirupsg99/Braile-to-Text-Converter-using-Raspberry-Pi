# Updated Braille to Text Classifier and Analysis Script
# This version includes a more robust preprocessing pipeline, an improved CNN, and data visualization.

# --- Import necessary libraries ---
import os
import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import joblib

# --- Define the dataset path and parameters ---
DATASET_PATH = '"C:\\Users\\Abhirup\\OneDrive\\Documents\\EDAI-5_Project\\Brail to Text Dataset\\Braille Dataset"'

IMG_SIZE = 28
NUM_CLASSES = 26 # a-z

# --- Data Loading and Preprocessing ---
def load_and_preprocess_data(path):
    images = []
    labels = []
    label_map = {chr(97 + i): i for i in range(NUM_CLASSES)}
    all_files = glob.glob(os.path.join(path, '*.JPG*'))
    
    print("Loading and preprocessing images...")
    
    for file_path in all_files:
        file_name = os.path.basename(file_path)
        char_label = file_name[0].lower()
        
        if char_label in label_map:
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # 1. Apply Gaussian blur to reduce noise
                img_blurred = cv2.GaussianBlur(img, (5, 5), 0)
                
                # 2. Apply Otsu's Binarization
                _, img_binary = cv2.threshold(img_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # Resize and normalize
                img_processed = cv2.resize(img_binary, (IMG_SIZE, IMG_SIZE))
                images.append(img_processed)
                labels.append(label_map[char_label])

    images = np.array(images)
    labels = np.array(labels)
    images = images / 255.0
    
    print(f"Loaded and processed {len(images)} images.")
    return images, labels

def visualize_samples(images, labels, num_samples=6):
    """Displays original and preprocessed images with their labels."""
    fig, axes = plt.subplots(num_samples, 2, figsize=(8, num_samples * 4))
    if num_samples == 1:
        axes = [axes]
    
    label_map_inv = {v: k for k, v in {chr(97 + i): i for i in range(NUM_CLASSES)}.items()}
    
    # Get a few random indices
    indices = np.random.choice(len(images), num_samples, replace=False)

    print("\nDisplaying original vs. preprocessed images...")

    for i, idx in enumerate(indices):
        original_img_path = glob.glob(os.path.join(DATASET_PATH, f"{label_map_inv[labels[idx]]}*.JPG*"))[0]
        original_img = cv2.imread(original_img_path, cv2.IMREAD_GRAYSCALE)
        
        # Display original image
        axes[i, 0].imshow(original_img, cmap='gray')
        axes[i, 0].set_title(f"Original: {label_map_inv[labels[idx]].upper()}")
        axes[i, 0].axis('off')

        # Display preprocessed image
        axes[i, 1].imshow(images[idx], cmap='gray')
        axes[i, 1].set_title(f"Processed: {label_map_inv[labels[idx]].upper()}")
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()

images, labels = load_and_preprocess_data(DATASET_PATH)
visualize_samples(images, labels, num_samples=6)

if len(images) == 0:
    print("Error: No images were found or loaded. Please check the dataset path.")
    exit()
else:
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"\nTraining set size: {X_train.shape[0]} images")
    print(f"Testing set size: {X_test.shape[0]} images")

# --- Training an Improved CNN Model ---
print("\n--- Training Improved CNN Model ---")
X_train_cnn = X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
X_test_cnn = X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y_train_cnn = to_categorical(y_train, num_classes=NUM_CLASSES)
y_test_cnn = to_categorical(y_test, num_classes=NUM_CLASSES)

cnn_model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(128, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

cnn_model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
cnn_history = cnn_model.fit(X_train_cnn, y_train_cnn, epochs=20, batch_size=32, validation_split=0.1)

cnn_loss, cnn_accuracy = cnn_model.evaluate(X_test_cnn, y_test_cnn, verbose=0)
cnn_predictions = np.argmax(cnn_model.predict(X_test_cnn), axis=1)
print(f"\nCNN Model Accuracy on Test Set: {cnn_accuracy:.4f}")

# --- Saving the Best Model ---
print("\n--- Saving the Best Model ---")
model_path = 'best_model_cnn_improved.h5'
cnn_model.save(model_path)
print(f"Improved CNN model saved to {model_path}")

# --- Professional Visualizations for Research Paper ---
plt.style.use('seaborn-v0_8-whitegrid')

# Plot CNN Training and Validation Curves
plt.figure(figsize=(10, 6))
plt.plot(cnn_history.history['accuracy'])
plt.plot(cnn_history.history['val_accuracy'])
plt.title('CNN Model Accuracy', fontsize=16)
plt.ylabel('Accuracy', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.legend(['Train', 'Validation'], loc='upper left')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(cnn_history.history['loss'])
plt.plot(cnn_history.history['val_loss'])
plt.title('CNN Model Loss', fontsize=16)
plt.ylabel('Loss', fontsize=12)
plt.xlabel('Epoch', fontsize=12)
plt.legend(['Train', 'Validation'], loc='upper left')
plt.tight_layout()
plt.show()

# Plot Confusion Matrix
cm = confusion_matrix(y_test, cnn_predictions)
target_names = [chr(97 + i) for i in range(NUM_CLASSES)]
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title(f'Confusion Matrix for Improved CNN Model', fontsize=16)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()