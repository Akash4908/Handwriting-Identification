
import cv2
import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

import matplotlib.pyplot as plt

DEBUG_LINE_SEGMENTATION = True  # Set to True for debugging


class LineSegmentor:
    def __init__(self, gray_img:np.ndarray ):
        #Initializes the LineSegmentor with a grayscale image.
        self.gray_img = gray_img
        self.lines_boundaries = []

        # Preprocess the image
        self.preprocessed_img = self.preprocess_image()

    def preprocess_image(self):
        # Preprocess the image for line segmentation.
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray_img, (5, 5), 0)

        # Binarize the image using Otsu's thresholding
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological operations to close gaps in lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return morphed

    def detect_lines(self): #Detects lines in the preprocessed image using contour
        # Find contours in the morphed image
        contours, _ = cv2.findContours(self.preprocessed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h > 10:  # Filter out small contours that may not be lines
                self.lines_boundaries.append((x, y, x + w, y + h))

    def segment(self):# Segments the handwritten paragraph into list of line
        self.detect_lines()

        segmented_lines = []

        for l, u, r, d in self.lines_boundaries:
            line_image = self.gray_img[u:d + 1, l:r + 1]
            if line_image.shape[0] > 0 and line_image.shape[1] > 0:  # Ensure valid dimensions
                line_image_resized = cv2.resize(line_image, (64, 64))
                segmented_lines.append(line_image_resized)
                #segmented_lines.append(self.normalize_image(line_image_resized))

        return segmented_lines

    def display_segmentation(self):
        # Visualizes segmentation results for debugging purposes.
        img_with_lines = cv2.cvtColor(self.gray_img, cv2.COLOR_GRAY2BGR)

        for l, u, r, d in self.lines_boundaries:
            cv2.rectangle(img_with_lines, (l, u), (r, d), (0, 0, 255), 2)

        plt.imshow(img_with_lines)
        plt.title('Line Segmentation')
        plt.axis('off')
        plt.show()

def extract_lines(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    segmentor = LineSegmentor(gray_image)  # Create LineSegmentor instance
    segmented_lines = segmentor.segment()  # Segment lines

    # Optionally display segmentation results
    #segmentor.display_segmentation()
    resized_lines = [cv2.resize(line, (64, 64)) for line in segmented_lines]

    return resized_lines


def preprocess_image(image):
    if image is None:
        raise ValueError("Input image is None. Please check if the image path is correct.")
    if len(image.shape) == 3 :  # This means it's a color image
        img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = image
    img_denoised = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # Binarize the image using Otsu's thresholding
    _, img_thresholded = cv2.threshold(img_denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Check if thresholding was successful
    if img_thresholded is None or img_thresholded.size == 0:
        raise ValueError("Thresholding resulted in an empty image.")

    kernel = np.ones((3, 3), np.uint8)

    # Apply erosion to remove noise and small artifacts
    img_eroded = cv2.erode(img_thresholded, kernel, iterations=1)

    return cv2.resize(img_eroded, (64, 64))/255 # Resize to ensure consistent shape

def load_custom_data(data_directory):
    images = []
    labels = []
    label_map = {}
    current_label = 0

    for person in os.listdir(data_directory):
        person_folder = os.path.join(data_directory, person)

        if os.path.isdir(person_folder):
            label_map[current_label] = person

            print(f"Loading images from: {person_folder}")

            for filename in os.listdir(person_folder):
                if filename.endswith('.png') or filename.endswith('.jpg'):
                    image_path = os.path.join(person_folder, filename)
                    image = cv2.imread(image_path)

                    if image is not None:
                        # Extract lines from the processed image using LineSegmentor
                        line_images = extract_lines(image)

                        print(f"Found {len(line_images)} lines in {filename}")

                        for line in line_images:
                            if line.shape == (64, 64):  # Ensure each line has the expected shape
                                processed_image = preprocess_image(line)
                                images.append(processed_image.reshape(64, 64))
                                labels.append(current_label)
                                #images.append(line)
                                #labels.append(current_label)
                            else:
                                print(f"Skipping line with unexpected shape: {line.shape}")

                    else:
                        print(f"Warning: Could not load image {image_path}")

            current_label += 1

    print(f"Total images loaded: {len(images)}")

    return np.array(images), np.array(labels), label_map


# Load IAM Handwriting dataset (same as before)
def load_iam_data(data_directory):
    images = []
    labels = []

    for filename in os.listdir(data_directory):
        if filename.endswith('.png') or filename.endswith('.jpg'):
            image_path = os.path.join(data_directory, filename)
            image = cv2.imread(image_path)
            if image is not None:
                processed_image = preprocess_image(image)
                images.append(processed_image.reshape(64,64))
                labels.append(filename)

            else:
                print(f"Warning: Could not load image {image_path}")

    return np.array(images), np.array(labels)


# Load datasets (same as before)
custom_data_directory = 'handwriting_data'
iam_data_directory = 'iam_data'

X_custom,y_custom,label_map_custom=load_custom_data(custom_data_directory)
X_iam,y_iam=load_iam_data(iam_data_directory)

print("Custom dataset shape:", X_custom.shape)
print("IAM dataset shape:", X_iam.shape)

# Ensure X_iam is reshaped correctly and add channel dimension if necessary
X_iam=X_iam.reshape(-1 ,64 ,64 ,1)

# Combine datasets for training (same as before)
X_combined=np.concatenate((X_custom.reshape(-1 ,64 ,64 ,1),X_iam),axis=0)

# Create numeric labels for combined data (custom dataset only) (same as before)
num_custom_classes=len(label_map_custom)
y_combined=np.concatenate((y_custom,np.zeros(len(X_iam))),axis=0)

# Convert labels to categorical format (same as before)
y_combined_categorical=to_categorical(y_combined,num_classes=num_custom_classes)

# Data augmentation setup (same as before)
data_gen=ImageDataGenerator(
rotation_range=20,
width_shift_range=0.2,
height_shift_range=0.2,
shear_range=0.2,
zoom_range=0.2,
fill_mode='nearest'
)

data_gen.fit(X_combined)

model= Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.35),

    Dense(num_custom_classes, activation='softmax')  # Output layer for five classes
])

optimizer = Adam(learning_rate=0.001)  # Start with a higher learning rate and adjust as needed
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

#model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

# Split the combined data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_combined, y_combined_categorical, test_size=0.2, random_state=42)

# Train the model on the training set
history = model.fit(data_gen.flow(X_train.astype('float32'), y_train), epochs=20, validation_data=(X_val, y_val))

# Predict on the validation set
y_pred = model.predict(X_val)
y_pred_classes = np.argmax(y_pred, axis=1)  # Convert predictions to class indices
y_true_classes = np.argmax(y_val, axis=1)  # Convert one-hot encoded labels to class indices

# Compute confusion matrix
conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)

# Display the confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=label_map_custom.values())
disp.plot(cmap='viridis', xticks_rotation='vertical')
plt.title("Confusion Matrix")
plt.show()

# Print classification report for more details
print(classification_report(y_true_classes, y_pred_classes, target_names=label_map_custom.values()))

# Train the model on combined data with increased epochs and store history for visualization (same as before)
#history=model.fit(data_gen.flow(X_combined.astype('float32'),y_combined_categorical),epochs=20)
model.summary()

# Save the trained model (same as before)
#model.save('handwriting_model.keras')


def plot_training_history(history):
    plt.figure(figsize=(12, 6))

    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')  # Add validation accuracy
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss', color='orange')
    plt.plot(history.history['val_loss'], label='Validation Loss', color='red')  # Add validation loss
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

# Call the function to plot training history
plot_training_history(history)
