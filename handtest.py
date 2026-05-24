import cv2
import numpy as np
import os
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
#from handModel import *
import matplotlib.pyplot as plt

loaded_model=keras.models.load_model('handwriting_model.keras')

class LineSegmentor:
    def __init__(self, gray_img: np.ndarray):
        """ Initializes the LineSegmentor with a grayscale image. """
        self.gray_img = gray_img
        self.lines_boundaries = []

        # Preprocess the image
        self.preprocessed_img = self.preprocess_image()

    def preprocess_image(self):
        """ Preprocess the image for line segmentation. """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray_img, (5, 5), 0)
        #cv2.imshow("blurred",blurred)
        # Binarize the image using Otsu's thresholding
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        #cv2.imshow("Binary", binary)
        # Morphological operations to close gaps in lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        #cv2.imshow("morphed", morphed)
        return morphed

    def detect_lines(self):
        """ Detects lines in the preprocessed image using contours. """
        # Find contours in the morphed image
        contours, _ = cv2.findContours(self.preprocessed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h > 10:  # Filter out small contours that may not be lines
                self.lines_boundaries.append((x, y, x + w, y + h))

    def segment(self):
        """ Segments the handwritten paragraph into list of lines. """
        self.detect_lines()

        segmented_lines = []

        for l, u, r, d in self.lines_boundaries:
            line_image = self.gray_img[u:d + 1, l:r + 1]

            if line_image.shape[0] > 0 and line_image.shape[1] > 0:  # Ensure valid dimensions
                line_image_resized = cv2.resize(line_image, (64, 64))
                segmented_lines.append(line_image_resized)

        return segmented_lines

    def display_segmentation(self):
        """ Visualizes segmentation results for debugging purposes. """
        img_with_lines = cv2.cvtColor(self.gray_img, cv2.COLOR_GRAY2BGR)

        for l, u, r, d in self.lines_boundaries:
            cv2.rectangle(img_with_lines, (l, u), (r, d), (0, 0, 255), 2)

        plt.imshow(img_with_lines)
        plt.title('Line Segmentation')
        plt.axis('off')
        plt.show()

def extract_lines(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Convert to grayscale
    segmentor = LineSegmentor(gray_image)  # Create LineSegmentor instance
    segmented_lines = segmentor.segment()  # Segment lines

    # Optionally display segmentation results
    #segmentor.display_segmentation()
    resized_lines = [cv2.resize(line, (64, 64)) for line in segmented_lines]
    return resized_lines

""""
def preprocess_image(image):
    if image is None:
        raise ValueError("Input image is None. Please check if the image path is correct.")
    if len(image.shape) == 3:  # This means it's a color image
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

    return cv2.resize(img_eroded, (64, 64))  # Resize to ensure consistent shape
"""


def preprocess_image(image):
    if image is None:
        raise ValueError("Input image is None. Please check if the image path is correct.")

    # Step 1: Convert to grayscale if it's a color image
    if len(image.shape) == 3:  # This means it's a color image
        img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = image

    # Display grayscale image
    #plt.imshow(img_gray, cmap='gray')
    #plt.title('Grayscale Image')
    #plt.axis('off')
    #plt.show()

    # Step 2: Denoise the image using Gaussian Blur
    img_denoised = cv2.GaussianBlur(img_gray, (5, 5), 0)

    # Display denoised image
    #plt.imshow(img_denoised, cmap='gray')
    #plt.title('Denoised Image')
    #plt.axis('off')
    #plt.show()

    # Step 3: Binarize the image using Otsu's thresholding
    _, img_thresholded = cv2.threshold(img_denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # The first output is the optimal threshold value
    #optimal_threshold = _  # This variable holds the threshold value
    #print("Optimal Threshold Value:", optimal_threshold)

    # Check if thresholding was successful
    if img_thresholded is None or img_thresholded.size == 0:
        raise ValueError("Thresholding resulted in an empty image.")

    # Display thresholded image
   # plt.imshow(img_thresholded, cmap='gray')
    #plt.title('Thresholded Image')
    #plt.axis('off')
    #plt.show()

    kernel = np.ones((3, 3), np.uint8)
    #print(kernel)
    # Step 4: Apply erosion to remove noise and small artifacts
    img_eroded = cv2.erode(img_thresholded, kernel, iterations=1)

    # Display eroded image
    #plt.imshow(img_eroded, cmap='gray')
    #plt.title('Eroded Image')
    #plt.axis('off')
    #plt.show()

    # Resize the final output image
    final_image = cv2.resize(img_eroded, (64, 64))

    return final_image/255

def load_custom_data(data_directory):
    images = []
    labels = []
    label_map = {}
    current_label = 0

    for person in os.listdir(data_directory):
        person_folder = os.path.join(data_directory, person)

        if os.path.isdir(person_folder):
            label_map[current_label] = person

            #print(f"Loading images from: {person_folder}")

            for filename in os.listdir(person_folder):
                if filename.endswith('.png') or filename.endswith('.jpg'):
                    image_path = os.path.join(person_folder, filename)
                    image = cv2.imread(image_path)

                    if image is not None:
                        # Extract lines from the processed image using LineSegmentor
                        line_images = extract_lines(image)

                        #print(f"Found {len(line_images)} lines in {filename}")

                        for line in line_images:
                            if line.shape == (64, 64):  # Ensure each line has the expected shape
                                processed_image = preprocess_image(line)
                                images.append(processed_image.reshape(64, 64))
                                labels.append(current_label)
                                #print(images)
                                #images.append(line)
                                #labels.append(current_label)
                            else:
                                print(f"Skipping line with unexpected shape: {line.shape}")

                    else:
                        print(f"Warning: Could not load image {image_path}")

            current_label += 1

    print(f"Total images loaded: {len(images)}")

    return np.array(images), np.array(labels), label_map

custom_data_directory = 'handwriting_data'
X_custom,y_custom,label_map_custom=load_custom_data(custom_data_directory)

def predict_handwriting(input_image_path):
    #loaded_model = load_model('handwriting_model.keras')

    # Load and preprocess the image
    image = cv2.imread(input_image_path)

    if image is None:
        raise ValueError(f"Could not load image at path: {input_image_path}")

    # Extract lines from the input image
    line_images = extract_lines(image)  # This function should return a list of segmented line images

    if(len(line_images)<20):
        return "This image is not Handwriting"

    confidence_scores = {}  # Dictionary to hold cumulative confidence scores for each class
    predictions_count = {}   # Dictionary to hold counts of predictions for averaging
    total_lines = len(line_images)  # Total number of lines extracted

    # Predict handwriting for each extracted line
    for i, line in enumerate(line_images):
        processed_line = preprocess_image(line)  # Preprocess each line
        processed_line_expanded = np.expand_dims(processed_line, axis=0)  # Expand dimensions for model input

        prediction_probabilities = loaded_model.predict(processed_line_expanded)
        predicted_class_index = np.argmax(prediction_probabilities)
        confidence_score = prediction_probabilities[0][predicted_class_index]

        # Store cumulative scores and counts
        if predicted_class_index in confidence_scores:
            confidence_scores[predicted_class_index] += confidence_score
            predictions_count[predicted_class_index] += 1
        else:
            confidence_scores[predicted_class_index] = confidence_score
            predictions_count[predicted_class_index] = 1

        print(f"Line {i + 1}: Predicted class index: {predicted_class_index}, Confidence: {confidence_score:.4f}")

    # Determine which class has the highest count of predictions
    if predictions_count:
        highest_prediction_class = max(predictions_count, key=predictions_count.get)
        highest_prediction_count = predictions_count[highest_prediction_class]
        print(highest_prediction_count)
        # Calculate if the highest prediction count is less than 50% of total lines
        if highest_prediction_count < (total_lines *0.6):
            return "Person is not identified"

        # Calculate average confidence for the best prediction class
        average_confidence_score = confidence_scores[highest_prediction_class] / predictions_count[highest_prediction_class]

        # Set a confidence threshold for identification
        confidence_threshold = 0.6

        if average_confidence_score < confidence_threshold:
            return "Person is not identified"

        if highest_prediction_class in label_map_custom: 
            predicted_label = label_map_custom[highest_prediction_class]
            return f"The predicted writer is: {predicted_label} \n Average confidence {average_confidence_score:.4f}"

    return "Person is not identified"

# Example usage of prediction function:
#input_image_path = 'test.jpg'  # Update this path accordingly
#predicted_writer_name = predict_handwriting(input_image_path)
#print(predicted_writer_name)