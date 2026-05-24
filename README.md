# 🖋️ Handwriting Identification & Writer Verification System

A complete machine learning web application built with **Python, Flask, TensorFlow/Keras, OpenCV, and Tailwind CSS** to identify and verify writers from handwritten paragraphs. 

The system leverages a Convolutional Neural Network (CNN) trained on custom handwriting samples to perform writer classification, paired with a modern, dynamic web dashboard that features an animated scanning interface.

---

## 🚀 Key Features

*   **Custom Line Segmentation**: Segments handwritten paragraph images into individual lines dynamically using image processing contours (Otsu's thresholding, Gaussian blur, and morphological closing).
*   **Deep Learning CNN Classifier**: Standardized 3-layer Convolutional Neural Network (Conv2D -> MaxPooling -> Dropout -> Dense) optimized with the Adam optimizer for high classification accuracy.
*   **Heuristic Verification & Consensus Decision Logic**:
    *   **Anti-Spoof/Non-Handwriting Filter**: Rejects images with fewer than 20 segmented lines to ensure a full paragraph is supplied.
    *   **Majority Vote Consensus**: Aggregates the writer prediction of each individual line; the top predicted writer must win at least **60%** of all line votes.
    *   **Confidence Guardrail**: Verifies that the average prediction confidence score for the selected writer is at least **0.6 (60%)** to prevent false matches.
*   **Premium Web UI**:
    *   Styled with high-fidelity Tailwind CSS.
    *   Interactive image previewer and instant automatic upload.
    *   Dynamic neon "laser-scanning" animation to engage users during model processing.
    *   Asynchronous execution via Fetch API communicating with a Flask backend.

---

## 📁 Repository Structure

```plaintext
Handwriting_Identification/
│
├── static/
│   └── frontend.html           # Beautiful responsive web interface
│
├── handwriting_data/           # Folders containing handwritten samples for enrolled users
│   ├── Abhiraam/               # User A samples
│   ├── Adi/                    # User B samples
│   ├── Akash/                  # User C samples
│   ├── Hemanth/                # User D samples
│   └── Rohit/                  # User E samples
│
├── app.py                      # Flask web server (serves frontend, receives uploads)
├── handtest.py                 # Core inference pipeline & heuristic decision-making
├── handModel.py                # Model training, data augmentation, and evaluation pipeline
├── handwriting_model.keras     # Pre-trained Convolutional Neural Network weights
├── requirements.txt            # Python environment dependencies
└── README.md                   # Project documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Install Dependencies
Clone this repository (or navigate to its directory) and install the required packages using `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Folder Configurations
*   **Custom Writers**: Place handwriting samples (images in `.png` or `.jpg` formats) inside a folder named after the writer inside the `handwriting_data/` directory (e.g. `handwriting_data/Akash/`).
*   **IAM Dataset**: The training script (`handModel.py`) combines the custom dataset with standard handwriting data from the IAM dataset directory (`iam_data`). Make sure you have this folder present if you plan to retrain the model.

---

## 💻 Running the Application

### Launching the Web App (Inference)
To start the interactive web application, run:

```bash
python app.py
```

1.  Open your browser and navigate to `http://127.0.0.1:5000/`.
2.  Choose a handwritten image sample.
3.  The system will automatically upload, display the neon scanning animation, process predictions line-by-line, and output the identified writer with their average confidence score!

---

## 🔬 How It Works (Technical Breakdown)

```mermaid
graph TD
    A[Upload Handwriting Paragraph Image] --> B[Line Segmentation via LineSegmentor]
    B --> C{Line Count >= 20?}
    C -- No --> D[Output: 'This image is not Handwriting']
    C -- Yes --> E[Preprocess Each Line image to 64x64 Grayscale & Normalize]
    E --> F[Run Inference via CNN Model handwriting_model.keras]
    F --> G[Aggregate Predictions & Calculate Highest Vote Class]
    G --> H{Vote share >= 60% & Avg Confidence >= 0.6?}
    H -- No --> I[Output: 'Person is not identified']
    H -- Yes --> J[Output: Identified Writer & Average Confidence]
```

### 1. Line Segmentation (`LineSegmentor`)
Before the CNN analyzes the writing, the paragraph must be segmented into lines:
*   **Denoising & Binarization**: Applies a 5x5 Gaussian blur to clear noise and performs Otsu's thresholding (`cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU`) to isolate handwritten strokes.
*   **Morphological Closing**: Uses a rectangular structure kernel (`cv2.morphologyEx`) to fill spatial gaps in cursive lines.
*   **Contour Detection**: Identifies the bounding boxes of paragraphs and filters small noise contours (height < 10 pixels).
*   **Resizing**: Crops out bounding box boundaries and standardizes each line to `(64, 64)`.

### 2. CNN Architecture
The deep neural network classifier (`handModel.py`) consists of the following layers:
1.  **Conv2D**: 32 filters (3x3 kernel, ReLU, input size `64x64x1`).
2.  **MaxPooling2D**: Pool size 2x2 for spatial dimension reduction.
3.  **Conv2D**: 64 filters (3x3 kernel, ReLU).
4.  **MaxPooling2D**: Pool size 2x2.
5.  **Conv2D**: 128 filters (3x3 kernel, ReLU).
6.  **MaxPooling2D**: Pool size 2x2.
7.  **Flatten**: Flattens layers into 1D feature maps.
8.  **Dense**: 256 units (ReLU).
9.  **Dropout**: 35% dropout (`0.35`) to avoid overfitting.
10. **Dense (Output)**: Softmax layer outputting class probability distributions.

### 3. Voting & Decision Thresholds
Standard handwriting classification can suffer from noise on individual lines. To combat this, `handtest.py` enforces a **Consensus Policy**:
*   **Minimum Lines**: If an image yields fewer than 20 segmented line slices, the model suspects it's not a paragraph or is corrupted, returning `"This image is not Handwriting"`.
*   **Consensus Guard**: The system accumulates prediction counts for all extracted lines. The class with the highest votes is selected, but it must comprise at least **60%** of total lines (votes >= total * 0.6).
*   **Confidence Guard**: The average softmax confidence of the winning class across the lines it won must be >= 0.6.
*   If either threshold is failed, the system outputs `"Person is not identified"` to prevent false identification.

---

## 📈 Training and Evaluation

If you wish to train the model from scratch:
1.  Run the training script:
    ```bash
    python handModel.py
    ```
2.  The script performs standard **Data Augmentation** on the combined inputs (`ImageDataGenerator` configured with rotation, width/height shifts, shear, zoom, and edge fills) to boost generalization.
3.  It outputs a visual learning curve (accuracy/loss plots for training and validation sets) and renders a **Confusion Matrix** with classification metrics (Precision, Recall, F1-Score) using `scikit-learn`.
4.  Once completed, save the Keras binary weight model to overwrite `handwriting_model.keras`.

---

## 🎨 Premium UI Mockups & Scanning Animations

The frontend offers a highly engaging web interface. When an image is uploaded:
1.  A standard image loading container fades in.
2.  A neon **laser scanning line** is animated up-and-down over the image preview.
3.  An interactive flashing yellow status tracker reads `Scanning...` while the server processes the predictive models.
4.  The results box elegantly fades into view, showing the final verdict in bold typography with colored success banners.

---

## 📜 License
This project is open-source and available under the MIT License.