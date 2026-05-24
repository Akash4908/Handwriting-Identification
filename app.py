from flask import Flask, request, jsonify
import os
import cv2
import numpy as np
from handtest import predict_handwriting  # Adjust this import according to your setup

app = Flask(__name__)

# Create a directory for uploaded files if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def home():
    return app.send_static_file('frontend.html')  # Serve your HTML file from the static folder

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file pasrt'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Save the uploaded file to the uploads folder
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Perform handwriting prediction
    prediction = predict_handwriting(file_path)

    # Optionally, delete the uploaded file after processing
    os.remove(file_path)

    return jsonify({'prediction': prediction})

@app.route('/favicon.ico')
def favicon():
    return '', 204  # Respond with no content

if __name__ == '__main__':
    app.run(debug=True)