import cv2
import numpy as np
import tensorflow as tf
import json
import sys

def predict_single_image(image_path):
    # 1. Load model and labels
    model = tf.keras.models.load_model('models/best_model.keras')
    with open('models/labels.json', 'r') as f:
        labels_map = json.load(f)
        
    # 2. Read the image in Grayscale matching the training configuration
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[ERROR] Could not read image at path: {image_path}")
        return
        
    # 3. Resize and normalize dimensions
    resized = cv2.resize(img, (64, 64))
    input_tensor = np.expand_dims(np.expand_dims(resized, axis=-1), axis=0)
    
    # 4. Inference
    predictions = model.predict(input_tensor)
    class_idx = np.argmax(predictions)
    confidence = predictions[0][class_idx]
    
    gesture_name = labels_map[str(class_idx)]
    print(f"\nPredicted Gesture: {gesture_name} ({confidence*100:.2f}% Confidence)")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python src/predict_image.py <path_to_image>")
    else:
        predict_single_image(sys.argv[1])