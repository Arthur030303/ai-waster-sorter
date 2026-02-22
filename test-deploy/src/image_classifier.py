import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import sys
import os

class WasteImageClassifier:
    def __init__(self, model_path="models/waste_sorter_model.h5"):
        self.model = tf.keras.models.load_model(model_path)
        self.img_height, self.img_width = 224, 224
        self.class_names = ['Non-Recyclable', 'Recyclable']
    
    def predict(self, image_path):
        # Load and preprocess image
        img = Image.open(image_path)
        img = img.resize((self.img_width, self.img_height))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        prediction = self.model.predict(img_array, verbose=0)
        confidence = prediction[0][0]
        
        # Determine class and confidence
        class_idx = 1 if confidence > 0.5 else 0
        confidence_percent = confidence * 100 if class_idx == 1 else (1 - confidence) * 100
        
        result = {
            'class': self.class_names[class_idx],
            'confidence': f"{confidence_percent:.2f}%",
            'raw_confidence': float(confidence)
        }
        
        return result

def main():
    if len(sys.argv) != 2:
        print("Usage: python src/image_classifier.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found")
        sys.exit(1)
    
    classifier = WasteImageClassifier()
    result = classifier.predict(image_path)
    
    print("\n" + "="*40)
    print("WASTE CLASSIFICATION RESULT")
    print("="*40)
    print(f"Item: {result['class']}")
    print(f"Confidence: {result['confidence']}")
    print("="*40)

if __name__ == "__main__":
    main()