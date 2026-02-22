import tensorflow as tf
import cv2
import numpy as np
from PIL import Image
import time

class WasteWebcamClassifier:
    def __init__(self, model_path="models/waste_sorter_model.h5"):
        self.model = tf.keras.models.load_model(model_path)
        self.img_height, self.img_width = 224, 224
        self.class_names = ['Non-Recyclable', 'Recyclable']
    
    def classify_frame(self, frame):
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize and preprocess
        img = Image.fromarray(rgb_frame)
        img = img.resize((self.img_width, self.img_height))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        prediction = self.model.predict(img_array, verbose=0)
        confidence = prediction[0][0]
        
        # Determine class and confidence
        class_idx = 1 if confidence > 0.5 else 0
        confidence_percent = confidence * 100 if class_idx == 1 else (1 - confidence) * 100
        
        return self.class_names[class_idx], confidence_percent
    
    def run_webcam(self):
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Press 'q' to quit, 's' to save screenshot")
        
        # FPS calculation
        prev_time = time.time()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Classify frame
            class_name, confidence = self.classify_frame(frame)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Display results on frame
            color = (0, 255, 0) if class_name == 'Recyclable' else (0, 0, 255)
            text = f"{class_name}: {confidence:.2f}% | FPS: {fps:.1f}"
            
            cv2.putText(frame, text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw border
            cv2.rectangle(frame, (5, 5), (frame.shape[1]-5, frame.shape[0]-5), color, 2)
            
            cv2.imshow('AI Waste Sorter', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite("screenshot.jpg", frame)
                print("Screenshot saved!")
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    classifier = WasteWebcamClassifier()
    classifier.run_webcam()