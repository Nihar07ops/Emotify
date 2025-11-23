"""
Improved Image Processing with Face Detection
Detects and crops faces before emotion detection for better accuracy
"""
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

import numpy as np
from PIL import Image
import os

# Try to load face detector
face_cascade = None
if CV2_AVAILABLE:
    try:
        # Try to load Haar Cascade (built into OpenCV)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if face_cascade.empty():
            face_cascade = None
    except:
        face_cascade = None

def detect_face_opencv(image_path):
    """
    Detect face using OpenCV Haar Cascade
    Returns cropped face image or None
    """
    if face_cascade is None:
        return None
    
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) > 0:
            # Get the largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            x, y, w, h = largest_face
            
            # Add padding (20% on each side)
            padding_w = int(w * 0.2)
            padding_h = int(h * 0.2)
            x = max(0, x - padding_w)
            y = max(0, y - padding_h)
            w = min(img.shape[1] - x, w + 2 * padding_w)
            h = min(img.shape[0] - y, h + 2 * padding_h)
            
            # Crop face
            face_crop = img[y:y+h, x:x+w]
            return face_crop
        return None
    except Exception as e:
        print(f"Error in face detection: {e}")
        return None

def preprocess_image_for_emotion(image_path, use_face_detection=True):
    """
    Preprocess image for emotion detection:
    1. Detect and crop face if possible
    2. Convert to grayscale
    3. Resize to 48x48
    4. Normalize
    
    Returns processed image path
    """
    try:
        # Try face detection first
        if use_face_detection and face_cascade is not None:
            face_crop = detect_face_opencv(image_path)
            if face_crop is not None:
                # Save cropped face temporarily
                temp_face_path = image_path.replace('.jpg', '_face.jpg').replace('.png', '_face.png')
                cv2.imwrite(temp_face_path, face_crop)
                image_path = temp_face_path
        
        # Load and preprocess
        img = Image.open(image_path)
        
        # Convert to grayscale
        img_gray = img.convert('L')
        
        # Resize to 48x48 (model input size)
        img_resized = img_gray.resize((48, 48), Image.LANCZOS)
        
        # Enhance contrast (helps with accuracy)
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(img_resized)
        img_resized = enhancer.enhance(1.2)  # Increase contrast by 20%
        
        # Save processed image
        processed_path = image_path.replace('.jpg', '_processed.jpg').replace('.png', '_processed.png')
        img_resized.save(processed_path)
        
        return processed_path, face_crop is not None
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        # Fallback: just resize without face detection
        try:
            img = Image.open(image_path)
            img_gray = img.convert('L')
            img_resized = img_gray.resize((48, 48), Image.LANCZOS)
            processed_path = image_path.replace('.jpg', '_processed.jpg').replace('.png', '_processed.png')
            img_resized.save(processed_path)
            return processed_path, False
        except:
            return image_path, False

def detect_multiple_faces(image_path):
    """
    Detect all faces in image and return their locations
    """
    if face_cascade is None:
        return []
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        return faces.tolist() if len(faces) > 0 else []
    except:
        return []

