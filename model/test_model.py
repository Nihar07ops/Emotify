import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model('model/emotion_model.h5')
img_path = r'C:\Users\thopu\Downloads\mod.jpg'
img = image.load_img(img_path, color_mode='grayscale', target_size=(48,48))
img_arr = image.img_to_array(img).reshape(1, 48, 48, 1) / 255.0
pred = model.predict(img_arr)
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']
print("Detected Emotion:", emotion_labels[np.argmax(pred)])
