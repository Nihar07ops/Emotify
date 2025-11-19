from flask import Flask, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

@app.route('/', methods=['GET'])
def home():
    return '''<form action="/predict" method="POST" enctype="multipart/form-data">
                <input type="file" name="img" />
                <input type="submit" />
              </form>'''

@app.route('/predict', methods=['POST'])
def predict():
    f = request.files['img']
    f.save('temp.jpg')
    model = tf.keras.models.load_model('model/emotion_model.h5')
    img = image.load_img('temp.jpg', color_mode='grayscale', target_size=(48,48))
    img_arr = image.img_to_array(img).reshape(1,48,48,1)/255.0
    pred = model.predict(img_arr)
    detected = emotion_labels[np.argmax(pred)]
    return f'Detected emotion: {detected}'

if __name__ == "__main__":
    app.run(debug=True)
