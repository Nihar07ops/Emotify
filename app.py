import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as keras_image
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from PIL import Image
import cv2
import os
from dotenv import load_dotenv

load_dotenv()

# Load your emotion model
model = tf.keras.models.load_model(r'A:\Projects\ML Project\model\emotion_model.h5')
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Spotify API credentials from .env
client_id = os.getenv('SPOTIFY_CLIENT_ID')
client_secret = os.getenv('SPOTIFY_CLIENT_SECRET')
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(client_id=client_id, client_secret=client_secret))

emotion_to_genre = {
    'Happy': 'pop upbeat',
    'Sad': 'acoustic sad',
    'Surprise': 'electronic dance',
    'Neutral': 'chill',
    'Angry': 'rock energetic',
    'Fear': 'ambient calm',
    'Disgust': 'metal'
}

// ...existing code...
def get_tracks_by_emotion(emotion):
    genre = emotion_to_genre.get(emotion, 'pop')
    results = sp.search(q=genre, type='track', limit=5)
    tracks = [(t['name'], t['artists'][0]['name'], t['external_urls']['spotify']) for t in results['tracks']['items']]
    return tracks

def predict_emotion(img_path):
    img = keras_image.load_img(img_path, color_mode='grayscale', target_size=(48,48))
    img_arr = keras_image.img_to_array(img).reshape(1,48,48,1)/255.0
    pred = model.predict(img_arr)
    return emotion_labels[np.argmax(pred)]

# --- Streamlit UI ---
st.title("ML-powered Spotify Music Recommendation (Webcam)")

st.markdown('Capture your mood with webcam and get Spotify music recommendations!')

# Webcam capture button
if st.button('Capture Image from Webcam'):
    cap = cv2.VideoCapture(0)
    st.info("Press 'Space' to capture image, 'ESC' to exit.")
    # Open a window for real-time preview (note: cannot preview in Streamlit, only save and process)
    captured = False
    while not captured:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture image.")
            break
        cv2.imshow('Press Space to Capture', frame)
        key = cv2.waitKey(1)
        if key == 27: # ESC
            break
        elif key == 32: # Space
            cv2.imwrite('webcam_face.jpg', frame)
            captured = True
            break
    cap.release()
    cv2.destroyAllWindows()
    if captured:
        img_raw = Image.open('webcam_face.jpg').convert("L").resize((48,48))
        img_raw.save('temp_face.jpg')
        st.image(img_raw, caption="Captured Image", width=150)
        emotion = predict_emotion('temp_face.jpg')
        st.success(f"Detected Emotion: {emotion}")
        st.info("Fetching music recommendations...")
        tracks = get_tracks_by_emotion(emotion)
        for name, artist, url in tracks:
            st.markdown(f"- [{name} by {artist}]({url})")

st.markdown("Made with ❤️ using Streamlit, TensorFlow, OpenCV, and Spotify Web API.")

