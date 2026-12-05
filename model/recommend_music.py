import os

import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyClientCredentials

load_dotenv()
client_id = os.environ["SPOTIFY_CLIENT_ID"]
client_secret = os.environ["SPOTIFY_CLIENT_SECRET"]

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

def get_music_tracks(emotion):
    genre = emotion_to_genre[emotion]
    result = sp.search(q=genre, type='track', limit=5)
    tracks = [(item['name'], item['external_urls']['spotify']) for item in result['tracks']['items']]
    for name, url in tracks:
        print(f"{name}: {url}")

get_music_tracks('Sad')  # Try other emotions as needed
