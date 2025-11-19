import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

client_id = 'ff0aed6652ea4babb9d16cb6b6c438c9'
client_secret = '64e24c73db8b4c43bc9a94180b409c81'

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
