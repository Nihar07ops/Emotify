# 🚀 Quick Start Guide

Get your ML Music Playlist Generator up and running in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Windows users:** If PyAudio fails, use:
```bash
pip install pipwin
pipwin install pyaudio
```

## Step 2: Setup Spotify API

1. Go to https://developer.spotify.com/dashboard
2. Log in and create a new app
3. Copy your Client ID and Client Secret
4. Create a `.env` file in the project root:
   ```
   SPOTIFY_CLIENT_ID=your_client_id_here
   SPOTIFY_CLIENT_SECRET=your_client_secret_here
   ```

## Step 3: Download NLTK Data

```bash
python setup_helper.py
```

Or manually:
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('brown')"
```

## Step 4: Verify Model

Make sure `model/emotion_model.h5` exists. If not:
- Train a new model: `python model/train_model.py`
- Or download a pre-trained model

## Step 5: Run the App!

```bash
streamlit run app.py
```

The app will open automatically in your browser! 🎉

## Testing the App

### Image Recognition
1. Go to "📷 Image Recognition" tab
2. Upload a face image (or use webcam)
3. Click "Detect Emotion"
4. Enjoy your playlist!

### Text Input
1. Go to "✍️ Text Input" tab
2. Type how you're feeling
3. Click "Analyze Text"
4. Get recommendations!

### Speech Input
1. Go to "🎤 Speech Input" tab
2. Record audio or upload a file
3. Click "Start Recording" or "Analyze Audio"
4. Get your playlist!

## Troubleshooting

**Microphone not working?**
- Check system permissions
- Try uploading an audio file instead
- Verify PyAudio installation

**Model not found?**
- Check `model/emotion_model.h5` exists
- Run `python model/train_model.py` to train

**Spotify errors?**
- Verify `.env` file has correct credentials
- Check internet connection
- Ensure Spotify app is active

**Speech recognition fails?**
- Requires internet for Google Speech Recognition
- Check microphone quality
- Try speaking more clearly

---

Happy listening! 🎵

