# 🎵 ML-Powered Music Playlist Generator

A comprehensive machine learning application that generates personalized music playlists based on emotion detection from **images**, **text**, and **speech**.

## ✨ Features

### 📷 Image Recognition
- Facial emotion detection using a deep learning CNN model (FER2013 dataset)
- Upload images or capture from webcam
- Detects 7 emotions: Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral

### ✍️ Text Input
- Sentiment analysis using TextBlob and VADER
- Keyword-based emotion detection
- Natural language processing for emotion classification

### 🎤 Speech Input
- Speech-to-text conversion using Google Speech Recognition
- Emotion detection from transcribed speech
- Support for microphone recording and audio file uploads

### 🎵 Music Recommendations
- Integration with Spotify Web API
- Personalized playlist generation based on detected emotions
- Beautiful UI with album artwork and direct Spotify links

## 🚀 Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Spotify Developer Account (for API access)
- Microphone (optional, for speech input)
- Webcam (optional, for image capture)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "ML Project"
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   **Note for Windows users:** PyAudio installation may require additional steps:
   - If you encounter errors installing PyAudio, try:
     ```bash
     pip install pipwin
     pipwin install pyaudio
     ```
   - Or download the appropriate wheel file from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio) and install:
     ```bash
     pip install PyAudio-0.2.11-cp39-cp39-win_amd64.whl
     ```
     (Replace with your Python version)

4. **Set up Spotify API credentials**
   
   Create a `.env` file in the project root:
   ```env
   SPOTIFY_CLIENT_ID=your_client_id_here
   SPOTIFY_CLIENT_SECRET=your_client_secret_here
   ```
   
   To get Spotify credentials:
   - Go to [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
   - Create a new app
   - Copy the Client ID and Client Secret to your `.env` file

5. **Download NLTK data (for TextBlob)**
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('brown')"
   ```
   
   Or run the setup helper script:
   ```bash
   python setup_helper.py
   ```
   This will check all dependencies, download NLTK data, and verify your setup.

6. **Ensure the emotion model exists**
   
   The model should be located at `model/emotion_model.h5`. If it doesn't exist:
   - Run `model/train_model.py` to train a new model (requires FER2013 dataset)
   - Or download a pre-trained model

### Running the Application

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 📁 Project Structure

```
ML Project/
├── app.py                 # Main Streamlit application
├── text_emotion.py        # Text sentiment analysis module
├── speech_emotion.py      # Speech recognition and emotion detection
├── recommend_music.py     # Spotify integration utilities
├── preprocess.py          # Data preprocessing script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .env                  # Environment variables (create this)
├── model/
│   ├── emotion_model.h5  # Trained emotion detection model
│   ├── train_model.py    # Model training script
│   └── test_model.py     # Model testing script
└── Data/
    ├── fer2013.csv       # FER2013 dataset
    ├── X.npy            # Preprocessed image data
    └── y.npy            # Preprocessed labels
```

## 🎯 Usage

### Image Recognition Tab
1. Choose "Upload Image" or "Capture from Webcam"
2. Upload/capture an image containing a face
3. Click "Detect Emotion"
4. View detected emotion and recommended playlist

### Text Input Tab
1. Enter text describing your current mood
2. Click "Analyze Text"
3. View detected emotion and recommended playlist

### Speech Input Tab
1. Choose "Record Audio" or "Upload Audio File"
2. Record/upload audio containing speech
3. Click "Start Recording" or "Analyze Audio"
4. View transcribed text, detected emotion, and recommended playlist

## 🔧 Troubleshooting

### Microphone Issues
- Ensure microphone permissions are granted
- On Windows, check Privacy settings
- Try using audio file upload instead

### Model Loading Errors
- Ensure `model/emotion_model.h5` exists
- Check file paths in `app.py`
- Verify TensorFlow installation

### Spotify API Errors
- Verify credentials in `.env` file
- Check internet connection
- Ensure Spotify app is active in developer dashboard

### Speech Recognition Issues
- Requires internet connection for Google Speech Recognition
- For offline use, install PocketSphinx: `pip install pocketsphinx`
- Check microphone quality and ambient noise

## 🛠️ Technologies Used

- **Streamlit** - Web application framework
- **TensorFlow/Keras** - Deep learning for emotion detection
- **OpenCV** - Image processing
- **Spotify Web API** - Music recommendations
- **TextBlob** - Text sentiment analysis
- **VADER Sentiment** - Advanced sentiment analysis
- **SpeechRecognition** - Speech-to-text conversion
- **PIL/Pillow** - Image manipulation

## 📝 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Support

For issues or questions, please open an issue on the repository.

---

Made with ❤️ using Streamlit, TensorFlow, OpenCV, Spotify API, TextBlob, VADER, and SpeechRecognition
