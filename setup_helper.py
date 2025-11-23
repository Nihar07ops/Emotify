"""
Setup helper script to download NLTK data and verify installation
"""
import nltk
import sys
import os

def download_nltk_data():
    """Download required NLTK data for TextBlob"""
    print("Downloading NLTK data for TextBlob...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('brown', quiet=True)
        nltk.download('vader_lexicon', quiet=True)
        print("✅ NLTK data downloaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error downloading NLTK data: {e}")
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'streamlit',
        'tensorflow',
        'numpy',
        'pandas',
        'spotipy',
        'cv2',
        'PIL',
        'dotenv',
        'textblob',
        'vaderSentiment',
        'speech_recognition'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'dotenv':
                from dotenv import load_dotenv
            elif package == 'vaderSentiment':
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            elif package == 'speech_recognition':
                import speech_recognition
            else:
                __import__(package)
            print(f"✅ {package} is installed")
        except ImportError:
            print(f"❌ {package} is NOT installed")
            missing.append(package)
    
    return missing

def check_model():
    """Check if emotion model exists"""
    model_paths = [
        os.path.join('model', 'emotion_model.h5'),
        r'A:\Projects\ML Project\model\emotion_model.h5'
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            print(f"✅ Emotion model found at: {path}")
            return True
    
    print("❌ Emotion model not found!")
    print("   Please ensure 'model/emotion_model.h5' exists")
    print("   Or run 'model/train_model.py' to train a new model")
    return False

def check_env_file():
    """Check if .env file exists"""
    if os.path.exists('.env'):
        print("✅ .env file found")
        # Check if it has Spotify credentials
        with open('.env', 'r') as f:
            content = f.read()
            if 'SPOTIFY_CLIENT_ID' in content and 'SPOTIFY_CLIENT_SECRET' in content:
                print("✅ Spotify credentials found in .env")
                return True
            else:
                print("⚠️  .env file exists but Spotify credentials may be missing")
                return False
    else:
        print("❌ .env file not found!")
        print("   Please create .env file with SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("ML Music Playlist Generator - Setup Helper")
    print("=" * 50)
    print()
    
    print("1. Checking dependencies...")
    missing = check_dependencies()
    print()
    
    if missing:
        print(f"⚠️  Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        print()
    
    print("2. Downloading NLTK data...")
    download_nltk_data()
    print()
    
    print("3. Checking emotion model...")
    check_model()
    print()
    
    print("4. Checking .env file...")
    check_env_file()
    print()
    
    print("=" * 50)
    print("Setup check complete!")
    print("=" * 50)
    print()
    print("If everything looks good, run: streamlit run app.py")

