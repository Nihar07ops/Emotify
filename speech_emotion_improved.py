"""
Improved Speech Emotion Detection Module
Uses audio feature extraction for better emotion detection
"""
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    sr = None

try:
    import librosa
    import numpy as np
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    librosa = None

import os
import tempfile
from text_emotion_improved import detect_emotion_from_text

# Initialize speech recognizer if available
recognizer = sr.Recognizer() if SPEECH_RECOGNITION_AVAILABLE else None

def extract_audio_features(audio_path):
    """
    Extract audio features for emotion detection:
    - Pitch (fundamental frequency)
    - Energy (RMS energy)
    - Spectral features
    - MFCC (Mel-frequency cepstral coefficients)
    """
    if not LIBROSA_AVAILABLE:
        return None
    
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, sr=22050, duration=5.0)
        
        # Extract features
        features = {}
        
        # Pitch (fundamental frequency)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        features['pitch_mean'] = pitch_mean
        
        # Energy (RMS)
        rms = librosa.feature.rms(y=y)[0]
        features['energy_mean'] = np.mean(rms)
        features['energy_std'] = np.std(rms)
        
        # Zero crossing rate (indicates speech vs silence)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        
        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        
        # MFCC (13 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfccs, axis=1).tolist()
        
        return features
    except Exception as e:
        print(f"Error extracting audio features: {e}")
        return None

def analyze_audio_features(features):
    """
    Analyze audio features to infer emotion
    Based on research on acoustic correlates of emotion
    """
    if not features:
        return None
    
    emotion_scores = {
        'Happy': 0.0,
        'Sad': 0.0,
        'Angry': 0.0,
        'Fear': 0.0,
        'Surprise': 0.0,
        'Neutral': 0.0
    }
    
    # High pitch and energy -> Happy, Surprise
    if features.get('pitch_mean', 0) > 200:
        emotion_scores['Happy'] += 0.3
        emotion_scores['Surprise'] += 0.2
    elif features.get('pitch_mean', 0) < 100:
        emotion_scores['Sad'] += 0.3
    
    # High energy -> Angry, Happy
    if features.get('energy_mean', 0) > 0.1:
        emotion_scores['Angry'] += 0.2
        emotion_scores['Happy'] += 0.2
    elif features.get('energy_mean', 0) < 0.05:
        emotion_scores['Sad'] += 0.3
        emotion_scores['Neutral'] += 0.2
    
    # High energy variation -> Angry, Fear
    if features.get('energy_std', 0) > 0.05:
        emotion_scores['Angry'] += 0.2
        emotion_scores['Fear'] += 0.2
    
    # High ZCR -> Angry, Fear (more speech activity)
    if features.get('zcr_mean', 0) > 0.1:
        emotion_scores['Angry'] += 0.2
        emotion_scores['Fear'] += 0.1
    
    return emotion_scores

def record_audio(duration=5):
    """Record audio from microphone"""
    if not SPEECH_RECOGNITION_AVAILABLE:
        raise Exception("SpeechRecognition library is not installed.")
    
    if recognizer is None:
        raise Exception("Speech recognizer not initialized.")
    
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
        return audio
    except sr.WaitTimeoutError:
        return None
    except OSError:
        raise Exception("Microphone not found. Please connect a microphone or use audio file upload.")
    except Exception as e:
        raise Exception(f"Error recording audio: {e}")

def speech_to_text(audio_data):
    """Convert speech audio to text"""
    if not SPEECH_RECOGNITION_AVAILABLE or recognizer is None:
        raise Exception("SpeechRecognition library is not available.")
    
    if audio_data is None:
        return None
    
    try:
        text = recognizer.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return None
    except sr.RequestError as e:
        raise Exception(f"Could not request results from speech recognition service: {e}")
    except Exception as e:
        raise Exception(f"Speech recognition failed: {e}")

def detect_emotion_from_speech(audio_data, audio_path=None):
    """
    Detect emotion from speech using both text and audio features
    """
    if audio_data is None:
        return None, "Could not record audio. Please check your microphone.", 0.0
    
    # Convert speech to text
    text = speech_to_text(audio_data)
    
    if text is None:
        return None, "Could not understand speech. Please try again.", 0.0
    
    # Detect emotion from text
    text_emotion, text_confidence = detect_emotion_from_text(text)
    
    # If we have audio file, extract features
    audio_emotion_scores = None
    if audio_path and LIBROSA_AVAILABLE:
        features = extract_audio_features(audio_path)
        if features:
            audio_emotion_scores = analyze_audio_features(features)
    
    # Combine text and audio analysis
    if audio_emotion_scores:
        # Weighted combination: 70% text, 30% audio
        final_emotion = text_emotion
        final_confidence = text_confidence * 0.7
        
        # Add audio contribution
        if audio_emotion_scores.get(text_emotion, 0) > 0:
            final_confidence += 0.3
        else:
            # Check if audio suggests different emotion
            max_audio_emotion = max(audio_emotion_scores, key=audio_emotion_scores.get)
            if audio_emotion_scores[max_audio_emotion] > 0.3:
                # If audio strongly suggests different emotion, consider it
                final_confidence = (text_confidence * 0.6) + (audio_emotion_scores[max_audio_emotion] * 0.4)
                if audio_emotion_scores[max_audio_emotion] > 0.5:
                    final_emotion = max_audio_emotion
    else:
        final_emotion = text_emotion
        final_confidence = text_confidence
    
    return final_emotion, text, min(final_confidence, 1.0)

def process_audio_file(audio_file):
    """Process uploaded audio file"""
    if not SPEECH_RECOGNITION_AVAILABLE or recognizer is None:
        return None, "SpeechRecognition library is not installed.", 0.0
    
    try:
        # Save to temporary file for feature extraction
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(audio_file.read())
            tmp_path = tmp_file.name
        
        # Read audio file for speech recognition
        audio_file.seek(0)  # Reset file pointer
        audio_data = sr.AudioFile(audio_file)
        with audio_data as source:
            audio = recognizer.record(source)
        
        # Detect emotion with audio features
        emotion, text, confidence = detect_emotion_from_speech(audio, tmp_path)
        
        # Clean up
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        if emotion:
            return emotion, text, confidence
        else:
            return None, text or "Could not transcribe audio file.", 0.0
    except Exception as e:
        return None, f"Error processing audio: {str(e)}", 0.0

