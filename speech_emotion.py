"""
Speech Emotion Detection Module
Handles speech-to-text conversion and emotion detection from speech
"""
try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    sr = None

import os
from text_emotion import detect_emotion_from_text

# Initialize speech recognizer if available
recognizer = sr.Recognizer() if SPEECH_RECOGNITION_AVAILABLE else None

def record_audio(duration=5):
    """
    Record audio from microphone
    Returns audio data
    """
    if not SPEECH_RECOGNITION_AVAILABLE:
        raise Exception("SpeechRecognition library is not installed. Please install it with: pip install SpeechRecognition")
    
    if recognizer is None:
        raise Exception("Speech recognizer not initialized.")
    
    try:
        with sr.Microphone() as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
        return audio
    except sr.WaitTimeoutError:
        return None
    except OSError as e:
        # Handle microphone not found
        raise Exception("Microphone not found. Please connect a microphone or use audio file upload.")
    except Exception as e:
        raise Exception(f"Error recording audio: {e}")

def speech_to_text(audio_data):
    """
    Convert speech audio to text using Google Speech Recognition
    Falls back to other engines if Google fails
    """
    if not SPEECH_RECOGNITION_AVAILABLE or recognizer is None:
        raise Exception("SpeechRecognition library is not available.")
    
    if audio_data is None:
        return None
    
    text = None
    
    # Try Google Speech Recognition first
    try:
        text = recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        # Speech was unintelligible
        return None
    except sr.RequestError as e:
        # API was unreachable or unresponsive
        raise Exception(f"Could not request results from speech recognition service: {e}")
    except Exception as e:
        # Try alternative engines if available
        try:
            text = recognizer.recognize_sphinx(audio_data)
        except:
            raise Exception(f"Speech recognition failed: {e}")
    
    return text

def detect_emotion_from_speech(audio_data):
    """
    Detect emotion from speech audio
    First converts speech to text, then analyzes emotion
    """
    if audio_data is None:
        return None, "Could not record audio. Please check your microphone."
    
    # Convert speech to text
    text = speech_to_text(audio_data)
    
    if text is None:
        return None, "Could not understand speech. Please try again."
    
    # Detect emotion from transcribed text
    emotion = detect_emotion_from_text(text)
    
    return emotion, text

def process_audio_file(audio_file):
    """
    Process uploaded audio file
    """
    if not SPEECH_RECOGNITION_AVAILABLE or recognizer is None:
        return None, "SpeechRecognition library is not installed. Please install it with: pip install SpeechRecognition"
    
    try:
        # Read audio file
        audio_data = sr.AudioFile(audio_file)
        with audio_data as source:
            audio = recognizer.record(source)
        
        # Convert to text and detect emotion
        text = speech_to_text(audio)
        if text:
            emotion = detect_emotion_from_text(text)
            return emotion, text
        else:
            return None, "Could not transcribe audio file."
    except Exception as e:
        return None, f"Error processing audio: {str(e)}"

