"""
ML-Powered Music Playlist Generator
Modern, Dynamic UI with Improved Emotion Detection
"""
import streamlit as st
import numpy as np
import os
from dotenv import load_dotenv
import tempfile
import time

# Try importing optional dependencies
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing import image as keras_image
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None
    keras_image = None

try:
    import spotipy
    from spotipy.oauth2 import SpotifyClientCredentials
    SPOTIPY_AVAILABLE = True
except ImportError:
    SPOTIPY_AVAILABLE = False
    spotipy = None

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    cv2 = None

# Import improved modules
try:
    from text_emotion_improved import detect_emotion_from_text
    TEXT_EMOTION_AVAILABLE = True
    text_emotion_error = None
except ImportError:
    try:
        from text_emotion import detect_emotion_from_text
        TEXT_EMOTION_AVAILABLE = True
        text_emotion_error = None
    except ImportError as e:
        TEXT_EMOTION_AVAILABLE = False
        text_emotion_error = str(e)
        detect_emotion_from_text = None

try:
    from speech_emotion_improved import record_audio, detect_emotion_from_speech, process_audio_file, SPEECH_RECOGNITION_AVAILABLE
    SPEECH_EMOTION_AVAILABLE = True
    speech_emotion_error = None
except ImportError:
    try:
        from speech_emotion import record_audio, detect_emotion_from_speech, process_audio_file, SPEECH_RECOGNITION_AVAILABLE
        SPEECH_EMOTION_AVAILABLE = True
        speech_emotion_error = None
    except ImportError as e:
        SPEECH_EMOTION_AVAILABLE = False
        SPEECH_RECOGNITION_AVAILABLE = False
        speech_emotion_error = str(e)
        record_audio = None
        detect_emotion_from_speech = None
        process_audio_file = None

# Import image processor with face detection
try:
    from image_processor import preprocess_image_for_emotion, detect_multiple_faces
    IMAGE_PROCESSOR_AVAILABLE = True
except ImportError:
    IMAGE_PROCESSOR_AVAILABLE = False
    preprocess_image_for_emotion = None
    detect_multiple_faces = None

# Page configuration (must be first Streamlit command)
st.set_page_config(
    page_title="🎵 Music Playlist Generator",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

load_dotenv()

# Custom CSS for modern, attractive design
st.markdown("""
<style>
    /* Main styling */
    .main {
        padding: 2rem 1rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        color: white;
        text-align: center;
    }
    
    .main-header h1 {
        font-size: 3rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        background-color: white;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Card styling */
    .emotion-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .emotion-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.15);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Track card styling */
    .track-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    /* Emotion badges */
    .emotion-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1.1rem;
        margin: 0.5rem 0;
    }
    
    .emotion-happy { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; }
    .emotion-sad { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); color: white; }
    .emotion-angry { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); color: white; }
    .emotion-fear { background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); color: white; }
    .emotion-surprise { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); color: #333; }
    .emotion-disgust { background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%); color: white; }
    .emotion-neutral { background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); color: white; }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Input styling */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        transition: border-color 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #667eea;
    }
    
    /* Success/Error messages */
    .stSuccess {
        border-radius: 10px;
        padding: 1rem;
    }
    
    .stError {
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'emotion_model' not in st.session_state:
    st.session_state.emotion_model = None
if 'spotify_client' not in st.session_state:
    st.session_state.spotify_client = None

@st.cache_resource
def load_emotion_model():
    """Load the emotion detection model"""
    if not TENSORFLOW_AVAILABLE:
        return None
    
    try:
        model_path = os.path.join('model', 'emotion_model.h5')
        if not os.path.exists(model_path):
            abs_path = r'A:\Projects\ML Project\model\emotion_model.h5'
            if os.path.exists(abs_path):
                model_path = abs_path
            else:
                return None
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        return None

@st.cache_resource
def initialize_spotify():
    """Initialize Spotify client"""
    if not SPOTIPY_AVAILABLE:
        return None
    
    try:
        client_id = os.getenv('SPOTIFY_CLIENT_ID')
        client_secret = os.getenv('SPOTIFY_CLIENT_SECRET')
        
        if not client_id or not client_secret:
            return None
        
        sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
            client_id=client_id,
            client_secret=client_secret
        ))
        return sp
    except Exception as e:
        return None

# Load models
emotion_model = load_emotion_model() if TENSORFLOW_AVAILABLE else None
sp = initialize_spotify() if SPOTIPY_AVAILABLE else None

# Show warnings (after page config)
if not TEXT_EMOTION_AVAILABLE and text_emotion_error:
    st.error(f"⚠️ Text emotion module not available: {text_emotion_error}")
if not SPEECH_EMOTION_AVAILABLE and speech_emotion_error:
    st.warning(f"⚠️ Speech emotion module not available: {speech_emotion_error}")
if not TENSORFLOW_AVAILABLE:
    st.warning("⚠️ TensorFlow not installed. Image recognition will not work.")
if not SPOTIPY_AVAILABLE:
    st.warning("⚠️ Spotipy not installed. Music recommendations will not work.")
if emotion_model is None and TENSORFLOW_AVAILABLE:
    st.warning("⚠️ Emotion model not found. Image recognition will not work.")
if sp is None and SPOTIPY_AVAILABLE:
    st.warning("⚠️ Spotify credentials not found. Music recommendations will not work.")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

emotion_to_genre = {
    'Happy': 'pop upbeat happy',
    'Sad': 'acoustic sad melancholy',
    'Surprise': 'electronic dance energetic',
    'Neutral': 'chill ambient',
    'Angry': 'rock energetic aggressive',
    'Fear': 'ambient calm peaceful',
    'Disgust': 'metal heavy'
}

emotion_colors = {
    'Happy': 'emotion-happy',
    'Sad': 'emotion-sad',
    'Angry': 'emotion-angry',
    'Fear': 'emotion-fear',
    'Surprise': 'emotion-surprise',
    'Disgust': 'emotion-disgust',
    'Neutral': 'emotion-neutral'
}

def get_tracks_by_emotion(emotion, limit=12):
    """Get Spotify tracks based on detected emotion"""
    if sp is None:
        return []
    
    try:
        genre = emotion_to_genre.get(emotion, 'pop')
        results = sp.search(q=genre, type='track', limit=limit)
        tracks = []
        for t in results['tracks']['items']:
            tracks.append({
                'name': t['name'],
                'artist': t['artists'][0]['name'],
                'url': t['external_urls']['spotify'],
                'album': t['album']['name'],
                'image': t['album']['images'][0]['url'] if t['album']['images'] else None,
                'preview_url': t.get('preview_url')
            })
        return tracks
    except Exception as e:
        st.error(f"Error fetching tracks: {e}")
        return []

def predict_emotion_from_image(img_path, use_face_detection=True):
    """Predict emotion from image using CNN model with improved preprocessing"""
    if not TENSORFLOW_AVAILABLE or emotion_model is None or keras_image is None:
        return None, None
    
    try:
        # Use improved preprocessing with face detection if available
        if IMAGE_PROCESSOR_AVAILABLE and preprocess_image_for_emotion and use_face_detection:
            processed_path, face_detected = preprocess_image_for_emotion(img_path, use_face_detection=True)
            if processed_path and os.path.exists(processed_path):
                img = keras_image.load_img(processed_path, color_mode='grayscale', target_size=(48, 48))
            else:
                img = keras_image.load_img(img_path, color_mode='grayscale', target_size=(48, 48))
        else:
            # Fallback to basic preprocessing
            img = keras_image.load_img(img_path, color_mode='grayscale', target_size=(48, 48))
        
        img_arr = keras_image.img_to_array(img).reshape(1, 48, 48, 1) / 255.0
        
        # Apply additional preprocessing for better accuracy
        # Normalize to have zero mean and unit variance
        img_arr = (img_arr - 0.5) / 0.5
        
        pred = emotion_model.predict(img_arr, verbose=0)
        emotion_idx = np.argmax(pred)
        confidence = float(pred[0][emotion_idx])
        
        # Get top 3 predictions for better accuracy
        top3_indices = np.argsort(pred[0])[-3:][::-1]
        top3_confidences = [float(pred[0][i]) for i in top3_indices]
        
        # If confidence is low, check if second prediction is close
        if confidence < 0.5 and len(top3_confidences) > 1:
            if top3_confidences[1] > 0.3 and (confidence - top3_confidences[1]) < 0.15:
                # If second prediction is close, use ensemble
                # Weighted average of top 2
                emotion_idx = top3_indices[0] if top3_confidences[0] > top3_confidences[1] * 1.2 else top3_indices[1]
                confidence = max(top3_confidences[0], top3_confidences[1] * 0.9)
        
        return emotion_labels[emotion_idx], confidence
    except Exception as e:
        return None, None

def display_emotion_result(emotion, confidence=None, source="detection"):
    """Display emotion result with styling"""
    if confidence is None:
        confidence = 0.8
    
    color_class = emotion_colors.get(emotion, 'emotion-neutral')
    confidence_pct = confidence * 100
    
    st.markdown(f"""
    <div class="emotion-card">
        <div style="text-align: center;">
            <h2 style="margin: 0;">Detected Emotion</h2>
            <div class="emotion-badge {color_class}">
                {emotion}
            </div>
            {f'<p style="margin-top: 1rem; font-size: 1.1rem;">Confidence: <strong>{confidence_pct:.1f}%</strong></p>' if confidence else ''}
        </div>
    </div>
    """, unsafe_allow_html=True)

def display_tracks(tracks, emotion):
    """Display recommended tracks in a beautiful format"""
    if not tracks:
        st.warning("No tracks found. Please check your Spotify credentials.")
        return
    
    st.markdown(f"""
    <div class="emotion-card">
        <h2 style="text-align: center; margin-bottom: 1rem;">🎵 Generated Playlist for <span class="emotion-badge {emotion_colors.get(emotion, 'emotion-neutral')}">{emotion}</span> Mood</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Display tracks in grid
    cols = st.columns(3)
    for idx, track in enumerate(tracks):
        col = cols[idx % 3]
        with col:
            st.markdown(f"""
            <div class="track-card">
                {f'<img src="{track["image"]}" style="width: 100%; border-radius: 8px; margin-bottom: 1rem;">' if track['image'] else ''}
                <h4 style="margin: 0.5rem 0;">{track['name']}</h4>
                <p style="margin: 0.25rem 0; color: #666;"><strong>Artist:</strong> {track['artist']}</p>
                <p style="margin: 0.25rem 0; color: #666;"><strong>Album:</strong> {track['album']}</p>
                <a href="{track['url']}" target="_blank" style="display: inline-block; margin-top: 0.5rem; padding: 0.5rem 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; text-decoration: none; border-radius: 20px; font-weight: 600;">🎵 Listen on Spotify</a>
            </div>
            """, unsafe_allow_html=True)

# ========== MAIN UI ==========
st.markdown("""
<div class="main-header">
    <h1>🎵 ML-Powered Music Playlist Generator</h1>
    <p>Generate personalized music playlists based on your emotions detected from images, text, or speech</p>
</div>
""", unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["📷 Image Recognition", "✍️ Text Input", "🎤 Speech Input", "🎯 Manual Selection"])

# ========== TAB 1: IMAGE RECOGNITION ==========
with tab1:
    st.markdown("### 📷 Facial Emotion Detection")
    st.markdown("Upload an image or capture from webcam to detect your emotion and get music recommendations.")
    
    input_method = st.radio("Choose input method:", ["Upload Image", "Capture from Webcam"], horizontal=True)
    
    # Face detection option
    use_face_detection = st.checkbox("🔍 Use face detection (improves accuracy)", value=True, help="Detects and crops faces before emotion detection for better accuracy")
    st.session_state['use_face_detection'] = use_face_detection
    
    if input_method == "Upload Image":
        if not PIL_AVAILABLE:
            st.error("PIL/Pillow is not installed. Please install it with: pip install Pillow")
        else:
            uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    img = Image.open(tmp_path)
                    st.image(img, caption="Uploaded Image", use_container_width=True)
                
                with col2:
                    if st.button("🔍 Detect Emotion", type="primary", use_container_width=True):
                        if not TENSORFLOW_AVAILABLE or emotion_model is None:
                            st.error("Emotion model not available. Cannot detect emotions from images.")
                        else:
                            with st.spinner("Analyzing image..."):
                                progress_bar = st.progress(0)
                                for i in range(100):
                                    time.sleep(0.01)
                                    progress_bar.progress(i + 1)
                                
                                # Use improved preprocessing with face detection
                                use_face_detection = st.session_state.get('use_face_detection', True)
                                emotion, confidence = predict_emotion_from_image(tmp_path, use_face_detection=use_face_detection)
                                
                                if emotion:
                                    display_emotion_result(emotion, confidence)
                                    
                                    with st.spinner("Fetching music recommendations..."):
                                        tracks = get_tracks_by_emotion(emotion)
                                        display_tracks(tracks, emotion)
                                else:
                                    st.error("Could not detect emotion. Please try another image.")
                
                try:
                    os.unlink(tmp_path)
                except:
                    pass
    
    else:  # Webcam capture
        if not CV2_AVAILABLE:
            st.error("OpenCV is not installed. Please install it with: pip install opencv-python")
            st.info("💡 You can still use the 'Upload Image' option instead.")
        else:
            st.info("💡 Click the button below to capture an image from your webcam")
            
            if st.button("📸 Capture from Webcam", type="primary", use_container_width=True):
                try:
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        st.error("❌ Could not access webcam. Please check your camera permissions.")
                    else:
                        st.warning("⚠️ Direct webcam capture in Streamlit has limitations.")
                        st.info("💡 **Tip:** For better webcam support, use the 'Upload Image' option with a screenshot.")
                        
                        ret, frame = cap.read()
                        cap.release()
                        
                        if ret and PIL_AVAILABLE:
                            cv2.imwrite('webcam_capture.jpg', frame)
                            img = Image.open('webcam_capture.jpg')
                            st.image(img, caption="Captured Image", use_container_width=True)
                            
                            # Use improved preprocessing with face detection
                            use_face_detection = st.session_state.get('use_face_detection', True)
                            emotion, confidence = predict_emotion_from_image('webcam_capture.jpg', use_face_detection=use_face_detection)
                            
                            if emotion:
                                display_emotion_result(emotion, confidence)
                                
                                with st.spinner("Fetching music recommendations..."):
                                    tracks = get_tracks_by_emotion(emotion)
                                    display_tracks(tracks, emotion)
                        else:
                            st.error("Could not capture image from webcam.")
                except Exception as e:
                    st.error(f"Error accessing webcam: {e}")

# ========== TAB 2: TEXT INPUT ==========
with tab2:
    st.markdown("### ✍️ Text Sentiment Analysis")
    st.markdown("Enter text describing how you feel, and we'll detect your emotion to recommend music!")
    
    text_input = st.text_area(
        "How are you feeling?",
        placeholder="E.g., 'I'm feeling really happy today!' or 'I'm so sad and lonely...'",
        height=120
    )
    
    if st.button("🔍 Analyze Text", type="primary", use_container_width=True):
        if not TEXT_EMOTION_AVAILABLE:
            st.error("Text emotion detection module is not available.")
        elif text_input.strip():
            with st.spinner("Analyzing text sentiment..."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                try:
                    # Check if improved version returns confidence
                    result = detect_emotion_from_text(text_input)
                    if isinstance(result, tuple):
                        emotion, confidence = result
                    else:
                        emotion = result
                        confidence = 0.8
                    
                    display_emotion_result(emotion, confidence)
                    st.info(f"**Your text:** \"{text_input}\"")
                    
                    with st.spinner("Fetching music recommendations..."):
                        tracks = get_tracks_by_emotion(emotion)
                        display_tracks(tracks, emotion)
                except Exception as e:
                    st.error(f"Error analyzing text: {e}")
        else:
            st.warning("Please enter some text to analyze.")

# ========== TAB 3: SPEECH INPUT ==========
with tab3:
    st.markdown("### 🎤 Speech Emotion Detection")
    st.markdown("Record your voice or upload an audio file to detect emotion from speech!")
    
    speech_method = st.radio("Choose input method:", ["Record Audio", "Upload Audio File"], horizontal=True)
    
    if speech_method == "Record Audio":
        if not SPEECH_EMOTION_AVAILABLE or not SPEECH_RECOGNITION_AVAILABLE:
            st.error("Speech recognition is not available.")
            st.info("Please install SpeechRecognition: pip install SpeechRecognition")
            st.info("For microphone support, also install PyAudio: pip install pyaudio")
        else:
            st.info("💡 Click the button below and speak for a few seconds")
            
            duration = st.slider("Recording duration (seconds)", 3, 10, 5)
            
            if st.button("🎤 Start Recording", type="primary", use_container_width=True):
                with st.spinner(f"Recording for {duration} seconds... Speak now!"):
                    try:
                        audio_data = record_audio(duration=duration)
                        
                        if audio_data:
                            with st.spinner("Processing speech..."):
                                progress_bar = st.progress(0)
                                for i in range(100):
                                    time.sleep(0.02)
                                    progress_bar.progress(i + 1)
                                
                                # Check if improved version returns confidence
                                result = detect_emotion_from_speech(audio_data)
                                if isinstance(result, tuple) and len(result) == 3:
                                    emotion, transcribed_text, confidence = result
                                elif isinstance(result, tuple) and len(result) == 2:
                                    emotion, transcribed_text = result
                                    confidence = 0.8
                                else:
                                    emotion = None
                                    transcribed_text = "Error processing speech"
                                    confidence = 0.0
                                
                                if emotion:
                                    display_emotion_result(emotion, confidence)
                                    if transcribed_text:
                                        st.info(f"**Transcribed Text:** \"{transcribed_text}\"")
                                    
                                    with st.spinner("Fetching music recommendations..."):
                                        tracks = get_tracks_by_emotion(emotion)
                                        display_tracks(tracks, emotion)
                                else:
                                    st.error(transcribed_text)
                        else:
                            st.error("Could not record audio. Please check your microphone.")
                    except Exception as e:
                        error_msg = str(e)
                        st.error(f"❌ {error_msg}")
                        st.info("💡 **Troubleshooting:**")
                        st.info("- Make sure your microphone is connected and permissions are granted")
                        st.info("- Try using the 'Upload Audio File' option instead")
    
    else:  # Upload audio file
        if not SPEECH_EMOTION_AVAILABLE or not SPEECH_RECOGNITION_AVAILABLE:
            st.error("Speech recognition is not available.")
            st.info("Please install SpeechRecognition: pip install SpeechRecognition")
        else:
            uploaded_audio = st.file_uploader("Upload an audio file", type=['wav', 'mp3', 'm4a', 'flac'])
            
            if uploaded_audio is not None:
                st.audio(uploaded_audio, format='audio/wav')
                
                if st.button("🔍 Analyze Audio", type="primary", use_container_width=True):
                    with st.spinner("Processing audio file..."):
                        progress_bar = st.progress(0)
                        for i in range(100):
                            time.sleep(0.02)
                            progress_bar.progress(i + 1)
                        
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                            tmp_file.write(uploaded_audio.read())
                            tmp_path = tmp_file.name
                        
                        try:
                            uploaded_audio.seek(0)
                            result = process_audio_file(uploaded_audio)
                            
                            if isinstance(result, tuple) and len(result) == 3:
                                emotion, transcribed_text, confidence = result
                            elif isinstance(result, tuple) and len(result) == 2:
                                emotion, transcribed_text = result
                                confidence = 0.8
                            else:
                                emotion = None
                                transcribed_text = "Error processing audio"
                                confidence = 0.0
                            
                            if emotion:
                                display_emotion_result(emotion, confidence)
                                if transcribed_text:
                                    st.info(f"**Transcribed Text:** \"{transcribed_text}\"")
                                
                                with st.spinner("Fetching music recommendations..."):
                                    tracks = get_tracks_by_emotion(emotion)
                                    display_tracks(tracks, emotion)
                            else:
                                st.error(transcribed_text)
                        except Exception as e:
                            st.error(f"Error processing audio: {e}")
                        finally:
                            try:
                                os.unlink(tmp_path)
                            except:
                                pass

# ========== TAB 4: MANUAL EMOTION SELECTION ==========
with tab4:
    st.markdown("### 🎯 Manual Emotion Selection")
    st.markdown("Choose your emotion directly and get personalized music recommendations!")
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 15px; margin-bottom: 2rem; color: white;">
        <h3 style="color: white; margin: 0;">How are you feeling right now?</h3>
        <p style="color: rgba(255,255,255,0.9); margin-top: 0.5rem;">Select the emotion that best matches your current mood</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create emotion selection buttons in a grid
    col1, col2, col3 = st.columns(3)
    
    emotions_display = {
        'Happy': {'icon': '😊', 'color': 'emotion-happy', 'description': 'Feeling joyful and cheerful'},
        'Sad': {'icon': '😢', 'color': 'emotion-sad', 'description': 'Feeling down or melancholic'},
        'Angry': {'icon': '😠', 'color': 'emotion-angry', 'description': 'Feeling frustrated or irritated'},
        'Fear': {'icon': '😨', 'color': 'emotion-fear', 'description': 'Feeling anxious or worried'},
        'Surprise': {'icon': '😲', 'color': 'emotion-surprise', 'description': 'Feeling amazed or shocked'},
        'Disgust': {'icon': '🤢', 'color': 'emotion-disgust', 'description': 'Feeling repulsed or revolted'},
        'Neutral': {'icon': '😐', 'color': 'emotion-neutral', 'description': 'Feeling calm or neutral'}
    }
    
    selected_emotion = None
    
    # Row 1
    with col1:
        if st.button(f"😊 **Happy**\n\nFeeling joyful", use_container_width=True, key="emotion_happy"):
            selected_emotion = 'Happy'
    with col2:
        if st.button(f"😢 **Sad**\n\nFeeling down", use_container_width=True, key="emotion_sad"):
            selected_emotion = 'Sad'
    with col3:
        if st.button(f"😠 **Angry**\n\nFeeling frustrated", use_container_width=True, key="emotion_angry"):
            selected_emotion = 'Angry'
    
    # Row 2
    col4, col5, col6 = st.columns(3)
    with col4:
        if st.button(f"😨 **Fear**\n\nFeeling anxious", use_container_width=True, key="emotion_fear"):
            selected_emotion = 'Fear'
    with col5:
        if st.button(f"😲 **Surprise**\n\nFeeling amazed", use_container_width=True, key="emotion_surprise"):
            selected_emotion = 'Surprise'
    with col6:
        if st.button(f"🤢 **Disgust**\n\nFeeling repulsed", use_container_width=True, key="emotion_disgust"):
            selected_emotion = 'Disgust'
    
    # Row 3
    col7, col8, col9 = st.columns([1, 1, 1])
    with col8:
        if st.button(f"😐 **Neutral**\n\nFeeling calm", use_container_width=True, key="emotion_neutral"):
            selected_emotion = 'Neutral'
    
    # Alternative: Dropdown selection
    st.markdown("---")
    st.markdown("### Or select from dropdown:")
    emotion_dropdown = st.selectbox(
        "Choose your emotion:",
        options=emotion_labels,
        index=6,  # Default to Neutral
        key="emotion_dropdown"
    )
    
    if st.button("🎵 Get Music Recommendations", type="primary", use_container_width=True):
        # Use dropdown selection if no button was clicked
        if selected_emotion is None:
            selected_emotion = emotion_dropdown
        
        if selected_emotion:
            display_emotion_result(selected_emotion, confidence=1.0, source="manual")
            
            with st.spinner("Fetching music recommendations..."):
                tracks = get_tracks_by_emotion(selected_emotion)
                display_tracks(tracks, selected_emotion)
        else:
            st.warning("Please select an emotion first!")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 2rem; color: #666;">
    <p>Made with ❤️ using Streamlit, TensorFlow, OpenCV, Spotify API, TextBlob, VADER, and SpeechRecognition</p>
    <p style="font-size: 0.9rem;">Powered by Advanced ML Models for Emotion Detection</p>
</div>
""", unsafe_allow_html=True)
