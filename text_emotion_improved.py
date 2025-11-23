"""
Improved Text Emotion Detection Module
Uses advanced NLP techniques and expanded keyword database
"""
import re
import string

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    TextBlob = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    vader_analyzer = SentimentIntensityAnalyzer()
except ImportError:
    VADER_AVAILABLE = False
    vader_analyzer = None

# Expanded and improved emotion keywords with weights
emotion_keywords = {
    'Happy': {
        'strong': ['ecstatic', 'thrilled', 'overjoyed', 'delighted', 'euphoric', 'blissful', 'jubilant'],
        'medium': ['happy', 'joy', 'excited', 'glad', 'cheerful', 'pleased', 'great', 'wonderful', 'amazing', 'fantastic', 'awesome', 'brilliant'],
        'weak': ['good', 'nice', 'fine', 'okay', 'alright', 'pleased', 'satisfied']
    },
    'Sad': {
        'strong': ['devastated', 'heartbroken', 'miserable', 'despondent', 'melancholy', 'grief-stricken'],
        'medium': ['sad', 'depressed', 'down', 'unhappy', 'sorrow', 'grief', 'lonely', 'disappointed', 'upset', 'blue', 'gloomy'],
        'weak': ['tired', 'weary', 'low', 'downcast']
    },
    'Angry': {
        'strong': ['furious', 'enraged', 'livid', 'outraged', 'incensed', 'infuriated'],
        'medium': ['angry', 'mad', 'annoyed', 'irritated', 'frustrated', 'rage', 'hate', 'disgusted', 'aggravated'],
        'weak': ['bothered', 'upset', 'displeased', 'cross']
    },
    'Fear': {
        'strong': ['terrified', 'petrified', 'horrified', 'panic-stricken', 'dreadful'],
        'medium': ['afraid', 'scared', 'fear', 'worried', 'anxious', 'nervous', 'panic', 'dread', 'apprehensive'],
        'weak': ['concerned', 'uneasy', 'troubled']
    },
    'Surprise': {
        'strong': ['astonished', 'flabbergasted', 'stunned', 'bewildered', 'dumbfounded'],
        'medium': ['surprised', 'shocked', 'amazed', 'wow', 'unexpected', 'incredible', 'unbelievable'],
        'weak': ['interesting', 'unusual', 'different']
    },
    'Disgust': {
        'strong': ['revolted', 'repulsed', 'sickened', 'appalled'],
        'medium': ['disgusted', 'grossed out', 'repelled', 'nauseated'],
        'weak': ['unpleasant', 'distasteful']
    },
    'Neutral': {
        'strong': [],
        'medium': ['neutral', 'indifferent', 'impartial'],
        'weak': ['okay', 'fine', 'normal', 'alright', 'meh', 'whatever']
    }
}

# Emotion intensity multipliers
INTENSITY_WEIGHTS = {'strong': 3, 'medium': 2, 'weak': 1}

def preprocess_text(text):
    """Clean and preprocess text"""
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove punctuation (optional, can keep for some analysis)
    # text = text.translate(str.maketrans('', '', string.punctuation))
    
    return text

def detect_emotion_from_text(text):
    """
    Improved emotion detection using multiple techniques:
    1. Weighted keyword matching
    2. VADER sentiment analysis
    3. TextBlob sentiment analysis
    4. Context-aware analysis
    """
    if not text or len(text.strip()) == 0:
        return 'Neutral', 0.5
    
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Method 1: Weighted keyword matching
    emotion_scores = {emotion: 0.0 for emotion in emotion_keywords.keys()}
    
    for emotion, intensity_levels in emotion_keywords.items():
        for intensity, keywords in intensity_levels.items():
            weight = INTENSITY_WEIGHTS.get(intensity, 1)
            for keyword in keywords:
                # Count occurrences with word boundaries
                pattern = r'\b' + re.escape(keyword) + r'\b'
                matches = len(re.findall(pattern, processed_text))
                emotion_scores[emotion] += matches * weight
    
    # Normalize keyword scores
    max_keyword_score = max(emotion_scores.values()) if emotion_scores.values() else 0
    if max_keyword_score > 0:
        for emotion in emotion_scores:
            emotion_scores[emotion] = emotion_scores[emotion] / (max_keyword_score * 2)  # Normalize to 0-0.5
    
    # Method 2 & 3: Sentiment analysis
    sentiment_score = 0.0
    sentiment_confidence = 0.5
    
    if VADER_AVAILABLE and vader_analyzer:
        vader_scores = vader_analyzer.polarity_scores(text)
        compound = vader_scores['compound']
        sentiment_score = compound
        
        # Calculate confidence based on how strong the sentiment is
        sentiment_confidence = abs(compound) + (1 - vader_scores['neu']) * 0.3
        
        if TEXTBLOB_AVAILABLE and TextBlob:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            # Combine VADER and TextBlob (weighted average)
            sentiment_score = (compound * 0.7) + (polarity * 0.3)
            sentiment_confidence = (abs(compound) * 0.7) + (subjectivity * 0.3)
    
    # Map sentiment to emotions with weights
    if sentiment_score >= 0.4:
        emotion_scores['Happy'] += 0.4 * sentiment_confidence
        emotion_scores['Surprise'] += 0.1 * sentiment_confidence
    elif sentiment_score >= 0.2:
        emotion_scores['Happy'] += 0.3 * sentiment_confidence
    elif sentiment_score <= -0.4:
        if sentiment_confidence > 0.6:
            emotion_scores['Angry'] += 0.3 * sentiment_confidence
        emotion_scores['Sad'] += 0.4 * sentiment_confidence
    elif sentiment_score <= -0.2:
        emotion_scores['Sad'] += 0.3 * sentiment_confidence
    elif abs(sentiment_score) > 0.1:
        if sentiment_score > 0:
            emotion_scores['Surprise'] += 0.2 * sentiment_confidence
        else:
            emotion_scores['Fear'] += 0.2 * sentiment_confidence
    else:
        emotion_scores['Neutral'] += 0.3 * sentiment_confidence
    
    # Find the emotion with highest score
    max_score = max(emotion_scores.values())
    detected_emotion = max(emotion_scores, key=emotion_scores.get)
    
    # Calculate confidence (normalize to 0-1)
    confidence = min(max_score, 1.0)
    
    # If confidence is too low, default to Neutral
    if confidence < 0.3:
        detected_emotion = 'Neutral'
        confidence = 0.5
    
    return detected_emotion, confidence

