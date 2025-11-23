"""
Text Emotion Detection Module
Analyzes text sentiment and maps it to emotions
"""
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    TextBlob = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    # Initialize VADER sentiment analyzer
    vader_analyzer = SentimentIntensityAnalyzer()
except ImportError:
    VADER_AVAILABLE = False
    vader_analyzer = None

# Emotion keywords mapping
emotion_keywords = {
    'Happy': ['happy', 'joy', 'excited', 'glad', 'cheerful', 'delighted', 'ecstatic', 'pleased', 'great', 'wonderful', 'amazing', 'fantastic'],
    'Sad': ['sad', 'depressed', 'down', 'unhappy', 'miserable', 'sorrow', 'grief', 'lonely', 'disappointed', 'upset'],
    'Angry': ['angry', 'mad', 'furious', 'annoyed', 'irritated', 'frustrated', 'rage', 'hate', 'disgusted'],
    'Fear': ['afraid', 'scared', 'fear', 'worried', 'anxious', 'nervous', 'terrified', 'panic', 'dread'],
    'Surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'wow', 'unexpected', 'incredible'],
    'Neutral': ['okay', 'fine', 'normal', 'alright', 'neutral', 'meh']
}

def detect_emotion_from_text(text):
    """
    Detect emotion from text using multiple approaches:
    1. Keyword matching
    2. VADER sentiment analysis
    3. TextBlob sentiment analysis
    """
    if not text or len(text.strip()) == 0:
        return 'Neutral'
    
    text_lower = text.lower()
    
    # Method 1: Keyword matching (most direct - always available)
    emotion_scores = {emotion: 0 for emotion in emotion_keywords.keys()}
    for emotion, keywords in emotion_keywords.items():
        for keyword in keywords:
            if keyword in text_lower:
                emotion_scores[emotion] += 1
    
    # If strong keyword match, return it
    max_keyword_score = max(emotion_scores.values())
    if max_keyword_score > 0:
        top_emotion = max(emotion_scores, key=emotion_scores.get)
        if max_keyword_score >= 2:  # Strong match
            return top_emotion
    
    # Method 2 & 3: Use sentiment analysis if available
    if VADER_AVAILABLE and vader_analyzer:
        vader_scores = vader_analyzer.polarity_scores(text)
        compound = vader_scores['compound']
        
        if TEXTBLOB_AVAILABLE and TextBlob:
            # Method 3: TextBlob sentiment
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            
            # Combine VADER and TextBlob
            avg_sentiment = (compound + polarity) / 2
        else:
            # Use only VADER
            avg_sentiment = compound
        
        # Map sentiment to emotion
        if avg_sentiment >= 0.3:
            return 'Happy'
        elif avg_sentiment <= -0.3:
            if vader_scores['neg'] > 0.5:
                return 'Angry' if abs(vader_scores['neg']) > abs(vader_scores['neu']) else 'Sad'
            return 'Sad'
        elif abs(compound) > 0.1:
            if compound > 0:
                return 'Surprise'
            else:
                return 'Fear'
        else:
            return 'Neutral'
    else:
        # Fallback: Use keyword matching only
        if max_keyword_score > 0:
            return max(emotion_scores, key=emotion_scores.get)
        return 'Neutral'

