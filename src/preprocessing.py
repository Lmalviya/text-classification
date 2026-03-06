import re
import string
import nltk
import unicodedata
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK data is downloaded
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('punkt')


class Preprocessing:
    def __init__(self):
        self.stopwords = set(stopwords.words('english'))
        self.punctuation = string.punctuation
        self.url_pattern = r'http\S+|www\.\S+'
        self.html_pattern = r'<.*?>'
        self.emoji_pattern = r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]'
        self.number_pattern = r'\d+'
        self.whitespace_pattern = r'\s+'
        self.mention_pattern = r'@\w+'       # e.g., @username
        self.hashtag_pattern = r'#\w+'       # e.g., #topic
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    # ------------------------------------------------------------------ #
    # Step 1: Lowercasing
    # ------------------------------------------------------------------ #
    def to_lowercase(self, text):
        """Convert all characters in text to lowercase."""
        return text.lower()

    # ------------------------------------------------------------------ #
    # Step 2: Remove URLs
    # ------------------------------------------------------------------ #
    def remove_url(self, text):
        """Remove URLs (http/https/www) from text."""
        return re.sub(self.url_pattern, '', text)

    # ------------------------------------------------------------------ #
    # Step 3: Remove HTML Tags
    # ------------------------------------------------------------------ #
    def remove_html(self, text):
        """Remove HTML tags from text."""
        return re.sub(self.html_pattern, '', text)

    # ------------------------------------------------------------------ #
    # Step 4: Remove Emojis
    # ------------------------------------------------------------------ #
    def remove_emoji(self, text):
        """Remove emoji characters from text."""
        return re.sub(self.emoji_pattern, '', text)

    # ------------------------------------------------------------------ #
    # Step 5: Remove Mentions and Hashtags
    # ------------------------------------------------------------------ #
    def remove_mentions(self, text):
        """Remove @mentions from text (common in social media data)."""
        return re.sub(self.mention_pattern, '', text)

    def remove_hashtags(self, text):
        """Remove #hashtags from text (common in social media data)."""
        return re.sub(self.hashtag_pattern, '', text)

    # ------------------------------------------------------------------ #
    # Step 6: Remove Numbers
    # ------------------------------------------------------------------ #
    def remove_number(self, text):
        """Remove numeric digits from text."""
        return re.sub(self.number_pattern, '', text)

    # ------------------------------------------------------------------ #
    # Step 7: Remove Punctuation
    # ------------------------------------------------------------------ #
    def remove_punctuation(self, text):
        """Remove punctuation characters from text."""
        return ''.join([char for char in text if char not in self.punctuation])

    # ------------------------------------------------------------------ #
    # Step 8: Remove Stopwords
    # ------------------------------------------------------------------ #
    def remove_stopwords(self, text):
        """Remove common stopwords that carry little semantic meaning."""
        return ' '.join([word for word in text.split() if word not in self.stopwords])

    # ------------------------------------------------------------------ #
    # Step 9: Normalize Whitespace
    # ------------------------------------------------------------------ #
    def remove_whitespace(self, text):
        """Collapse multiple whitespace characters into a single space and strip."""
        return re.sub(self.whitespace_pattern, ' ', text).strip()

    # ------------------------------------------------------------------ #
    # Step 10: Stemming
    # ------------------------------------------------------------------ #
    def stemming(self, text):
        """Reduce words to their root/stem using Porter Stemmer."""
        return ' '.join([self.stemmer.stem(word) for word in text.split()])

    # ------------------------------------------------------------------ #
    # Step 11: Lemmatization (alternative / complement to stemming)
    # ------------------------------------------------------------------ #
    def lemmatize(self, text):
        """Reduce words to their base dictionary form using WordNet Lemmatizer."""
        return ' '.join([self.lemmatizer.lemmatize(word) for word in text.split()])

    # ------------------------------------------------------------------ #
    # Full Pipeline
    # ------------------------------------------------------------------ #
    def preprocess(self, text, use_stemming=True):
        """
        Apply the full preprocessing pipeline to a given text string.

        Steps applied (in order):
          1. Lowercase
          2. Remove URLs
          3. Remove HTML tags
          4. Remove emojis
          5. Remove @mentions and #hashtags
          6. Remove numbers
          7. Remove punctuation
          8. Remove stopwords
          9. Normalize whitespace
         10. Stemming  (if use_stemming=True)
             OR Lemmatization (if use_stemming=False)
        """
        text = self.to_lowercase(text)
        text = self.remove_url(text)
        text = self.remove_html(text)
        text = self.remove_emoji(text)
        text = self.remove_mentions(text)
        text = self.remove_hashtags(text)
        text = self.remove_number(text)
        text = self.remove_punctuation(text)
        text = self.remove_stopwords(text)
        text = self.remove_whitespace(text)
        if use_stemming:
            text = self.stemming(text)
        else:
            text = self.lemmatize(text)
        return text