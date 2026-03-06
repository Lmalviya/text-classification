# 01 — Text Preprocessing in NLP

> **Context:** Before feeding raw text to any machine learning model, we must clean and standardise it. This series of steps is called **text preprocessing**. The goal is to reduce noise, normalise vocabulary, and produce a consistent representation that helps the model learn meaningful patterns.

---

## Table of Contents

1. [Why Text Preprocessing?](#why-text-preprocessing)
2. [Step 1 — Lowercasing](#step-1--lowercasing)
3. [Step 2 — Remove URLs](#step-2--remove-urls)
4. [Step 3 — Remove HTML Tags](#step-3--remove-html-tags)
5. [Step 4 — Remove Emojis](#step-4--remove-emojis)
6. [Step 5 — Remove Mentions & Hashtags](#step-5--remove-mentions--hashtags)
7. [Step 6 — Remove Numbers](#step-6--remove-numbers)
8. [Step 7 — Remove Punctuation](#step-7--remove-punctuation)
9. [Step 8 — Remove Stopwords](#step-8--remove-stopwords)
10. [Step 9 — Normalize Whitespace](#step-9--normalize-whitespace)
11. [Step 10 — Stemming](#step-10--stemming)
12. [Step 11 — Lemmatization](#step-11--lemmatization)
13. [Stemming vs. Lemmatization — When to Use Which?](#stemming-vs-lemmatization--when-to-use-which)
14. [Full Pipeline Order](#full-pipeline-order)
15. [Quick Reference Table](#quick-reference-table)

---

## Why Text Preprocessing?

Raw text from websites, forums, or datasets is messy:

```
"AMAZING product!!! 😍 Check it out → http://bit.ly/abc #Deal @JohnDoe <b>BUY NOW</b>"
```

A model seeing this would treat `"AMAZING"`, `"Amazing"`, and `"amazing"` as **three different words**, URLs and HTML tags would waste vocabulary slots, and punctuation clutter would obscure real signal.

**Text preprocessing solves this by:**

- Reducing the vocabulary size → faster training, less overfitting
- Making the same word map to the same token (`"Running"` == `"running"`)
- Removing noise that has no predictive value (URLs, HTML, emojis in most tasks)
- Helping the model focus on semantically meaningful content

> **Rule of thumb:** The cleaner and more consistent your input, the better and faster your model learns.

---

## Step 1 — Lowercasing

### Definition
Converting every character in the text to its lowercase equivalent.

### Why we need it
Models treat `"Apple"` and `"apple"` as completely different tokens unless we normalise case. Lowercasing ensures the same word is always represented identically, regardless of its position in a sentence.

### Example
```
Before → "The QUICK Brown Fox Jumps"
After  → "the quick brown fox jumps"
```

### Code (`preprocessing.py`)
```python
def to_lowercase(self, text):
    return text.lower()
```

### ⚠️ When to be careful
- Named Entity Recognition (NER): lowercasing `"Apple"` (company) loses information vs `"apple"` (fruit).
- Sentiment tasks on social media: `"WOW"` vs `"wow"` can carry different intensity.

---

## Step 2 — Remove URLs

### Definition
Detecting and deleting hyperlinks (`http://...`, `https://...`, `www....`) from text.

### Why we need it
URLs are usually meaningless for classification — they don't carry sentiment or topic information, they inflate vocabulary size, and they are always unique (so the model can never generalise from them).

### Example
```
Before → "Read more at https://example.com/article?id=42"
After  → "Read more at "
```

### Regex Pattern Used
```python
r'http\S+|www\.\S+'
```

### Code (`preprocessing.py`)
```python
def remove_url(self, text):
    return re.sub(self.url_pattern, '', text)
```

---

## Step 3 — Remove HTML Tags

### Definition
Stripping HTML markup elements such as `<b>`, `<p>`, `<div>`, etc., from the text.

### Why we need it
Text scraped from the web often contains raw HTML. Tags like `<br>`, `<p>`, `<strong>` contribute zero linguistic value and add noise to the feature space.

### Example
```
Before → "<p>This is a <b>great</b> product!</p>"
After  → "This is a great product!"
```

### Regex Pattern Used
```python
r'<.*?>'    # non-greedy match: grab everything between < and >
```

### Code (`preprocessing.py`)
```python
def remove_html(self, text):
    return re.sub(self.html_pattern, '', text)
```

### ⚠️ Note
For production-level scraping, use `BeautifulSoup` (`bs4`) which handles malformed HTML better:
```python
from bs4 import BeautifulSoup
text = BeautifulSoup(raw_html, "html.parser").get_text()
```

---

## Step 4 — Remove Emojis

### Definition
Removing Unicode emoji characters (e.g., 😊 🎉 🔥) from the text.

### Why we need it
Most classical ML models (Logistic Regression, Naive Bayes, SVM) and TF-IDF pipelines cannot handle emoji Unicode codepoints. They bloat the vocabulary and can cause encoding errors. For **sentiment analysis**, you may want to *keep* or *replace* them with text labels instead of removing them.

### Example
```
Before → "Love this 😍🔥 so much!"
After  → "Love this  so much!"
```

### Regex Pattern Used
```python
r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]'
# Covers: emoticons, misc symbols, transport, flags
```

### Code (`preprocessing.py`)
```python
def remove_emoji(self, text):
    return re.sub(self.emoji_pattern, '', text)
```

### 💡 Alternative: Replace with description
```python
import emoji
text = emoji.demojize("Love this 😍")  # → "Love this :heart_eyes:"
```

---

## Step 5 — Remove Mentions & Hashtags

### Definition
- **Mentions** (`@username`): References to other users, common in tweets and social media.
- **Hashtags** (`#topic`): Tags used to categorize posts.

### Why we need it
Mentions (`@JaneDoe`) are almost always specific usernames with no generalizable meaning — they inflate vocabulary and cause data sparsity. Hashtags can be useful or noisy depending on the task:
- For **topic classification**, the hashtag word (without `#`) can be informative.
- For **spam detection**, the raw hashtag is just noise.

### Example
```
Before → "Great event @JohnDoe! #MachineLearning #AI"
After (mentions+hashtags removed) → "Great event  !"
After (only # removed, word kept): → "Great event  MachineLearning AI"
```

### Code (`preprocessing.py`)
```python
def remove_mentions(self, text):
    return re.sub(self.mention_pattern, '', text)   # r'@\w+'

def remove_hashtags(self, text):
    return re.sub(self.hashtag_pattern, '', text)   # r'#\w+'
```

### 💡 Tip — Keep hashtag content
If you want to keep the text of the hashtag:
```python
text = re.sub(r'#(\w+)', r'\1', text)  # removes # but keeps the word
```

---

## Step 6 — Remove Numbers

### Definition
Deleting numeric digits (`0–9`) and numeric sequences from the text.

### Why we need it
In most text classification tasks (sentiment, topic), specific numbers carry little semantic meaning. `"I have 3 cats"` vs `"I have 7 cats"` — the number rarely changes the sentiment or topic. Numbers also create a huge variety of tokens that the model will rarely see again (data sparsity).

### Example
```
Before → "There are 42 messages and 3 unread emails."
After  → "There are  messages and  unread emails."
```

### Code (`preprocessing.py`)
```python
def remove_number(self, text):
    return re.sub(self.number_pattern, '', text)  # r'\d+'
```

### 💡 Alternative: Replace numbers with a placeholder
```python
text = re.sub(r'\d+', '<NUM>', text)
```
This preserves the *presence* of a number while normalizing its value.

---

## Step 7 — Remove Punctuation

### Definition
Deleting characters like `.`, `,`, `!`, `?`, `"`, `'`, `(`, `)`, etc.

### Why we need it
Punctuation is usually irrelevant for bag-of-words or TF-IDF based models. `"good!"` and `"good"` should map to the same token. Leaving punctuation in causes vocabulary explosion — `"good"`, `"good!"`, `"good?"`, `"good,"` would all be treated as distinct tokens.

### Example
```
Before → "Wow, this is great! I love it."
After  → "Wow this is great I love it"
```

### Code (`preprocessing.py`)
```python
def remove_punctuation(self, text):
    return ''.join([char for char in text if char not in self.punctuation])
    # self.punctuation = string.punctuation
    # → !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
```

### ⚠️ When to be careful
- Contractions: `"don't"` → `"dont"` (loses semantics). Consider expanding contractions first.
- Sentiment analysis: `"!"` can signal strong positive/negative emotion — removing it loses signal.

---

## Step 8 — Remove Stopwords

### Definition
**Stopwords** are high-frequency words that appear in almost every document and carry little to no discriminative information for classification. Examples: `"the"`, `"is"`, `"a"`, `"an"`, `"in"`, `"and"`, `"of"`.

### Why we need it
Stopwords dominate word counts. If not removed:
- They inflate TF-IDF scores for meaningless words.
- They make it harder for the model to focus on meaningful words.
- They increase feature vector size unnecessarily.

### Example
```
Before → "the movie is a great piece of art"
After  → "movie great piece art"
```

### Code (`preprocessing.py`)
```python
def remove_stopwords(self, text):
    return ' '.join([word for word in text.split() if word not in self.stopwords])
    # self.stopwords = set(nltk.corpus.stopwords.words('english'))
```

### Standard English Stopwords (sample)
```
a, an, the, is, are, was, were, be, been, being,
have, has, had, do, does, did, will, would, could,
shall, should, may, might, must, can, on, in, at,
to, for, of, with, by, from, as, this, that, it...
```

### ⚠️ When to be careful
- `"not"` is technically a stopword but is **critical for sentiment analysis**. `"not good"` vs `"good"` are opposites. Consider a custom stopword list that excludes negation words.

---

## Step 9 — Normalize Whitespace

### Definition
Replacing any sequence of whitespace characters (spaces, tabs, newlines) with a single space, and stripping leading/trailing whitespace.

### Why we need it
After removing URLs, punctuation, numbers, and stopwords, you end up with uneven spacing:
```
"love   this   product"
```
This makes tokenization (`text.split()`) behave unpredictably in some edge cases and looks messy. Normalizing ensures clean, consistent token boundaries.

### Example
```
Before → "  love   this\t product  \n amazing  "
After  → "love this product amazing"
```

### Code (`preprocessing.py`)
```python
def remove_whitespace(self, text):
    return re.sub(self.whitespace_pattern, ' ', text).strip()
    # r'\s+' matches any whitespace (space, tab, newline, etc.)
```

### 💡 Best Practice
Always apply whitespace normalization as the **last cleanup step**, after all removals are done.

---

## Step 10 — Stemming

### Definition
**Stemming** is the process of reducing a word to its word *stem* (root form) by chopping off suffixes using heuristic rules. It does **not** always produce a real dictionary word.

### Why we need it
Words like `"running"`, `"runner"`, `"runs"` all come from the root concept of *run*. Without stemming, TF-IDF or a count vectorizer treats them as completely different features. Stemming collapses them, reducing vocabulary size.

### Example
| Original Word | Porter Stemmed |
|---------------|---------------|
| running       | run           |
| runner        | runner        |
| happiness     | happi         |
| studies       | studi         |
| beautiful     | beauti        |

> Note: `"happi"` and `"beauti"` are **not** real words — this is the trade-off of stemming.

### Code (`preprocessing.py`)
```python
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

def stemming(self, text):
    return ' '.join([self.stemmer.stem(word) for word in text.split()])
```

### Popular Stemming Algorithms
| Algorithm       | Aggressiveness | Notes                        |
|-----------------|---------------|------------------------------|
| Porter Stemmer  | Moderate      | Most widely used in research |
| Snowball Stemmer| Moderate+     | Improved Porter, multilingual|
| Lancaster Stemmer| Very Aggressive| Often over-stems            |

---

## Step 11 — Lemmatization

### Definition
**Lemmatization** reduces a word to its **lemma** — the canonical, dictionary base form of the word — using vocabulary and morphological analysis. Unlike stemming, it always produces a real, valid word.

### Why we need it
Lemmatization is more linguistically accurate than stemming. It uses the part-of-speech context (noun, verb, adjective) to find the correct base form.

### Example
| Original Word | Stemmed (Porter) | Lemmatized (WordNet) |
|---------------|-----------------|----------------------|
| running       | run             | run                  |
| better        | better          | good                 |
| studies       | studi           | study                |
| geese         | gees            | goose                |
| corpora       | corpora         | corpus               |

> `"better"` → `"good"` is something stemming **cannot** do. Lemmatization understands it's the comparative of "good".

### Code (`preprocessing.py`)
```python
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

def lemmatize(self, text):
    return ' '.join([self.lemmatizer.lemmatize(word) for word in text.split()])
```

### Advanced: POS-aware Lemmatization
```python
from nltk import pos_tag, word_tokenize
from nltk.corpus import wordnet

def get_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('N'): return wordnet.NOUN
    elif tag.startswith('R'): return wordnet.ADV
    else: return wordnet.NOUN

tokens = word_tokenize("He is running faster")
tagged = pos_tag(tokens)
lemmas = [lemmatizer.lemmatize(w, get_wordnet_pos(t)) for w, t in tagged]
# → ['He', 'be', 'run', 'fast']
```

---

## Stemming vs. Lemmatization — When to Use Which?

| Criteria               | Stemming                        | Lemmatization                   |
|------------------------|---------------------------------|---------------------------------|
| Speed                  | ✅ Fast (rule-based)             | 🔶 Slower (needs dictionary)    |
| Output always a word?  | ❌ No (`happi`, `studi`)         | ✅ Yes (`happy`, `study`)        |
| Accuracy               | 🔶 Moderate                     | ✅ High                          |
| Needs POS info?        | ❌ No                            | 🔶 Optional but recommended     |
| Best for               | Large datasets, speed priority  | Smaller datasets, accuracy priority |

**Rule of thumb for classification:**
- Use **stemming** when you have a large corpus and speed matters (e.g., news classification at scale).
- Use **lemmatization** when you need linguistic precision (e.g., legal document analysis, QA systems).

---

## Full Pipeline Order

The order of steps matters. Here is the recommended sequence:

```
Raw Text
   │
   ▼
 1. Lowercase              → normalise casing
   │
   ▼
 2. Remove URLs            → strip http/www links
   │
   ▼
 3. Remove HTML Tags       → strip <tag> markup
   │
   ▼
 4. Remove Emojis          → strip unicode emoji
   │
   ▼
 5. Remove Mentions/Tags   → strip @user and #hashtag
   │
   ▼
 6. Remove Numbers         → strip digits
   │
   ▼
 7. Remove Punctuation     → strip !"#$%...
   │
   ▼
 8. Remove Stopwords       → strip "the", "is", "a"...
   │
   ▼
 9. Normalize Whitespace   → collapse spaces
   │
   ▼
10. Stemming OR Lemmatization → reduce to base form
   │
   ▼
 Clean Text (ready for vectorization)
```

**Why this order?**
- Lowercase *before* stopword removal ensures `"The"` is caught by the stopword list (which has `"the"`).
- URL/HTML removal *before* punctuation removal ensures the `.` inside URLs is handled by the URL regex, not left as a stray period.
- Punctuation *before* stopwords ensures `"don't"` doesn't become `"dont"` and then fail to match stopwords.
- Whitespace normalization is *last* because all previous removals create extra gaps.

---

## Quick Reference Table

| Step | Function | Input Example | Output Example | Removes/Changes |
|------|----------|--------------|----------------|-----------------|
| 1 | `to_lowercase` | `"Hello World"` | `"hello world"` | Capital letters |
| 2 | `remove_url` | `"visit http://ai.com"` | `"visit "` | URLs |
| 3 | `remove_html` | `"<b>bold</b>"` | `"bold"` | HTML tags |
| 4 | `remove_emoji` | `"great 😍"` | `"great "` | Emoji Unicode |
| 5 | `remove_mentions` | `"hey @alice"` | `"hey "` | @mentions |
| 5 | `remove_hashtags` | `"love #AI"` | `"love "` | #hashtags |
| 6 | `remove_number` | `"3 cats 7 dogs"` | `" cats  dogs"` | Digits |
| 7 | `remove_punctuation` | `"wow! great."` | `"wow great"` | Punctuation |
| 8 | `remove_stopwords` | `"this is a cat"` | `"cat"` | Common filler words |
| 9 | `remove_whitespace` | `"a   b  c"` | `"a b c"` | Extra spaces |
| 10 | `stemming` | `"running easily"` | `"run easili"` | Suffix (heuristic) |
| 11 | `lemmatize` | `"better geese"` | `"good goose"` | Inflection (lookup) |

---

> **Next Step:** Once text is clean, the next stage is **Feature Extraction / Vectorization** — turning the text into numbers the model can learn from (e.g., Bag of Words, TF-IDF, Word Embeddings).
> See `02_feature_extraction.md` (coming soon).
