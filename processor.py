import nltk
import numpy as np
import string
from nltk.corpus import stopwords

def analyze_single_text(text):
    tokens = nltk.word_tokenize(text.lower())
    words = [w for w in tokens if w.isalpha()]
    stop_words = set(stopwords.words('english'))
    content_words = [w for w in words if w not in stop_words]
    sentences = nltk.sent_tokenize(text)

    # Metrics
    avg_word_len = np.mean([len(w) for w in words]) if words else 0
    stopword_ratio = ((len(words) - len(content_words)) / len(words) * 100) if words else 0
    vocab_richness = (len(set(words)) / len(words) * 100) if words else 0
    punc_density = (sum(1 for c in text if c in string.punctuation) / len(text) * 100) if text else 0

    sentence_lengths = [len(nltk.word_tokenize(s)) for s in sentences]
    sentence_variance = np.var(sentence_lengths) if sentence_lengths else 0

    # 🔥 Extra Features
    big_words = [w for w in words if len(w) > 6]
    big_word_ratio = (len(big_words) / len(words) * 100) if words else 0

    formal_phrases = [
        "in order to", "within the domain", "it is important",
        "currently situated", "pursuing", "rigorous"
    ]
    formal_score = sum(1 for phrase in formal_phrases if phrase in text.lower())

    repetition_score = (1 - len(set(words)) / len(words)) * 100 if words else 0

    stats = {
        'Avg Word Len': round(avg_word_len, 2),
        'Stopword Ratio (%)': round(stopword_ratio, 2),
        'Vocab Richness (%)': round(vocab_richness, 2),
        'Punctuation (%)': round(punc_density, 2)
    }

    divergence = []
    ai_points = 0

    # 🔍 Detection Logic
    if avg_word_len > 5.8:
        ai_points += 1
        divergence.append({"Metric": "Word Complexity", "Value": round(avg_word_len,2), "Status": "High (AI)"})
    else:
        divergence.append({"Metric": "Word Complexity", "Value": round(avg_word_len,2), "Status": "Normal"})

    if stopword_ratio < 38:
        ai_points += 1
        divergence.append({"Metric": "Stopword Ratio", "Value": f"{round(stopword_ratio,2)}%", "Status": "Low (AI)"})
    else:
        divergence.append({"Metric": "Stopword Ratio", "Value": f"{round(stopword_ratio,2)}%", "Status": "Normal"})

    if vocab_richness > 85:
        ai_points += 1
        divergence.append({"Metric": "Vocab Richness", "Value": f"{round(vocab_richness,2)}%", "Status": "High (AI)"})
    else:
        divergence.append({"Metric": "Vocab Richness", "Value": f"{round(vocab_richness,2)}%", "Status": "Normal"})

    if sentence_variance < 4:
        ai_points += 1
        divergence.append({"Metric": "Sentence Variation", "Value": round(sentence_variance,2), "Status": "Low (AI)"})
    else:
        divergence.append({"Metric": "Sentence Variation", "Value": round(sentence_variance,2), "Status": "Normal"})

    if big_word_ratio > 30:
        ai_points += 1

    if formal_score > 0:
        ai_points += 1.5

    if repetition_score < 20:
        ai_points += 0.5

    # 🎯 Probability-based output
    ai_score = min(ai_points / 6, 1.0)  # normalize
    ai_percentage = round(ai_score * 100, 2)

    return stats, divergence, ai_percentage