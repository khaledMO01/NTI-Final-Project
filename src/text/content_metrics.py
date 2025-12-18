import numpy as np
import textstat
from nltk.tokenize import sent_tokenize

def compute_content_metrics(text):
    sentences = sent_tokenize(text)
    avg_sentence_length = np.mean([len(s.split()) for s in sentences])

    words = text.lower().split()
    repetition_ratio = 1 - (len(set(words)) / max(len(words), 1))

    readability = textstat.flesch_reading_ease(text)

    return {
        "avg_sentence_length": float(avg_sentence_length),
        "repetition_ratio": float(repetition_ratio),
        "readability": float(readability)
    }
