import json
import re
from tqdm import tqdm #type: ignore
import spacy #type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer #type: ignore

# Load spaCy model for POS tagging and lemmatization
nlp = spacy.load("en_core_web_sm")

# Load and clean raw sentences
with open("raw_sentences.txt", "r", encoding="utf-8") as f:
    raw_sentences = [line.strip() for line in f if line.strip()]

def clean_text(text):
    text = re.sub(r"^\d+\.\s*", "", text)  # remove leading numbers like "15. "
    return text.replace("’", "'").replace("“", '"').replace("”", '"')  # normalize quotes

sentences = [clean_text(s) for s in raw_sentences]

# TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(sentences)
feature_names = vectorizer.get_feature_names_out()

# Extract top TF-IDF keywords for a sentence
def extract_keywords_tfidf(sentence_index, top_n=3):
    row = X[sentence_index].toarray().flatten()
    top_indices = row.argsort()[-top_n:][::-1]
    return [feature_names[i] for i in top_indices if row[i] > 0]

# POS-based fallback (nouns and verbs)
def extract_keywords_pos(sentence):
    doc = nlp(sentence)
    return [token.lemma_ for token in doc if token.pos_ in ("NOUN", "VERB") and not token.is_stop][:3]

# Final data list
output = []

# Loop through each sentence
for idx, sentence in tqdm(enumerate(sentences), total=len(sentences)):
    keywords = extract_keywords_tfidf(idx)

    # If TF-IDF fails (e.g., very short sentence), use POS fallback
    if not keywords:
        keywords = extract_keywords_pos(sentence)

    # Build semantic intent
    intent = " ".join(keywords).strip() or "Unclear"

    # Print the sentence and its top keywords
    print(f"Top TF-IDF keywords: {keywords}")

    output.append({
        "full_sentence": sentence,
        "semantic_intent": intent
    })

# Save to file
with open("local_semcom_dataset.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4)

print("\n✅ Semantic intents with top keywords saved.")
