from sentence_transformers import SentenceTransformer #type:ignore
from sklearn.metrics.pairwise import cosine_similarity #type: ignore
import json

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load response list & their semantic embeddings
with open("responses.json") as f:
    responses = json.load(f)
response_embeddings = model.encode(responses)

def encode(text):
    return model.encode(text)

def decode(vector):
    similarities = cosine_similarity([vector], response_embeddings)
    best_idx = similarities.argmax()
    return responses[best_idx]
