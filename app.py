
import json
import re
import numpy as np

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


app = FastAPI(title="Technical RAG API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load knowledge base
with open("passages.json", "r", encoding="utf-8") as f:
    passages = json.load(f)

# Dense embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Create passage embeddings once at startup
passage_texts = [p["text"] for p in passages]

passage_embeddings = model.encode(
    passage_texts,
    normalize_embeddings=True
)

# Divide passages into factual sentences
sentence_records = []

for passage in passages:
    sentences = re.split(
        r'(?<=[.!?])\s+',
        passage["text"]
    )

    for sentence in sentences:
        sentence = sentence.strip()

        if sentence:
            sentence_records.append({
                "id": passage["id"],
                "text": sentence
            })

sentence_texts = [
    item["text"] for item in sentence_records
]

sentence_embeddings = model.encode(
    sentence_texts,
    normalize_embeddings=True
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)


def retrieve(question, top_k):

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        query_embedding,
        passage_embeddings
    )[0]

    ranked = np.argsort(similarities)[::-1]

    results = []

    for index in ranked[:top_k]:
        results.append({
            "id": passages[index]["id"],
            "text": passages[index]["text"],
            "score": float(similarities[index])
        })

    return results


def extract_answer(question, results):

    if not results:
        return None, [], 0.0

    best_score = results[0]["score"]

    # Abstain on weak retrieval
    if best_score < 0.30:
        return None, [], 0.15

    # Find relevant factual sentences
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    sentence_scores = cosine_similarity(
        query_embedding,
        sentence_embeddings
    )[0]

    # Only consider sentences belonging to retrieved passages
    allowed_ids = set(
        item["id"] for item in results
    )

    candidates = []

    for i, record in enumerate(sentence_records):

        if record["id"] not in allowed_ids:
            continue

        score = float(sentence_scores[i])

        candidates.append({
            "id": record["id"],
            "text": record["text"],
            "score": score
        })

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    if not candidates or candidates[0]["score"] < 0.28:
        return None, [], 0.15

    # Select relevant sentences from different or
    # related passages for evidence synthesis
    selected = []

    for candidate in candidates:

        if candidate["score"] < 0.25:
            continue

        if candidate["id"] not in [
            item["id"] for item in selected
        ]:
            selected.append(candidate)

        if len(selected) == 3:
            break

    if not selected:
        return None, [], 0.15

    answer = " ".join(
        item["text"] for item in selected
    )

    confidence = min(
        0.99,
        max(
            0.61,
            0.65 * best_score +
            0.35 * candidates[0]["score"]
        )
    )

    return answer, selected, confidence


@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Technical RAG API is ready"
    }


@app.post("/query")
def query(request: QueryRequest):

    question = request.question.strip()

    if not question:
        return {
            "answer": None,
            "sources": [],
            "scores": [],
            "confidence": 0.0
        }

    results = retrieve(
        question,
        request.top_k
    )

    answer, evidence, confidence = extract_answer(
        question,
        results
    )

    if answer is None:
        return {
            "answer": None,
            "sources": [],
            "scores": [],
            "confidence": 0.15
        }

    # Remove duplicate source IDs
    source_ids = []
    source_scores = []

    for item in results:

        if item["id"] not in source_ids:
            source_ids.append(item["id"])
            source_scores.append(
                round(item["score"], 4)
            )

    return {
        "answer": answer,
        "sources": source_ids,
        "scores": source_scores,
        "confidence": round(confidence, 4)
    }
