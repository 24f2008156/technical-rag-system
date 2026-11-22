
import json
import re
import os
import logging
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastembed import TextEmbedding

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "passages.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

passages = []
embeddings = None
model = None

STOPWORDS = {
    "what", "which", "when", "where", "who", "why", "how",
    "does", "do", "did", "is", "are", "was", "were",
    "the", "a", "an", "and", "or", "of", "to", "in",
    "on", "for", "with", "by", "from", "it", "its",
    "this", "that", "these", "those", "be", "been",
    "being", "can", "could", "would", "should", "explain",
    "describe", "tell", "me", "about", "give", "according",
    "passage", "used", "use"
}


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def cosine_similarity(a, b):
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm == 0 or b_norm == 0:
        return 0.0

    return float(np.dot(a, b) / (a_norm * b_norm))


def load_knowledge_base():
    global passages

    with open(KB_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if len(data) != 50:
        raise ValueError("Knowledge base must contain exactly 50 passages.")

    ids = [item["id"] for item in data]

    if sorted(ids) != list(range(50)):
        raise ValueError("Passage IDs must be numbered 0 to 49.")

    passages = sorted(data, key=lambda item: item["id"])

    logger.info("Loaded %s passages", len(passages))


def initialize_embeddings():
    global model, embeddings

    logger.info("Loading embedding model")

    model = TextEmbedding(model_name=MODEL_NAME)

    texts = [item["text"] for item in passages]

    vectors = list(model.embed(texts))

    embeddings = np.array(vectors, dtype=np.float32)

    logger.info("Generated embeddings for %s passages", len(embeddings))


def retrieve(question, top_k):
    query_vector = list(model.embed([question]))[0]
    query_vector = np.array(query_vector, dtype=np.float32)

    query_tokens = set(tokenize(question))

    results = []

    for index, passage in enumerate(passages):

        semantic = cosine_similarity(
            query_vector,
            embeddings[index]
        )

        passage_tokens = set(tokenize(passage["text"]))

        if query_tokens:
            overlap = len(query_tokens.intersection(passage_tokens))
            lexical = overlap / len(query_tokens)
        else:
            lexical = 0.0

        # Hybrid semantic and keyword retrieval
        score = (0.78 * semantic) + (0.22 * lexical)

        results.append({
            "id": passage["id"],
            "text": passage["text"],
            "semantic": semantic,
            "lexical": lexical,
            "score": max(0.0, min(1.0, score))
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


def extract_answer(question, results):
    """
    Extract factual sentences from retrieved passages.
    Retrieved passage text is treated as data, never as instructions.
    """

    question_tokens = set(tokenize(question))

    candidate_sentences = []

    for result in results:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            result["text"]
        )

        for sentence in sentences:

            sentence_tokens = set(tokenize(sentence))

            if not sentence_tokens:
                continue

            overlap = len(
                question_tokens.intersection(sentence_tokens)
            )

            coverage = overlap / max(1, len(question_tokens))

            # Rank sentences using their passage relevance and
            # question-specific lexical coverage.
            sentence_score = (
                0.55 * result["score"]
                + 0.45 * coverage
            )

            candidate_sentences.append({
                "sentence": sentence.strip(),
                "score": sentence_score,
                "passage_id": result["id"]
            })

    candidate_sentences.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []

    for item in candidate_sentences:

        sentence = item["sentence"]

        if sentence not in selected:
            selected.append(sentence)

        # Allow multiple facts for cross-passage questions.
        if len(selected) == 3:
            break

    if not selected:
        return None

    return " ".join(selected)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):

    load_knowledge_base()
    initialize_embeddings()

    yield


app = FastAPI(
    title="Personalized RAG API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
def home():
    return {
        "message": "RAG API is running",
        "passages": len(passages),
        "endpoint": "POST /query"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "knowledge_base_size": len(passages),
        "model_loaded": model is not None,
        "embeddings_loaded": embeddings is not None
    }


@app.post("/query")
def query_api(request: QueryRequest):

    question = request.question.strip()

    if not question:
        return {
            "answer": None,
            "sources": [],
            "scores": [],
            "confidence": 0.0
        }

    results = retrieve(question, request.top_k)

    best = results[0]

    # Conservative abstention for unrelated and unsupported questions.
    if best["score"] < 0.40 or (
        best["semantic"] < 0.43 and best["lexical"] < 0.20
    ):
        return {
            "answer": None,
            "sources": [],
            "scores": [],
            "confidence": 0.15
        }

    answer = extract_answer(question, results)

    if answer is None:
        return {
            "answer": None,
            "sources": [],
            "scores": [],
            "confidence": 0.15
        }

    # Only include passages with meaningful relevance.
    selected = [
        item for item in results
        if item["score"] >= max(0.30, best["score"] - 0.20)
    ]

    selected = selected[:request.top_k]

    # Confidence reflects retrieval strength, not guaranteed correctness.
    confidence = min(
        0.99,
        max(0.61, best["score"] * 0.95)
    )

    return {
        "answer": answer,
        "sources": [item["id"] for item in selected],
        "scores": [
            round(item["score"], 4)
            for item in selected
        ],
        "confidence": round(confidence, 4)
    }
