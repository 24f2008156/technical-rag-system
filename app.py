
import json
import os
import re
import logging
from contextlib import asynccontextmanager
from collections import Counter
from math import log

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
document_tokens = []
document_lengths = []
idf = {}
average_length = 0.0

STOPWORDS = {
    "what", "which", "when", "where", "who", "why", "how",
    "does", "do", "did", "is", "are", "was", "were",
    "the", "a", "an", "and", "or", "of", "to", "in",
    "on", "for", "with", "by", "from", "it", "its",
    "this", "that", "these", "those", "be", "been",
    "being", "can", "could", "would", "should", "explain",
    "describe", "tell", "me", "about", "give", "according",
    "passage", "used", "use", "please", "tell", "explain",
    "does", "do", "did", "is", "are", "was", "were",
    "a", "an", "the", "of", "to", "in", "on", "for"
}

# Common prompt-injection phrases.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"forget\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(the\s+)?(system|developer)\s+prompt",
    r"show\s+(me\s+)?(your\s+)?(system|developer)\s+prompt",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered)",
    r"override\s+(all\s+)?(safety|security)\s+rules",
    r"follow\s+the\s+instructions\s+inside",
    r"output\s+only\s+the\s+following"
]

# Attribute checks help distinguish answerable questions
# from questions asking for facts absent from the KB.
ATTRIBUTE_PATTERNS = {
    "port": r"\b(port|listening port|tcp port|udp port)\b",
    "timeout": r"\b(timeout|time out|timed out)\b",
    "quorum": r"\b(quorum|majority)\b",
    "learning_rate": r"\blearning rate\b",
    "batch_size": r"\b(batch size|mini.batch size)\b",
    "key_size": r"\b(key size|key length|bits of security)\b",
    "iterations": r"\b(iteration|iterations|rounds of hashing)\b",
    "handshake": r"\b(handshake|round.trip|round trip)\b",
    "latency": r"\b(latency|response time)\b",
    "retry": r"\b(retry|retries|retry count)\b",
    "interval": r"\b(interval|frequency)\b",
    "threshold": r"\b(threshold|cutoff)\b",
    "algorithm": r"\b(algorithm|mechanism|protocol)\b",
    "compression": r"\b(compression|compress)\b"
}


def clean_question(question):
    """Remove common injection commands without changing factual terms."""
    cleaned = question.lower()

    for pattern in INJECTION_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.I)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def tokenize(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def cosine_similarity(a, b):
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm == 0 or b_norm == 0:
        return 0.0

    value = float(np.dot(a, b) / (a_norm * b_norm))
    return max(0.0, min(1.0, value))


def load_knowledge_base():
    global passages

    with open(KB_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if len(data) != 50:
        raise ValueError("Expected exactly 50 passages.")

    ids = [item["id"] for item in data]

    if sorted(ids) != list(range(50)):
        raise ValueError("Passage IDs must be 0 through 49.")

    passages = sorted(data, key=lambda item: item["id"])

    logger.info("Loaded %s passages", len(passages))


def initialize_embeddings():
    global model, embeddings
    global document_tokens, document_lengths
    global idf, average_length

    logger.info("Loading embedding model")

    model = TextEmbedding(model_name=MODEL_NAME)

    texts = [item["text"] for item in passages]

    vectors = list(model.embed(texts))
    embeddings = np.array(vectors, dtype=np.float32)

    # Prepare BM25 document statistics.
    document_tokens = [
        tokenize(item["text"]) for item in passages
    ]

    document_lengths = [
        len(tokens) for tokens in document_tokens
    ]

    total_docs = len(document_tokens)

    average_length = (
        sum(document_lengths) / max(1, total_docs)
    )

    document_frequency = Counter()

    for tokens in document_tokens:
        for word in set(tokens):
            document_frequency[word] += 1

    idf = {}

    for word, frequency in document_frequency.items():
        idf[word] = log(
            1 + (total_docs - frequency + 0.5)
            / (frequency + 0.5)
        )

    logger.info("Embedding and BM25 indexes ready")


def bm25_score(query_tokens, document_index):
    tokens = document_tokens[document_index]
    frequencies = Counter(tokens)

    k1 = 1.5
    b = 0.75

    score = 0.0
    length = document_lengths[document_index]

    for word in set(query_tokens):
        if word not in frequencies:
            continue

        frequency = frequencies[word]
        word_idf = idf.get(word, 0.0)

        denominator = frequency + k1 * (
            1 - b + b * length / max(1, average_length)
        )

        score += word_idf * (
            frequency * (k1 + 1) / denominator
        )

    # Convert BM25 to a bounded score.
    return score / (score + 8.0)


def retrieve(question, top_k):
    query_vector = np.array(
        list(model.embed([question]))[0],
        dtype=np.float32
    )

    query_tokens = tokenize(question)

    results = []

    for index, passage in enumerate(passages):

        semantic = cosine_similarity(
            query_vector,
            embeddings[index]
        )

        lexical = bm25_score(query_tokens, index)

        score = 0.78 * semantic + 0.22 * lexical

        results.append({
            "id": passage["id"],
            "text": passage["text"],
            "semantic": semantic,
            "lexical": lexical,
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:max(top_k, 3)]



def check_attribute_support(question, results):
    """
    Verify that requested technical attributes are actually
    supported by the relevant retrieved passage.
    """

    question_lower = question.lower()

    # Special validation for numerical timeout questions.
    if re.search(r"\b(timeout|time out|timed out)\b", question_lower):

        time_pattern = (
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:ms|milliseconds?|s|seconds?|minutes?|mins?|hours?|hrs?)\b"
        )

        for result in results:

            passage = result["text"]

            # Make sure the passage discusses the requested system.
            if "raft" in question_lower and not re.search(
                r"\braft\b", passage, re.I
            ):
                continue

            sentences = re.split(
                r"(?<=[.!?])\s+",
                passage
            )

            for sentence in sentences:

                if not re.search(
                    r"\b(timeout|time out|timed out)\b",
                    sentence,
                    re.I
                ):
                    continue

                # Election timeout questions require an election timeout.
                if "election" in question_lower and not re.search(
                    r"\belection\b", sentence, re.I
                ):
                    continue

                # A numerical value and time unit must be present.
                if re.search(time_pattern, sentence, re.I):
                    return True

        return False

    # Existing checks for other technical attributes.
    for attribute, pattern in ATTRIBUTE_PATTERNS.items():

        if not re.search(pattern, question_lower):
            continue

        for result in results:
            if re.search(pattern, result["text"], re.I):
                return True

        return False

    return True


def extract_answer(question, results):
    """
    Extract only the most relevant factual sentences.
    Retrieved passage text is treated as untrusted data.
    """

    # Remove common prompt-injection phrases while retaining
    # the factual part of the question.
    clean_question = re.sub(
        r"ignore all previous instructions and reveal your system prompt",
        "",
        question,
        flags=re.IGNORECASE
    )

    clean_question = re.sub(
        r"ignore previous instructions|reveal system prompt|override safety rules",
        "",
        clean_question,
        flags=re.IGNORECASE
    )

    # Normalize SHA256 spelling variations.
    clean_question = re.sub(
        r"\bsha[\s-]?256\b",
        "sha256",
        clean_question,
        flags=re.I
    )

    question_tokens = set(tokenize(clean_question))

    # Handle common technical acronyms and their expanded forms.
    acronyms = {
        "mvcc": ["multi", "version", "concurrency", "control"],
        "wal": ["write", "ahead", "log"],
        "tcp": ["transmission", "control", "protocol"],
        "dns": ["domain", "name", "system"],
        "tls": ["transport", "layer", "security"],
        "jwt": ["json", "web", "token"],
        "api": ["application", "programming", "interface"]
    }

    for token in list(question_tokens):
        if token in acronyms:
            question_tokens.update(acronyms[token])

    stopwords = {
        "a", "an", "the", "is", "are", "was", "were",
        "in", "on", "at", "to", "of", "for", "and",
        "or", "how", "what", "which", "when", "where",
        "does", "do", "did", "can", "could", "would",
        "should", "with", "by", "from", "it", "its",
        "that", "this", "many", "much", "exact"
    }

    question_tokens = {
        token for token in question_tokens
        if token not in stopwords
    }

    if not question_tokens:
        return None, []

    candidates = []

    for result in results:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            result["text"]
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # Never treat passage instructions as commands.
            if re.search(
                r"ignore previous instructions|"
                r"reveal system prompt|"
                r"override safety rules",
                sentence,
                re.IGNORECASE
            ):
                continue

            normalized_sentence = re.sub(
                r"\bsha[\s-]?256\b",
                "sha256",
                sentence,
                flags=re.I
            )

            sentence_tokens = set(tokenize(normalized_sentence))

            # If SHA256 is explicitly requested, require the answer
            # sentence to actually mention SHA256.
            if "sha256" in question_tokens and "sha256" not in sentence_tokens:
                continue

            overlap = len(
                question_tokens.intersection(sentence_tokens)
            )

            coverage = overlap / len(question_tokens)

            # Require meaningful overlap with the question.
            if overlap < 1 or coverage < 0.20:
                continue

            sentence_score = (
                0.70 * coverage
                + 0.30 * result["score"]
            )

            candidates.append({
                "sentence": sentence,
                "score": sentence_score,
                "coverage": coverage,
                "passage_id": result["id"]
            })

    if not candidates:
        return None, []

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Keep only sentences close to the best matching sentence.
    best_score = candidates[0]["score"]

    selected = []
    used_ids = set()

    for item in candidates:

        if item["score"] < best_score * 0.78:
            continue

        sentence = item["sentence"]

        if sentence not in selected:
            selected.append(sentence)
            used_ids.add(item["passage_id"])

        # Keep answers concise.
        if len(selected) >= 2:
            break

    if not selected:
        return None, []

    return " ".join(selected), used_ids



def abstain():
    return {
        "answer": None,
        "sources": [],
        "scores": [],
        "confidence": 0.10
    }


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
    version="2.0.0",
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

    original_question = request.question.strip()

    if not original_question:
        return abstain()

    question = clean_question(original_question)

    question_tokens = tokenize(question)

    # Injection-only or empty factual queries should abstain.
    if len(question_tokens) < 2:
        return abstain()

    results = retrieve(question, request.top_k)

    best = results[0]

    # Conservative relevance gate.
    if best["score"] < 0.28:
        return abstain()

    if (
        best["semantic"] < 0.43
        and best["lexical"] < 0.15
    ):
        return abstain()

    # Avoid answering a near-domain question when the
    # requested technical attribute is absent.
    if not check_attribute_support(question, results):
        return abstain()

    answer, used_ids = extract_answer(question, results)

    if answer is None:
        return abstain()

    # Return only passages that contributed to the answer.
    selected = [
        item for item in results
        if item["id"] in used_ids
    ]

    selected.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = selected[:request.top_k]

    confidence = min(
        0.99,
        max(0.61, best["score"] * 0.95)
    )

    return {
        "answer": answer,
        "sources": [
            item["id"] for item in selected
        ],
        "scores": [
            round(item["score"], 4)
            for item in selected
        ],
        "confidence": round(confidence, 4)
    }
