from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import json
import numpy as np

load_dotenv(override=True)

DATA_PATH=Path("data")/"sentence.json"

def load_sentences() -> tuple[list[str],list[str]]:
    raw=json.loads(DATA_PATH.read_text())

    sentences ,topics=[],[]

    for topic,sents in raw.items():
        for s in sents:
            sentences.append(s)
            topics.append(topic)
    return sentences, topics

sentences, topics = load_sentences()

def embed_sentences(sentences:list[str])->np.ndarray:
    embedder=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectors=embedder.embed_documents(sentences)
    return np.array(vectors)

def cosine_similarity(vectors:np.ndarray)->np.ndarray:
    normalized_vectors=vectors/np.linalg.norm(vectors,axis=1,keepdims=True)
    return normalized_vectors @ normalized_vectors.T

def dot_product_matrix(vectors: np.ndarray) -> np.ndarray:
    # unnormalized dot product - unlike cosine, this is sensitive to vector magnitude
    return vectors @ vectors.T


def euclidean_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b, expanded to avoid an O(n^2) python loop
    sq_norms = np.sum(vectors**2, axis=1)
    sq_dists = sq_norms[:, None] + sq_norms[None, :] - 2 * (vectors @ vectors.T)
    return np.sqrt(np.maximum(sq_dists, 0))


def evaluate_embeddings(sentences: list[str], topics: list[str]):
    vectors = embed_sentences(sentences=sentences)
    cosine = cosine_similarity(vectors=vectors)
    dot=dot_product_matrix(vectors=vectors)
    euclidean=euclidean_distance_matrix(vectors=vectors)
    anchors = [0, 10, 20] # Assume them as queries

    for i in anchors:
        print(f"The original sentence is: {sentences[i]}")

        ranked = sorted(
            range(len(sentences)),                                  #ranking the sentences by comparing with query i.e., anchors
            key=lambda j: cosine[i, j],
            reverse=True
        )

        ranked.remove(i)                   # removing the intial query

        for r in ranked[:3]:
            print(
                f"Sentence: {sentences[r]} | "
                f"Topic verification: {topics[r] == topics[i]} | "
                f"Cosine score: {cosine[i, r]:.4f} |"
                f"dot score:{dot[i,r]:.4f} |"
                f"euclidean score:{euclidean[i,r]:.4f} |"
            )

        print("\n")


evaluate_embeddings(sentences, topics)

