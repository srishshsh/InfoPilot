
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
df = pd.read_csv("evaluation/chunks.csv")
df["text"] = df["text"].fillna("")

# Prepare TF-IDF retrieval
vectorizer = TfidfVectorizer()
tfidf_vectors = vectorizer.fit_transform(df["text"])

# Prepare semantic retrieval
print("Loading embedding model...")

model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)

passages = [
    "passage: " + text
    for text in df["text"]
]

print("Creating document embeddings...")

embeddings = model.encode(
    passages,
    normalize_embeddings=True,
    show_progress_bar=True
)


def search(question, top_k=3):

    # 1. Keyword similarity
    question_vector = vectorizer.transform([question])

    tfidf_scores = cosine_similarity(
        question_vector,
        tfidf_vectors
    ).flatten()

    # 2. Semantic similarity
    question_embedding = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    semantic_scores = cosine_similarity(
        question_embedding,
        embeddings
    ).flatten()

    # 3. Rank the results independently
    tfidf_rank = np.argsort(-tfidf_scores)
    tfidf_rank = [
        i for i in tfidf_rank
        if tfidf_scores[i] > 0
    ][:20]

    semantic_rank = np.argsort(-semantic_scores)[:20]

    # 4. Combine rankings using RRF
    combined_scores = np.zeros(len(df))

    for ranking in [tfidf_rank, semantic_rank]:

        for rank, index in enumerate(ranking, start=1):

            combined_scores[index] += 1 / (60 + rank)

    # 5. Retrieve the best combined results
    top_indices = np.argsort(-combined_scores)[:top_k]

    results = df.iloc[top_indices].copy()

    results["tfidf_score"] = tfidf_scores[top_indices]
    results["semantic_score"] = semantic_scores[top_indices]
    results["hybrid_score"] = combined_scores[top_indices]

    return results


print("\nWelcome to InfoPilot!")
print("Searchable chunks:", len(df))
print("Hybrid retrieval is ready!")


while True:

    question = input("\nAsk InfoPilot: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    results = search(question)

    print("\nMOST RELEVANT PASSAGES")

    for _, row in results.iterrows():

        print("\n-------------------------")
        print("Chunk:", row["chunk_id"])
        print("Page:", row["page_number"])
        print("TF-IDF:", round(row["tfidf_score"], 4))
        print("Semantic:", round(row["semantic_score"], 4))
        print("Hybrid:", round(row["hybrid_score"], 4))

        print("\n", row["text"])
