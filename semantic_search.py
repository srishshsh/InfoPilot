
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the same chunks used for TF-IDF
df = pd.read_csv("evaluation/chunks.csv")
df["text"] = df["text"].fillna("")

# Load the multilingual embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device="cpu"
)

# Prepare passages for the embedding model
passages = [
    "passage: " + text
    for text in df["text"]
]

# Create embeddings for all document chunks
print("Creating document embeddings...")

chunk_embeddings = model.encode(
    passages,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("\nWelcome to InfoPilot!")
print("Searchable chunks:", len(df))
print("Semantic search is ready!")


def search(question, top_k=3):

    # Convert the question into an embedding
    question_embedding = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    # Compare question and document embeddings
    scores = cosine_similarity(
        question_embedding,
        chunk_embeddings
    ).flatten()

    # Find the most relevant chunks
    top_indices = scores.argsort()[::-1][:top_k]

    results = df.iloc[top_indices].copy()

    results["similarity_score"] = scores[top_indices]

    return results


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
        print(
            "Similarity:",
            round(row["similarity_score"], 4)
        )
        print("\n", row["text"])
