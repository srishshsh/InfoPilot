
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load our chunks
df = pd.read_csv("evaluation/chunks.csv")
df["text"] = df["text"].fillna("")

# Convert all chunks into numerical vectors
vectorizer = TfidfVectorizer()

chunk_vectors = vectorizer.fit_transform(df["text"])

print("Welcome to InfoPilot!")
print("Searchable chunks:", len(df))
print("Retrieval system ready!")


# Create the search function
def search(question, top_k=3):

    # Convert the question into a vector
    question_vector = vectorizer.transform([question])

    # Compare question with every chunk
    scores = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    # Find the highest-scoring chunks
    top_indices = scores.argsort()[::-1][:top_k]

    results = df.iloc[top_indices].copy()

    results["similarity_score"] = scores[top_indices]

    # Exclude chunks with no matching terms
    results = results[results["similarity_score"] > 0]

    return results


# Allow the user to ask multiple questions
while True:

    question = input("\nAsk InfoPilot: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    results = search(question)

    if results.empty:
        print("No matching passages found.")
        continue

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
