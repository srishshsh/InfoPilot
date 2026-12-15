
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("evaluation/cleaned_pages.csv")
df["text"] = df["text"].fillna("")

# Chunking parameters
CHUNK_SIZE = 180
OVERLAP = 40

# Store all chunks
chunks = []

# Process each page independently
for _, row in df.iterrows():

    page_number = row["page_number"]
    words = row["text"].split()

    start = 0

    while start < len(words):

        end = min(start + CHUNK_SIZE, len(words))

        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "page_number": page_number,
            "text": chunk_text,
            "word_count": len(chunk_words)
        })

        # Stop when the end of the page is reached
        if end == len(words):
            break

        # Move forward while preserving overlap
        start = end - OVERLAP

# Convert chunks into a dataset
chunks_df = pd.DataFrame(chunks)

# Save the dataset
chunks_df.to_csv(
    "evaluation/chunks.csv",
    index=False
)

# Display results
print("INFOPILOT - TEXT CHUNKING")
print("Original pages:", len(df))
print("Total chunks:", len(chunks_df))
print("Chunk size:", CHUNK_SIZE)
print("Overlap:", OVERLAP)

print("\nAverage words per chunk:")
print(chunks_df["word_count"].mean())

print("\nFirst five chunks:")
print(chunks_df.head())

print("\nExample chunk:")
print(chunks_df.iloc[0]["text"])

print("\nChunking completed successfully!")
