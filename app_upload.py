
import streamlit as st
import pandas as pd
import numpy as np
import re
import unicodedata
import hashlib

from io import BytesIO
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llm import generate_answer


# ==========================================
# 1. CONFIGURE THE APPLICATION
# ==========================================

st.set_page_config(
    page_title="InfoPilot",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. LOAD THE EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_model():

    return SentenceTransformer(
        "intfloat/multilingual-e5-small",
        device="cpu"
    )


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\u00a0", " ")
    text = text.replace("\u00ad", "")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 4. PDF EXTRACTION AND TEXT CHUNKING
# ==========================================

def process_pdf(pdf_bytes):

    reader = PdfReader(BytesIO(pdf_bytes))

    chunks = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text() or ""

        text = clean_text(text)

        words = text.split()

        start = 0

        while start < len(words):

            end = min(start + 180, len(words))

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "page_number": page_number,
                "text": " ".join(words[start:end]),
                "word_count": end - start
            })

            if end == len(words):
                break

            start = end - 40

    return pd.DataFrame(chunks), len(reader.pages)


# ==========================================
# 5. BUILD THE RETRIEVAL INDEX
# ==========================================

def build_index(df):

    # Keyword-based retrieval
    vectorizer = TfidfVectorizer()

    tfidf_vectors = vectorizer.fit_transform(
        df["text"]
    )

    # Semantic retrieval
    model = load_model()

    passages = [
        "passage: " + text
        for text in df["text"]
    ]

    embeddings = model.encode(
        passages,
        normalize_embeddings=True
    )

    return vectorizer, tfidf_vectors, embeddings


# ==========================================
# 6. HYBRID RETRIEVAL
# ==========================================

def search(question, df, index, top_k=3):

    vectorizer, tfidf_vectors, embeddings = index

    model = load_model()

    # TF-IDF similarity
    question_vector = vectorizer.transform(
        [question]
    )

    tfidf_scores = cosine_similarity(
        question_vector,
        tfidf_vectors
    ).flatten()

    # Semantic similarity
    question_embedding = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    semantic_scores = cosine_similarity(
        question_embedding,
        embeddings
    ).flatten()

    # Rank passages independently
    tfidf_rank = [
        i for i in np.argsort(-tfidf_scores)
        if tfidf_scores[i] > 0
    ][:20]

    semantic_rank = np.argsort(
        -semantic_scores
    )[:20]

    # Reciprocal Rank Fusion
    combined_scores = np.zeros(len(df))

    for ranking in [tfidf_rank, semantic_rank]:

        for rank, idx in enumerate(
            ranking, start=1
        ):

            combined_scores[idx] += 1 / (60 + rank)

    # Select the top results
    top_indices = np.argsort(
        -combined_scores
    )[:top_k]

    results = df.iloc[top_indices].copy()

    results["hybrid_score"] = (
        combined_scores[top_indices]
    )

    return results


# ==========================================
# 7. APPLICATION INTERFACE
# ==========================================

st.title("📚 InfoPilot")

st.write(
    "Upload a PDF and explore its contents "
    "with an AI-powered document assistant."
)

st.sidebar.header("Settings")

# Secure API key input
api_key = st.sidebar.text_input(
    "Gemini API key",
    type="password"
)


# ==========================================
# 8. ADAPTIVE EXPLANATION PREFERENCES
# ==========================================

st.sidebar.header("Explanation preferences")

explanation_level = st.sidebar.selectbox(
    "Choose your explanation level",
    [
        "Explain like I'm 10",
        "Beginner",
        "University student",
        "Expert / researcher"
    ],
    index=2
)

st.sidebar.caption(
    "InfoPilot adapts the complexity of its "
    "explanations to your selected preference."
)

st.sidebar.caption(
    "Retrieved document passages are sent to Gemini. "
    "Do not upload confidential or sensitive documents."
)


# ==========================================
# 9. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is None:

    st.session_state.pop("document_index", None)

    st.info("Upload a PDF to get started.")

    st.stop()


# Identify the uploaded document
pdf_bytes = uploaded_file.getvalue()

file_id = hashlib.sha256(pdf_bytes).hexdigest()

saved = st.session_state.get("document_index")


# ==========================================
# 10. PROCESS THE UPLOADED DOCUMENT
# ==========================================

if saved is None or saved["file_id"] != file_id:

    try:

        with st.spinner("Processing your document..."):

            df, page_count = process_pdf(pdf_bytes)

            if df.empty:

                st.error(
                    "No readable text was found. "
                    "Scanned PDFs are not supported yet."
                )

                st.stop()

            index = build_index(df)

            st.session_state["document_index"] = {
                "file_id": file_id,
                "df": df,
                "page_count": page_count,
                "index": index
            }

    except Exception as error:

        st.error(
            f"Document processing failed: {error}"
        )

        st.stop()


# Retrieve the processed document
saved = st.session_state["document_index"]

df = saved["df"]

page_count = saved["page_count"]

index = saved["index"]

st.success("Document successfully processed!")


# ==========================================
# 11. DOCUMENT INFORMATION
# ==========================================

st.sidebar.header("Document information")

st.sidebar.write(uploaded_file.name)

st.sidebar.metric(
    "Total pages",
    page_count
)

st.sidebar.metric(
    "Searchable chunks",
    len(df)
)

st.sidebar.metric(
    "Pages containing extracted text",
    df["page_number"].nunique()
)


# ==========================================
# 12. QUESTION INTERFACE
# ==========================================

with st.form("question_form"):

    question = st.text_input(
        "Ask a question about your document"
    )

    submitted = st.form_submit_button(
        "Ask InfoPilot"
    )


# ==========================================
# 13. RETRIEVAL AND ANSWER GENERATION
# ==========================================

if submitted:

    if not api_key.strip():

        st.warning("Please enter your Gemini API key.")

    elif not question.strip():

        st.warning("Please enter a question.")

    else:

        # Retrieve relevant document passages
        results = search(
            question,
            df,
            index,
            top_k=3
        )

        # Prepare the document evidence
        context = "\n\n".join(
            f"[Page {row['page_number']}, "
            f"Chunk {row['chunk_id']}]\n"
            f"{row['text']}"
            for _, row in results.iterrows()
        )

        try:

            with st.spinner("Generating answer..."):

                answer = generate_answer(
                    question,
                    api_key.strip(),
                    context=context,
                    explanation_level=explanation_level
                )

            # Display the selected explanation level
            st.caption(
                f"Explanation level: {explanation_level}"
            )

            # Display the generated answer
            st.subheader("InfoPilot's answer")

            st.markdown(answer)

        except Exception as error:

            status = getattr(error, "code", "")

            st.error(
                f"Answer generation failed: "
                f"{type(error).__name__} {status}. "
                "Please try again."
            )


        # ==================================
        # 14. DISPLAY RETRIEVED EVIDENCE
        # ==================================

        st.subheader("Retrieved sources")

        st.caption(
            "Inspect the original passages used "
            "to generate the answer."
        )

        for _, row in results.iterrows():

            with st.expander(
                f"Page {row['page_number']} | "
                f"Chunk {row['chunk_id']}"
            ):

                st.write(row["text"])

                st.caption(
                    f"Hybrid score: "
                    f"{row['hybrid_score']:.4f}"
                )
