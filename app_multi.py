
"""InfoPilot: upload and search multiple text-based PDFs in one session."""

import hashlib
import re
import unicodedata
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from llm_multi import generate_answer

st.set_page_config(page_title="InfoPilot", page_icon="📚", layout="wide")

CHUNK_SIZE = 180
OVERLAP = 40
DEMO_LIMIT = 5


@st.cache_resource
def load_model():
    return SentenceTransformer(
        "intfloat/multilingual-e5-small",
        device="cpu"
    )


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def process_pdf(pdf_bytes, document_id, filename):
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        words = clean_text(page.extract_text() or "").split()
        start = 0

        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))

            chunks.append({
                "document_id": document_id,
                "filename": filename,
                "page_number": page_number,
                "chunk_id": len(chunks) + 1,
                "text": " ".join(words[start:end]),
                "word_count": end - start,
            })

            if end == len(words):
                break

            start = end - OVERLAP

    return pd.DataFrame(chunks), len(reader.pages)


def build_index(df):
    vectorizer = TfidfVectorizer()

    try:
        tfidf_vectors = vectorizer.fit_transform(df["text"])
    except ValueError as error:
        if "empty vocabulary" not in str(error).lower():
            raise
        vectorizer, tfidf_vectors = None, None

    embeddings = load_model().encode(
        ["passage: " + text for text in df["text"]],
        normalize_embeddings=True,
    )

    return vectorizer, tfidf_vectors, embeddings


def search(question, df, index, document_ids, top_k=3):
    vectorizer, tfidf_vectors, embeddings = index

    eligible = np.flatnonzero(
        df["document_id"].isin(document_ids).to_numpy()
    )

    if not len(eligible):
        return df.iloc[[]].copy()

    if vectorizer is None:
        tfidf_scores = np.zeros(len(df))
    else:
        question_vector = vectorizer.transform([question])
        tfidf_scores = cosine_similarity(
            question_vector, tfidf_vectors
        ).flatten()

    question_embedding = load_model().encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    semantic_scores = cosine_similarity(
        question_embedding, embeddings
    ).flatten()

    tfidf_rank = [
        i for i in eligible[np.argsort(-tfidf_scores[eligible])]
        if tfidf_scores[i] > 0
    ][:20]

    semantic_rank = eligible[
        np.argsort(-semantic_scores[eligible])
    ][:20]

    combined_scores = np.zeros(len(df))

    for ranking in [tfidf_rank, semantic_rank]:
        for rank, idx in enumerate(ranking, start=1):
            combined_scores[idx] += 1 / (60 + rank)

    top_indices = eligible[
        np.argsort(-combined_scores[eligible])
    ][:top_k]

    results = df.iloc[top_indices].copy()
    results["hybrid_score"] = combined_scores[top_indices]

    return results

# APP INTERFACE AND ACCESS MODES

st.title("📚 InfoPilot")

st.write(
    "Upload multiple PDFs and ask questions about one or all documents."
)

st.sidebar.header("Settings")

if "demo_questions_used" not in st.session_state:
    st.session_state.demo_questions_used = 0

mode = st.sidebar.radio(
    "Choose how to use InfoPilot",
    [
        "Demo mode (5 questions)",
        "Use my own API key"
    ]
)

if mode == "Demo mode (5 questions)":

    api_key = st.secrets.get("GEMINI_API_KEY", "")

    remaining = max(
        0,
        DEMO_LIMIT - st.session_state.demo_questions_used
    )

    st.sidebar.metric(
        "Demo questions remaining",
        remaining
    )

    if not api_key:
        st.sidebar.error(
            "Demo mode is unavailable. Please try Personal Mode."
        )

    if remaining == 0:
        st.sidebar.warning(
            "You have used all five demo questions."
        )

else:
    api_key = st.sidebar.text_input(
        "Your Gemini API key",
        type="password"
    )

explanation_level = st.sidebar.selectbox(
    "Choose your explanation level",
    [
        "Explain like I'm 10",
        "Beginner",
        "University student",
        "Expert / researcher"
    ],
    index=2,
)

st.sidebar.caption(
    "Retrieved document passages and your question are sent to Gemini. "
    "Do not upload confidential or sensitive documents."
)


# PDF UPLOAD

uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if not uploaded_files:
    st.session_state.pop("multi_document_index", None)
    st.info("Upload one or more PDFs to get started.")
    st.stop()


# DOCUMENT PROCESSING AND INDEXING

file_data = [
    (file.name, file.getvalue())
    for file in uploaded_files
]

file_signature = tuple(
    (name, hashlib.sha256(data).hexdigest())
    for name, data in file_data
)

saved = st.session_state.get("multi_document_index")

if saved is None or saved["signature"] != file_signature:

    st.session_state.pop("multi_document_index", None)

    try:
        with st.spinner("Processing your documents..."):

            frames = []
            documents = []
            warnings = []

            for i, (filename, pdf_bytes) in enumerate(
                file_data, start=1
            ):
                document_id = f"D{i}"

                try:
                    frame, page_count = process_pdf(
                        pdf_bytes,
                        document_id,
                        filename
                    )

                    if frame.empty:
                        warnings.append(
                            f"{filename}: no readable text; skipped."
                        )
                        continue

                    frames.append(frame)

                    documents.append({
                        "id": document_id,
                        "name": filename,
                        "pages": page_count,
                        "readable_pages": frame[
                            "page_number"
                        ].nunique(),
                        "chunks": len(frame),
                    })

                except Exception as error:
                    warnings.append(
                        f"{filename}: processing failed "
                        f"({type(error).__name__}); skipped."
                    )

            if not frames:
                for warning in warnings:
                    st.warning(warning)

                st.error("No readable PDF documents were indexed.")
                st.stop()

            df = pd.concat(frames, ignore_index=True)
            index = build_index(df)

            st.session_state["multi_document_index"] = {
                "signature": file_signature,
                "df": df,
                "index": index,
                "documents": documents,
                "warnings": warnings,
            }

    except Exception as error:
        st.error(
            f"Index creation failed: {type(error).__name__}."
        )
        st.stop()


saved = st.session_state["multi_document_index"]

df = saved["df"]
index = saved["index"]
documents = saved["documents"]

for warning in saved["warnings"]:
    st.warning(warning)

st.success(
    f"{len(documents)} document(s) successfully indexed."
)


# DOCUMENT INFORMATION
st.sidebar.header("Document information")

st.sidebar.metric(
    "Documents indexed",
    len(documents)
)

st.sidebar.metric(
    "Total pages",
    sum(doc["pages"] for doc in documents)
)

st.sidebar.metric(
    "Searchable chunks",
    len(df)
)

for doc in documents:
    st.sidebar.write(
        f"{doc['id']} — {doc['name']}"
    )

    st.sidebar.caption(
        f"{doc['readable_pages']}/{doc['pages']} readable pages "
        f"· {doc['chunks']} chunks"
    )


# DOCUMENT SELECTION

labels = {
    doc["id"]: f"{doc['id']} — {doc['name']}"
    for doc in documents
}

selected_ids = st.multiselect(
    "Search in these documents",
    options=list(labels),
    default=list(labels),
    format_func=lambda doc_id: labels[doc_id],
    key="scope_" + hashlib.sha256(
        repr(file_signature).encode()
    ).hexdigest(),
)

st.caption(
    "By default, the three highest-ranked passages are retrieved "
    "across the selected PDFs. Not every PDF is guaranteed to be represented."
)



# QUESTION AND ANSWER


with st.form("question_form"):

    question = st.text_input(
        "Ask a question about your documents"
    )

    submitted = st.form_submit_button(
        "Ask InfoPilot"
    )


if submitted:

    if (
        mode == "Demo mode (5 questions)"
        and st.session_state.demo_questions_used >= DEMO_LIMIT
    ):
        st.warning(
            "You have used all five demo questions. "
            "Please switch to Personal Mode to continue."
        )

    elif not api_key.strip():
        st.warning(
            "Please enter your Gemini API key."
        )

    elif not question.strip():
        st.warning(
            "Please enter a question."
        )

    elif not selected_ids:
        st.warning(
            "Select at least one document."
        )

    else:

        try:
            results = search(
                question,
                df,
                index,
                selected_ids,
                top_k=3
            )

        except Exception as error:
            st.error(
                f"Retrieval failed: {type(error).__name__}."
            )
            st.stop()

        if results.empty:
            st.warning("No passages were retrieved.")
            st.stop()

        context = "\n\n".join(
            f"[{row['document_id']}, Page {row['page_number']}, "
            f"Chunk {row['chunk_id']}]\n"
            f"Filename: {row['filename']}\n{row['text']}"
            for _, row in results.iterrows()
        )

        try:
            with st.spinner("Generating answer..."):

                # Count demo API requests before sending them.
                # Failed attempts also count towards the limit.
                if mode == "Demo mode (5 questions)":
                    st.session_state.demo_questions_used += 1

                answer = generate_answer(
                    question,
                    api_key.strip(),
                    context,
                    explanation_level
                )

            st.caption(
                f"Explanation level: {explanation_level}"
            )

            st.subheader("InfoPilot's answer")
            st.markdown(answer)

            if mode == "Demo mode (5 questions)":
                remaining = max(
                    0,
                    DEMO_LIMIT - st.session_state.demo_questions_used
                )

                st.info(
                    f"You have {remaining} demo question(s) remaining."
                )

        except Exception as error:
            status = getattr(error, "code", "")

            st.error(
                f"Answer generation failed: {type(error).__name__} "
                f"{status}. Please try again."
            )

        st.subheader("Retrieved sources")

        for _, row in results.iterrows():

            with st.expander(
                f"{row['document_id']} — {row['filename']} | "
                f"Page {row['page_number']} | "
                f"Chunk {row['chunk_id']}"
            ):
                st.write(row["text"])

                st.caption(
                    f"Hybrid score: {row['hybrid_score']:.4f}"
                )
