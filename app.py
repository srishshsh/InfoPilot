
import streamlit as st
from llm import generate_answer

# Configure the webpage
st.set_page_config(
    page_title="InfoPilot",
    page_icon="📚",
    layout="wide"
)

# Load retrieval system only once
@st.cache_resource
def load_retrieval():
    from rag_engine import search
    return search


# Application heading
st.title("📚 InfoPilot")

st.write(
    "An intelligent document assistant powered by RAG."
)

# Sidebar
st.sidebar.header("Settings")

api_key = st.sidebar.text_input(
    "Gemini API key",
    type="password"
)

st.sidebar.header("Current document")
st.sidebar.write("VXAI Research Paper")
st.sidebar.write("84 pages")
st.sidebar.write("319 searchable chunks")

# Initialize retrieval
with st.spinner("Loading retrieval system..."):
    search = load_retrieval()

# Question input
with st.form("question_form"):

    question = st.text_input(
        "Ask a question about your document"
    )

    submitted = st.form_submit_button("Ask InfoPilot")

if submitted:

    if not api_key.strip():
        st.warning("Please enter your Gemini API key.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

        # Retrieve relevant passages
        results = search(question, top_k=3)

        if results.empty:
            st.warning("No relevant evidence found.")

        else:

            # Prepare document context
            context = "\n\n".join(
                f"[Page {row['page_number']}, "
                f"Chunk {row['chunk_id']}]\n"
                f"{row['text']}"
                for _, row in results.iterrows()
            )

            try:

                # Generate answer
                with st.spinner("Generating answer..."):

                    answer = generate_answer(
                        question,
                        api_key.strip(),
                        context=context
                    )

                st.subheader("InfoPilot's answer")
                st.markdown(answer)

                # Display retrieved evidence
                st.subheader("Retrieved sources")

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

            except Exception:
                st.error(
                    "Answer generation failed. "
                    "Check your API key or try again."
                )
