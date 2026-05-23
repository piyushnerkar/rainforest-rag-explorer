import streamlit as st
import os
import time
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from dotenv import load_dotenv

from langchain_classic.chains import create_retrieval_chain

# ── Load Environment Variables ───────────────────────────────────────────
load_dotenv()

os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")
os.environ['GOOGLE_API_KEY'] = os.getenv("GOOGLE_API_KEY")

groq_api_key = os.getenv("GROQ_API_KEY")

# ── LLM Setup ────────────────────────────────────────────────────────────
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")

# ── Prompt Template ──────────────────────────────────────────────────────
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    If the answer is not in the context, say "I don't have enough 
    information to answer that."

    <context>
    {context}
    </context>

    Question: {input}
    """
)

# ── Vector Embedding Function ─────────────────────────────────────────────
def create_vector_embedding():
    if "vectors" not in st.session_state:
        with st.spinner("Setting up knowledge base... please wait ⏳"):

            # Google Embeddings
            st.session_state.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001"
            )

            # Load PDFs from amazon_docs folder
            st.session_state.loader = PyPDFDirectoryLoader("amazon_docs")
            st.session_state.docs = st.session_state.loader.load()

            if not st.session_state.docs:
                st.error("No PDFs found in 'amazon_docs' folder!")
                return

            # Split into chunks
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(
                st.session_state.docs
            )

            # Create FAISS vector store
            st.session_state.vectors = FAISS.from_documents(
                st.session_state.final_documents,
                st.session_state.embeddings
            )

        st.success(f"✅ Ready! Loaded {len(st.session_state.docs)} pages.")

# ── Streamlit UI ──────────────────────────────────────────────────────────
st.title("🌿 Amazon Rainforest Explorer")
st.caption("Ask me anything about the Amazon Rainforest!")

# Sidebar
with st.sidebar:
    st.header("⚙️ Setup")
    if st.button("📚 Load Knowledge Base", use_container_width=True):
        create_vector_embedding()

    st.markdown("---")
    st.markdown("**Sample Questions:**")
    st.markdown("- How many species live in Amazon?")
    st.markdown("- What are the main threats?")
    st.markdown("- Tell me about indigenous tribes")
    st.markdown("- What is the Meeting of Waters?")
    st.markdown("- How does Amazon affect climate?")

# Main query input
user_prompt = st.text_input(
    "🔍 Ask your question:",
    placeholder="e.g. How many species live in the Amazon?"
)

# ── Query & Response ──────────────────────────────────────────────────────
if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("⚠️ Please click 'Load Knowledge Base' first!")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({'input': user_prompt})
        response_time = round(time.process_time() - start, 2)

        # Display answer
        st.markdown("### 🌿 Answer")
        st.write(response['answer'])
        st.caption(f"⏱️ Response time: {response_time}s")

        # Show retrieved chunks
        with st.expander("📄 View Source Chunks"):
            for i, doc in enumerate(response['context']):
                st.markdown(f"**Chunk {i+1}**")
                st.write(doc.page_content)
                st.markdown("---")