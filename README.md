# 🌿 Rainforest RAG Explorer

A RAG-based Q&A app about the Amazon Rainforest
built with LangChain, Groq, LLaMA3 and Streamlit.

## Tech Stack
- LangChain
- Groq (LLaMA3)
- Google Generative AI Embeddings
- FAISS Vector Store
- Streamlit

## Setup
1. Clone the repo
2. Create `.env` file with your API keys:
GROQ_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
3. Install dependencies:
uv add streamlit langchain langchain-groq langchain-google-genai langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv
4. Run the app:
streamlit run app.py