import streamlit as st
from pathlib import Path
import os
import json
import numpy as np
import faiss
import tiktoken
import google.generativeai as genai
from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv

load_dotenv()

# Utility functions from notebook

def pdf_to_text(pdf_path):
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        st.error(f"Error extracting text: {e}")
        return None

def txt_to_text(txt_path):
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        st.error(f"Error reading TXT file: {e}")
        return None

def docx_to_text(docx_path):
    try:
        doc = Document(docx_path)
        text = ""
        for para in doc.paragraphs:
            text += para.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error extracting text from DOCX: {e}")
        return None

def chunk_text(text, max_tokens=400, overlap=50):
    enc = tiktoken.encoding_for_model("gpt-4o")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + max_tokens
        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)
        start += max_tokens - overlap
    return chunks

def embed_query(query):
    try:
        resp = genai.embed_content(
            model="models/text-embedding-004",
            content=query,
            task_type="retrieval_query"
        )
        vec = np.array(resp["embedding"], dtype="float32")
        vec = vec / np.linalg.norm(vec)
        return vec.reshape(1, -1)
    except genai.types.generation_types.StopCandidateException as e:
        st.error(f"Embedding failed due to a content filter: {e}")
    except Exception as e:
        st.error(f"An error occurred during query embedding: {e}")
    return None

def search_index(query, index, metadata, k=3):
    q_vec = embed_query(query)
    if q_vec is None:
        return [] # Return empty if query embedding failed
    distances, ids = index.search(q_vec, k)
    results = []
    for score, idx in zip(distances[0], ids[0]):
        results.append({
            "score": float(score),
            "text": metadata[idx]["text"]
        })
    return results

def build_context(retrieved):
    ctx = ""
    for r in retrieved:
        ctx += r["text"] + "\n\n"
    return ctx.strip()

def rag_answer(query, index, metadata, k=3):
    retrieved = search_index(query, index, metadata, k)
    if not retrieved:
        return "Could not retrieve relevant context. Please check your documents or query."
    context = build_context(retrieved)
    prompt = f"""
Use ONLY the context below to answer the question.

If the answer is not in the context, say: 'irrelevant data'

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    try:
        response = model.generate_content(prompt)
        return response.text
    except genai.types.generation_types.StopCandidateException as e:
        return f"Response generation stopped due to a content filter: {e}"
    except Exception as e:
        # Catching the specific API key error and other potential issues
        if "API_KEY_INVALID" in str(e):
            st.error("Your Gemini API key is not valid. Please check your key in the sidebar and try again.")
            return "Error: Invalid API Key."
        st.error(f"An error occurred while generating the answer: {e}")
        return "Failed to generate an answer."

# Index building and saving/loading

def build_faiss_index(chunks):
    try:
        # Batch embed the chunks for efficiency
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=chunks,
            task_type="retrieval_document"
        )
        
        # Ensure all embeddings are numpy arrays
        vecs = np.array([embedding for embedding in result['embedding']], dtype="float32")
        
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        metadata = [{"text": chunks[i]} for i in range(len(chunks))]
        return index, metadata
    except Exception as e:
        if "API_KEY_INVALID" in str(e):
             st.error("Your Gemini API key is not valid. Please check your key in the sidebar and try again.")
             return None, None
        st.error(f"Failed to build index. Please check your API key and network connection. Error: {e}")
        return None, None

def save_faiss(index, metadata, base_path):
    faiss.write_index(index, f"{base_path}.index")
    with open(f"{base_path}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

def load_faiss(base_path):
    index = faiss.read_index(f"{base_path}.index")
    with open(f"{base_path}_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata

def process_uploaded_files(uploaded_files):
    """Saves uploaded files, extracts text, and updates session state."""
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    combined_text = ""
    file_names = []

    for uploaded_file in uploaded_files:
        file_path = uploads_dir / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Saved: {uploaded_file.name}")
        file_names.append(uploaded_file.name)

        # Extract text based on file type
        if uploaded_file.name.endswith('.pdf'):
            text = pdf_to_text(str(file_path))
        elif uploaded_file.name.endswith('.txt'):
            text = txt_to_text(str(file_path))
        elif uploaded_file.name.endswith('.docx'):
            text = docx_to_text(str(file_path))
        else:
            text = None

        if text:
            combined_text += text + "\n\n"
        else:
            st.error(f"Failed to extract text from {uploaded_file.name}")

    st.session_state.rag_app.text = combined_text
    st.session_state.rag_app.file_names = sorted(file_names) # Sort for consistent naming

# Streamlit app

st.set_page_config(page_title="RAG Chat", page_icon="🤖", layout="wide")

st.title("🤖 RAG Chat — FAISS + Gemini")

# Sidebar for API key and PDF upload

# Initialize session state for the app
if "rag_app" not in st.session_state:
    st.session_state.rag_app = type('RagAppState', (), {})()
    st.session_state.rag_app.text = ""
    st.session_state.rag_app.file_names = []
    st.session_state.rag_app.index = None
    st.session_state.rag_app.metadata = None
    st.session_state.rag_app.index_built = False
    st.session_state.rag_app.messages = []

with st.sidebar:
    st.header("Settings")
    # Read API key from .env or file
    # Read API key from .env or file
    default_api_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input("Gemini API Key", value=default_api_key, type="password", help="Enter your Google Gemini API key")
    if not api_key:
        st.warning("Please enter your API key to proceed.")
        st.stop()
    
    # Configure the Gemini API key once.
    try:
        genai.configure(api_key=api_key)
    except Exception as e:
        st.error(f"Failed to configure Gemini API: {e}")
        st.stop()

    # Document Upload Section
    st.header("Upload Documents")
    uploaded_files = st.file_uploader("Choose files", type=["pdf", "txt", "docx"], accept_multiple_files=True)
    if uploaded_files:
        # Process files only if they are new
        new_file_names = sorted([f.name for f in uploaded_files])
        if new_file_names != st.session_state.rag_app.file_names:
            process_uploaded_files(uploaded_files)
            st.session_state.rag_app.index_built = False # New files require a new index
            st.rerun()

    if st.session_state.rag_app.text:
        st.info(f"Text extracted from: {', '.join(st.session_state.rag_app.file_names)}")
        base_path = f"rag_{'_'.join(st.session_state.rag_app.file_names)}"
        index_file = Path(f"{base_path}.index")

        # Offer to load existing index if it exists and isn't already loaded
        if index_file.exists() and not st.session_state.rag_app.index_built:
            if st.button(f"Load Existing Index"):
                with st.spinner("Loading index..."):
                    try:
                        index, metadata = load_faiss(base_path)
                        st.session_state.rag_app.index = index
                        st.session_state.rag_app.metadata = metadata
                        st.session_state.rag_app.index_built = True
                        st.success(f"Index loaded with {index.ntotal} vectors.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to load index: {e}")

        # Button to build the index
        if st.button("Build/Update Index"):
            with st.spinner("Building index..."):
                if not st.session_state.rag_app.text.strip():
                    st.error("Cannot build index from empty text.")
                else:
                    chunks = chunk_text(st.session_state.rag_app.text)
                    index, metadata = build_faiss_index(chunks)
                    if index is not None:
                        save_faiss(index, metadata, base_path)
                        st.session_state.rag_app.index = index
                        st.session_state.rag_app.metadata = metadata
                        st.session_state.rag_app.index_built = True
                        st.success(f"Index built with {index.ntotal} vectors")
                        st.rerun()

    st.markdown("---")
    if st.button("Clear Chat History"):
        st.session_state.rag_app.messages = []
        st.rerun()

# Main chat interface
if not st.session_state.rag_app.index_built:
    st.info("Please upload documents and build the index to start chatting.")
else:
    st.header(f"Chat with: {', '.join(st.session_state.rag_app.file_names)}")

    # Display chat messages
    for message in st.session_state.rag_app.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question about the uploaded document(s)"):
        # Add user message to chat history
        st.session_state.rag_app.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = rag_answer(prompt, st.session_state.rag_app.index, st.session_state.rag_app.metadata)
            st.markdown(response)
            st.session_state.rag_app.messages.append({"role": "assistant", "content": response})
