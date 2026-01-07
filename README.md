# 🤖 RAG Chat Application using Gemini & FAISS

A powerful Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **Google Gemini**, and **FAISS**. This tool allows you to upload documents (PDF, DOCX, TXT), index their content, and have interactive conversations with your data using state-of-the-art AI.

## 🌟 Features

*   **Multi-Format Support**: Upload and process **PDF**, **Word (DOCX)**, and **Text (TXT)** files.
*   **Advanced RAG Architecture**: Uses **FAISS** (Facebook AI Similarity Search) for efficient vector storage and retrieval.
*   **Google Gemini Integration**:
    *   **Embeddings**: Uses `models/text-embedding-004` for high-quality text representation.
    *   **Generation**: Uses `models/gemini-2.5-flash` for fast and accurate answers.
*   **Persistent Indexing**: Saves your vector index locally so you don't have to rebuild it every time.
*   **Secure API Key Management**: Supports environment variables (`.env`) or manual entry via the sidebar.

## 🛠️ Technology Stack

*   **Frontend**: [Streamlit](https://streamlit.io/)
*   **LLM & Embeddings**: [Google Gemini API](https://ai.google.dev/)
*   **Vector Database**: [FAISS](https://github.com/facebookresearch/faiss)
*   **Document Processing**: `pypdf`, `python-docx`

## 🚀 Getting Started

### Prerequisites

*   Python 3.8 or higher
*   A Google Cloud Project with the **Gemini API** enabled.
*   An API Key from [Google AI Studio](https://aistudio.google.com/).

### Installation

1.  **Clone the repository** (or download the files):
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up Environment Variables**:
    Create a `.env` file in the root directory and add your API Key:
    ```env
    GEMINI_API_KEY="your_api_key_here"
    ```
    *(Alternatively, you can skip this and enter the key in the app sidebar)*.

### Usage

1.  **Run the application**:
    ```bash
    streamlit run app.py
    ```

2.  **Interact with the App**:
    *   Open the URL shown in your terminal (usually `http://localhost:8501`).
    *   **Upload**: Use the sidebar to upload your documents (PDF/DOCX/TXT).
    *   **Build Index**: Click **"Build/Update Index"** to process the files.
    *   **Chat**: Ask questions about your documents in the main chat window.

## 📂 Project Structure

```
├── app.py                # Main application logic
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables (API Key)
├── .gitignore            # Files to ignore in version control
├── uploads/              # Temporary storage for uploaded files
└── rag_*.index/.json     # Generated vector indices (local cache)
```

## ⚠️ Troubleshooting

*   **API Key Error**: Ensure your `.env` file is named correctly and the key is valid. If it expires, generate a new one.
*   **Index Issues**: If you change documents, make sure to click "Build/Update Index" to refresh the knowledge base.
