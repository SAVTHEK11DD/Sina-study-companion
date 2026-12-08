# Sina — Your Study Companion

**An AI-powered study companion that helps students understand and interact with their study materials using Retrieval-Augmented Generation (RAG).**

Sina allows students to upload PDF study materials, ask questions about their content, and receive AI-generated answers grounded in the uploaded documents.

## Overview

Studying often involves searching through lengthy PDFs, lecture notes, and academic materials to find specific information.

Sina aims to make that process easier by combining document processing, semantic search, and generative AI into one academic workspace.

Instead of relying entirely on a language model's existing knowledge, Sina retrieves relevant information from uploaded study materials and uses it as context when generating answers.

## Features

- **PDF Upload:** Upload academic materials directly into the application.
- **Document Processing:** Extract readable text from PDF documents.
- **Retrieval-Augmented Generation:** Retrieve relevant document content to ground AI-generated answers.
- **AI-Powered Q&A:** Ask questions about your uploaded study materials.
- **Conversational Interaction:** Continue conversations with context from previous messages.
- **Document Management:** View and delete uploaded study materials.
- **Source Retrieval:** Access the document references associated with generated answers.
- **Minimalist Interface:** A monochrome academic workspace designed to keep the focus on studying.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application language |
| Streamlit | User interface |
| LlamaIndex | RAG orchestration |
| Google Gemini | Language model |
| Gemini Embeddings | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |

## How It Works

Sina follows a Retrieval-Augmented Generation workflow.

1. **Upload:** A student uploads a PDF document.
2. **Extraction:** PyPDF extracts readable text from the document.
3. **Chunking:** LlamaIndex splits the extracted text into smaller chunks.
4. **Embedding:** Gemini converts the chunks into numerical vector representations.
5. **Storage:** ChromaDB stores the vectors for semantic retrieval.
6. **Retrieval:** When a student asks a question, Sina searches for relevant document chunks.
7. **Generation:** Gemini uses the retrieved information to generate a contextual answer.

```text
       PDF Documents
             |
             v
       Text Extraction
             |
             v
       Text Chunking
             |
             v
      Gemini Embeddings
             |
             v
          ChromaDB
             |
             |
       User Question
             |
             v
      Semantic Retrieval
             |
             v
     Relevant Context
             |
             v
        Gemini LLM
             |
             v
       Generated Answer
```

## Getting Started

### Prerequisites

Before running Sina, make sure you have:

- Python installed
- Git installed
- A Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/SAVTHEK11DD/Sina-study-companion.git
```

Navigate into the project directory:

```bash
cd Sina-study-companion
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key

GEMINI_MODEL=gemini-3.5-flash-lite

EMBEDDING_MODEL=gemini-embedding-2-preview
```

Replace the placeholder with your actual Gemini API key.

**Never commit your `.env` file or expose your API key publicly.**

### 5. Run the Application

```bash
streamlit run app.py
```

Sina should now be accessible through your local browser.

**Note:** Some directories, such as `chroma_db/` and `.env`, are generated or configured locally and are excluded from version control.

## Current Status

Sina is an ongoing project. The current focus is building a functional document-based RAG study assistant with a clean interface and reliable retrieval.

Further improvements will focus on retrieval quality, document processing, conversation handling, and deployment.

## Future Improvements

- Improved document chunking and retrieval strategies.
- Support for additional document formats.
- Better source attribution and page references.
- More advanced conversational memory.
- Improved handling of scanned PDFs.
- Deployment for wider student access.

## Contributing

Contributions, suggestions, and bug reports are welcome.

If you find an issue or have an idea for improvement, feel free to open an issue or submit a pull request.

## Author

Developed as an independent project to explore practical applications of AI, LLMs, and Retrieval-Augmented Generation in academic learning.

---

**Sina — Your Study Companion.**
