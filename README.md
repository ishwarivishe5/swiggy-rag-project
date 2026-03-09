# 🍕 Swiggy Annual Report — RAG Q&A System

An AI-powered Question Answering system built on Retrieval-Augmented Generation (RAG), allowing users to ask natural language questions about Swiggy's Annual Report and receive accurate, document-grounded answers.

## 📄 Source Document

- **Document**: Swiggy Annual Report (FY2024)
- **Source**: [https://ir.swiggy.com/annual-reports](https://ir.swiggy.com/annual-reports)
- **Format**: PDF

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐
│  PDF Report │────▶│ Document Processor│────▶│ Text Chunks   │
└─────────────┘     └──────────────────┘     └───────┬───────┘
                                                      │
                                               ┌──────▼──────┐
                                               │  Embeddings  │
                                               │(MiniLM-L6-v2)│
                                               └──────┬───────┘
                                                      │
┌─────────────┐     ┌──────────────────┐     ┌───────▼───────┐
│  User Query │────▶│   Query Embed    │────▶│  FAISS Index  │
└─────────────┘     └──────────────────┘     └───────┬───────┘
                                                      │ Top-K
                                               ┌──────▼───────┐
                                               │  Retrieved   │
                                               │   Contexts   │
                                               └──────┬───────┘
                                                      │
                                               ┌──────▼───────┐
                                               │ Claude API   │
                                               │(Sonnet 4.6)  │
                                               └──────┬───────┘
                                                      │
                                               ┌──────▼───────┐
                                               │   Answer +   │
                                               │   Sources    │
                                               └──────────────┘
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| PDF Parsing | `pdfplumber` |
| Text Chunking | Sentence-aware sliding window (800 chars, 150 overlap) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | `FAISS` (IndexFlatIP — cosine similarity) |
| LLM | Anthropic Claude Sonnet 4.6 |
| Web UI | Flask + Vanilla JS |

## 📁 Project Structure

```
swiggy-rag/
├── src/
│   ├── rag_engine.py       # Core RAG pipeline
│   └── app.py              # Flask web server
├── templates/
│   └── index.html          # Beautiful Q&A UI
├── data/
│   ├── swiggy_annual_report.pdf  ← Place your PDF here
│   └── vector_store/       # Auto-created on ingestion
├── cli.py                  # Command-line interface
├── requirements.txt
└── README.md
```

## ⚙️ Setup & Installation

### 1. Clone & Install

```bash
git clone <repo-url>
cd swiggy-rag
pip install -r requirements.txt
```

### 2. Download the Annual Report

Download the Swiggy Annual Report PDF from:
👉 https://ir.swiggy.com/annual-reports

Place it at: `./data/swiggy_annual_report.pdf`

### 3. Set Environment Variables

```bash
export ANTHROPIC_API_KEY="your-anthropic-api-key"
export PDF_PATH="./data/swiggy_annual_report.pdf"
export INDEX_PATH="./data/vector_store"
```

Or create a `.env` file:
```
ANTHROPIC_API_KEY=your-anthropic-api-key
PDF_PATH=./data/swiggy_annual_report.pdf
INDEX_PATH=./data/vector_store
```

### 4. Ingest the Document

```bash
python cli.py ingest --pdf ./data/swiggy_annual_report.pdf
```

This will:
- Extract text from all PDF pages
- Clean and preprocess the text
- Split into 800-character chunks with 150-char overlap
- Generate embeddings using all-MiniLM-L6-v2
- Build and save a FAISS index

### 5. Run the Application

**Web Interface (recommended):**
```bash
cd src && python app.py
# Open http://localhost:5000
```

**CLI — Single Question:**
```bash
python cli.py query --question "What is Swiggy's total revenue for FY2024?"
```

**CLI — Interactive Mode:**
```bash
python cli.py interactive
```

**CLI — JSON Output:**
```bash
python cli.py query --question "How many cities does Instamart operate in?" --json
```

## 🔬 How It Works

### Document Processing

1. **PDF Loading**: `pdfplumber` extracts text page-by-page with coordinates
2. **Cleaning**: Removes hyphenation artifacts, normalizes whitespace, strips page numbers
3. **Section Detection**: Pattern-matching detects 14+ document sections (Financial Highlights, Revenue, Instamart, Board, etc.)
4. **Chunking**: Sentence-aware sliding window ensures semantic coherence within chunks

### Embedding & Retrieval

- **Model**: `all-MiniLM-L6-v2` — 384-dim embeddings, fast and accurate
- **Normalization**: L2-normalized embeddings enable cosine similarity via inner product
- **FAISS IndexFlatIP**: Exact nearest-neighbor search (no approximation loss)
- **Top-K**: Retrieves 5 most relevant chunks per query

### Generation

- **Strict grounding**: System prompt explicitly prohibits hallucination
- **Context injection**: Retrieved chunks with page/section metadata are passed to Claude
- **Citation enforcement**: Model instructed to cite page numbers in answers
- **Fallback**: If context doesn't contain answer, model clearly states it

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | Web UI |
| `POST /api/query` | POST | Ask a question |
| `POST /api/ingest` | POST | Trigger ingestion |
| `GET /api/health` | GET | System status |
| `GET /api/sample-questions` | GET | Sample question list |

### Query API Example

```bash
curl -X POST http://localhost:5000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Swiggy total revenue for FY2024?"}'
```

Response:
```json
{
  "query": "What is Swiggy total revenue for FY2024?",
  "answer": "According to the annual report (Page 45)...",
  "confidence": "High",
  "source_pages": [44, 45, 46],
  "contexts": [
    {
      "rank": 1,
      "text": "...",
      "page": 45,
      "section": "Financial Highlights",
      "similarity": 0.8743
    }
  ]
}
```

## 🧪 Sample Questions

- What is Swiggy's total revenue for the latest financial year?
- How many restaurant partners does Swiggy have?
- What is the Gross Order Value (GOV) for Instamart?
- What are the key risk factors mentioned in the annual report?
- Who are the members of Swiggy's Board of Directors?
- What is Swiggy's market position in food delivery?
- How many cities does Swiggy operate in?
- What was Swiggy's net loss for the year?
- What are Swiggy's sustainability initiatives?
- What is the employee count at Swiggy?

## ⚠️ Anti-Hallucination Design

The system is designed to prevent hallucination through:

1. **Strict system prompt**: Model is explicitly told to answer ONLY from provided context
2. **Context-only generation**: No world knowledge is used — only retrieved chunks
3. **Explicit fallback**: When context doesn't contain the answer, model says so clearly
4. **Source citations**: Every answer includes source page numbers
5. **Confidence scoring**: Based on embedding similarity scores

## 📈 Configuration

Edit parameters in `rag_engine.py`:
- `chunk_size`: 800 chars (default) — larger = more context per chunk
- `chunk_overlap`: 150 chars — prevents information loss at boundaries
- `top_k`: 5 — number of retrieved contexts (more = richer context, higher cost)
- `embedding_model`: `all-MiniLM-L6-v2` — can swap for larger models like `all-mpnet-base-v2`
