"""
Swiggy RAG Web Application
Flask backend serving the Q&A interface.
"""

import os
import json
import logging
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))  # ensures 'src' context is consistent
from flask import Flask, request, jsonify, render_template, send_from_directory
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=r'D:\Swiggy_rag_project\.env')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# Global pipeline instance
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        from rag_engine import RAGPipeline
        pipeline = RAGPipeline(
            index_path=os.environ.get("INDEX_PATH", "./data/vector_store"),
            top_k=int(os.environ.get("TOP_K", "5"))
        )
        index_path = os.environ.get("INDEX_PATH", "./data/vector_store")
        if Path(f"{index_path}/index.faiss").exists():
            logger.info("Loading existing vector index...")
            pipeline.load_index()
        else:
            logger.warning("No index found. Please run ingestion first.")
    return pipeline


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/query', methods=['POST'])
def query():
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    question = data['question'].strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400

    try:
        rag = get_pipeline()
        response = rag.query(question)

        return jsonify({
            "query": response.query,
            "answer": response.answer,
            "confidence": response.confidence,
            "source_pages": response.source_pages,
            "contexts": [
                {
                    "rank": ctx.rank,
                    "text": ctx.chunk.text[:500] + "..." if len(ctx.chunk.text) > 500 else ctx.chunk.text,
                    "page": ctx.chunk.page_number,
                    "section": ctx.chunk.section,
                    "similarity": round(ctx.similarity_score, 4)
                }
                for ctx in response.retrieved_contexts
            ]
        })
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/ingest', methods=['POST'])
def ingest():
    """Trigger document ingestion."""
    data = request.get_json()
    pdf_path = data.get('pdf_path', os.environ.get('PDF_PATH', './data/swiggy_annual_report.pdf'))

    if not Path(pdf_path).exists():
        return jsonify({"error": f"PDF not found at: {pdf_path}"}), 404

    try:
        from rag_engine import RAGPipeline
        global pipeline
        pipeline = RAGPipeline(
            pdf_path=pdf_path,
            index_path=os.environ.get("INDEX_PATH", "./data/vector_store"),
        )
        pipeline.ingest()
        return jsonify({"message": "Ingestion complete!", "chunks": len(pipeline.chunks)})
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    index_path = os.environ.get("INDEX_PATH", "./data/vector_store")
    index_exists = Path(f"{index_path}/index.faiss").exists()
    return jsonify({
        "status": "ok",
        "index_ready": index_exists,
        "model": "claude-sonnet-4-6"
    })


@app.route('/api/sample-questions', methods=['GET'])
def sample_questions():
    return jsonify({
        "questions": [
            "What is Swiggy's total revenue for the latest financial year?",
            "How many restaurant partners does Swiggy have?",
            "What is the Gross Order Value (GOV) for Instamart?",
            "What are the key risk factors mentioned in the annual report?",
            "Who are the members of Swiggy's Board of Directors?",
            "What is Swiggy's market position in food delivery?",
            "How many cities does Swiggy operate in?",
            "What was Swiggy's net loss for the year?",
            "What are Swiggy's sustainability initiatives?",
            "What is the employee count at Swiggy?",
        ]
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
