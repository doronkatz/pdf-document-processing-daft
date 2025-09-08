# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Repository Overview

- **Purpose**: Learning/demo repository for Daft (a distributed dataframe library for Python) focused on scalable PDF processing and text analysis.
- **Key components**:
  - `pdf_daft_pipeline.py` — Comprehensive PDF document processing pipeline with PyMuPDF parsing, Pydantic models, parallel Daft operations, text chunking, embeddings, and Parquet output.
  - `.ipynb_checkpoints/document_processor-checkpoint.ipynb` — Jupyter notebook demonstrating basic Daft DataFrame operations including filtering, aggregation, I/O, visualization, and processing pipelines.
  - Virtual environment (`venv/`) — Includes daft, PyMuPDF, pydantic, sentence-transformers, and common data science packages.

## Environment

- Activate the repository's virtual environment:
  ```bash
  source ./venv/bin/activate
  ```
- Verify installed packages:
  ```bash
  pip list
  ```

## Common Commands

### Run the PDF pipeline
- Show help:
  ```bash
  python pdf_daft_pipeline.py --help
  ```
- Basic run with defaults (processes `./pdfs/` directory, outputs to `./out/`):
  ```bash
  python pdf_daft_pipeline.py
  ```
- Example with custom parameters:
  ```bash
  python pdf_daft_pipeline.py --input-dir ./pdfs --output-dir ./results --chunk-size 300 --embedding-model hash
  ```

### Tests
No tests detected in this repository.

### Notebooks  
- Launch Jupyter Lab to work with the document processing notebook:
  ```bash
  jupyter lab
  ```
- Open `.ipynb_checkpoints/document_processor-checkpoint.ipynb`

## High-level Architecture and Data Flow

### PDF Parsing and Text Extraction
- Uses PyMuPDF (fitz) to read PDF files and extract text content, metadata, and page dimensions
- Implements robust error handling for corrupted or unreadable PDFs

### Structured Data Modeling
- Pydantic models (`DocumentModel`, `PageModel`, `ChunkModel`) define schemas for documents, pages, and text chunks to ensure type safety and validation throughout the pipeline
- Models include fields for paths, text content, character counts, page numbers, and error tracking

### Parallel/Distributed Processing with Daft
- PDF file paths are loaded into a Daft DataFrame for distributed processing
- User-Defined Functions (UDFs) handle PDF parsing, text chunking, and embedding generation
- Pipeline uses DataFrame operations like `explode()`, `with_column()`, and `select()` to transform data at scale
- Supports configurable partitioning for parallel execution

### Text Chunking
- Splits extracted text into overlapping word-based chunks suitable for downstream NLP tasks
- Configurable chunk size (default: 500 words) and overlap (default: 50 words)
- Tracks character positions within original text for precise referencing

### Embeddings
- Generates text embeddings using sentence-transformers with automatic fallback to hash-based embeddings if the library is unavailable
- Supports custom embedding models via `--embedding-model` parameter
- Hash-based fallback provides normalized vector representations for development/testing

### Persistence
- Writes structured outputs to Parquet format for efficient analytics:
  - `docs_parquet/` — Document-level metadata and statistics
  - `pages_parquet/` — Individual page content and properties
  - `chunks_parquet/` — Text chunks with embeddings for vector search and NLP

## Notes

- No separate build step required; run scripts directly with Python
- Pipeline automatically creates sample PDFs if input directory is empty
- Adjust parallelism via `--partitions` flag or let Daft auto-detect based on available CPU cores
- Use `--verbose` flag for detailed execution logging
- Output directory structure is created automatically
