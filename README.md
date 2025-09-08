# PDF Document Processing Pipeline with Daft

A comprehensive demonstration of Daft's capabilities for processing PDF documents at scale. This pipeline demonstrates:

- PDF parsing and text extraction using PyMuPDF
- Structured data modeling with Pydantic
- Parallel processing using Daft's distributed DataFrame operations
- Text chunking for downstream NLP tasks
- Text embedding generation with fallback options
- Writing structured data to Parquet format

Based on the example from: https://docs.daft.ai/en/stable/examples/document-processing/

## Features

✅ **PDF Processing**: Extract text and metadata from PDF files  
✅ **Text Chunking**: Create overlapping text chunks for NLP applications  
✅ **Embeddings**: Generate text embeddings using SentenceTransformers or hash fallback  
✅ **Parallel Processing**: Leverage Daft's distributed processing capabilities  
✅ **Error Handling**: Robust error handling with detailed reporting  
✅ **Multiple Output Formats**: Export to Parquet for efficient downstream processing  
✅ **Sample Data Generation**: Create sample PDFs if none are provided  

## Installation

### Prerequisites

```bash
pip install -U getdaft pymupdf pydantic pyarrow
pip install -U sentence-transformers  # optional for real embeddings
```

### Using the script

The script is self-contained and includes dependency management.

## Usage

### Basic Usage

```bash
# Process PDFs in ./pdfs directory, output to ./out
python pdf_daft_pipeline.py

# Create sample PDFs and process them
python pdf_daft_pipeline.py --create-samples 5

# Use different chunk size and overlap
python pdf_daft_pipeline.py --chunk-size 300 --chunk-overlap 50
```

### Advanced Usage

```bash
# Use custom embedding model
python pdf_daft_pipeline.py --embedding-model sentence-transformers/all-MiniLM-L6-v2

# Use hash-based embeddings (faster, less accurate)
python pdf_daft_pipeline.py --embedding-model hash

# Process with custom settings
python pdf_daft_pipeline.py \
    --input-dir ./my-pdfs \
    --output-dir ./results \
    --partitions 8 \
    --max-chars-per-page 50000 \
    --chunk-size 500 \
    --chunk-overlap 100 \
    --fail-on-error

# Enable verbose logging
python pdf_daft_pipeline.py --verbose
```

### Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--input-dir` | `./pdfs` | Directory containing PDF files |
| `--output-dir` | `./out` | Output directory for results |
| `--partitions` | auto | Number of partitions for parallel processing |
| `--chunk-size` | 500 | Number of words per chunk |
| `--chunk-overlap` | 50 | Number of words to overlap between chunks |
| `--max-chars-per-page` | 20000 | Maximum characters per page |
| `--embedding-model` | auto | Embedding model: 'auto', 'hash', or SentenceTransformers model |
| `--create-samples` | 3 | Number of sample PDFs to create if input dir is empty |
| `--fail-on-error` | False | Stop pipeline on first parse error |
| `--verbose` | False | Enable verbose logging |

## Output Structure

The pipeline generates three Parquet datasets:

### 1. Documents (`./out/docs_parquet/`)
Document-level metadata and statistics:
- `path`: Source PDF file path
- `title`: Document title (from metadata or filename)
- `num_pages`: Number of pages
- `total_chars`: Total character count
- `error`: Error message if processing failed
- `doc_hash`: SHA256 hash for deduplication
- `is_valid`: Boolean indicating successful processing

### 2. Pages (`./out/pages_parquet/`)
Page-level text content:
- `path`: Source PDF file path
- `title`: Document title
- `page_num`: Page number
- `page_chars`: Character count for this page
- `page_text`: Extracted text content

### 3. Chunks (`./out/chunks_parquet/`)
Text chunks with embeddings:
- `path`: Source PDF file path
- `page_num`: Page number
- `chunk_id`: Chunk ID within page
- `char_start`: Start position in page text
- `char_end`: End position in page text
- `chunk_chars`: Character count for chunk
- `chunk_text`: Chunk text content
- `chunk_hash`: SHA256 hash for deduplication
- `embedding`: Text embedding vector (list of floats)
- `embedding_dim`: Embedding vector dimension

## Architecture

The pipeline uses Daft's distributed DataFrame operations to process PDFs efficiently:

1. **PDF Discovery**: Scan input directory for PDF files
2. **Document Parsing**: Parse PDFs in parallel using UDFs
3. **Text Chunking**: Create overlapping text chunks
4. **Embedding Generation**: Generate text embeddings
5. **Export**: Write structured data to Parquet

### Key Components

- **Pydantic Models**: Ensure data structure validation
- **User-Defined Functions (UDFs)**: Custom processing logic
- **Error Handling**: Graceful failure handling per document
- **Hash-based Embeddings**: Fallback when SentenceTransformers unavailable

## Performance

The pipeline automatically:
- Detects available CPU cores for optimal parallelism
- Processes documents in parallel using Daft's execution engine
- Streams results to Parquet for memory efficiency

## Example Output

```
============================================================
PIPELINE SUMMARY
============================================================
Processed 2 documents
Documents with errors: 0
Total pages: 4
Total characters: 1,440
Total chunks: 164
Embedding model: hash
Embedding dimension: 128
Processing time: 0.27 seconds

Output files written to:
  Documents: ./out/docs_parquet/
  Pages:     ./out/pages_parquet/
  Chunks:    ./out/chunks_parquet/

Pipeline completed successfully!
```

## Troubleshooting

### Common Issues

1. **Missing Dependencies**: Install required packages with pip
2. **No PDFs Found**: Use `--create-samples N` to generate test data
3. **Out of Memory**: Reduce `--max-chars-per-page` or `--chunk-size`
4. **Slow Processing**: Increase `--partitions` for better parallelism

### Ray Integration

For better parallelism with larger datasets, consider using Ray:

```python
import daft
daft.context.set_runner_ray()
```

## License

This is a demonstration script based on Daft's documentation examples.
