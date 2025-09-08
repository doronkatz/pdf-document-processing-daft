#!/usr/bin/env python3
"""
PDF Document Processing Pipeline with Daft

A comprehensive demonstration of Daft's capabilities for processing PDF documents.
This script demonstrates:
- PDF parsing and text extraction using PyMuPDF
- Structured data modeling with Pydantic
- Parallel processing using Daft's distributed DataFrame operations
- Text chunking for downstream NLP tasks
- Text embedding generation with fallback options
- Writing structured data to Parquet format

Based on the example from: https://docs.daft.ai/en/stable/examples/document-processing/

Usage Examples:
    python pdf_daft_pipeline.py --input-dir ./pdfs --output-dir ./out --create-samples 5
    python pdf_daft_pipeline.py --embedding-model sentence-transformers/all-MiniLM-L6-v2
    python pdf_daft_pipeline.py --embedding-model hash --chunk-size 300 --chunk-overlap 50

Dependencies:
    pip install -U getdaft pymupdf pydantic pyarrow
    pip install -U sentence-transformers  # optional for real embeddings
"""

import argparse
import hashlib
import logging
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Configure logging early
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# Dependency management with lazy importing
def ensure_pkg(pkg: str, import_name: Optional[str] = None):
    """Lazy package installer - installs package if not available"""
    try:
        return __import__(import_name or pkg)
    except ImportError:
        logger.info(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
        return __import__(import_name or pkg)

# Core imports
try:
    import fitz  # PyMuPDF
    import daft
    from daft import col, udf
    from daft.datatype import DataType
    from pydantic import BaseModel, Field, ValidationError
except ImportError as e:
    logger.error(f"Missing required dependency: {e}")
    logger.error("Please install: pip install -U getdaft pymupdf pydantic pyarrow")
    sys.exit(1)

# Print versions for visibility
logger.info(f"Daft version: {daft.__version__}")
logger.info(f"PyMuPDF version: {fitz.__version__}")


# ============================================================================
# PYDANTIC MODELS FOR STRUCTURED DATA
# ============================================================================

class PageModel(BaseModel):
    """Model for a single PDF page"""
    page_num: int = Field(ge=1)
    text: str
    n_chars: int = Field(ge=0)
    width: float = Field(ge=0)
    height: float = Field(ge=0)


class DocumentModel(BaseModel):
    """Model for a complete PDF document"""
    path: str
    title: str
    num_pages: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    pages: List[PageModel]
    error: Optional[str] = None


class ChunkModel(BaseModel):
    """Model for a text chunk from a document"""
    path: str
    page_num: int = Field(ge=1)
    chunk_id: int = Field(ge=0)
    text: str
    n_chars: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


# ============================================================================
# TEXT PROCESSING UTILITIES
# ============================================================================

_ws_re = re.compile(r"\s+")


def clean_text(s: str, max_chars: int) -> str:
    """Clean and normalize text"""
    s = _ws_re.sub(" ", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars]
    return s


def chunk_text(s: str, chunk_size: int, overlap: int) -> List[Tuple[int, int, str]]:
    """
    Chunk text into overlapping segments based on word count
    
    Args:
        s: Text to chunk
        chunk_size: Number of words per chunk
        overlap: Number of words to overlap between chunks
        
    Returns:
        List of (char_start, char_end, chunk_text) tuples
    """
    if chunk_size <= 0:
        return [(0, len(s), s)]
    
    words = s.split()
    if not words:
        return [(0, 0, "")]
    
    chunks = []
    start_idx = 0
    
    while start_idx < len(words):
        end_idx = min(len(words), start_idx + chunk_size)
        chunk_words = words[start_idx:end_idx]
        chunk_str = " ".join(chunk_words)
        
        # Calculate character positions
        char_start = len(" ".join(words[:start_idx])) + (1 if start_idx > 0 else 0)
        char_end = char_start + len(chunk_str)
        
        chunks.append((char_start, char_end, chunk_str))
        
        if end_idx == len(words):
            break
        
        start_idx = max(end_idx - overlap, start_idx + 1)
    
    return chunks


def sha256_text(s: str) -> str:
    """Generate SHA256 hash of text"""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ============================================================================
# SAMPLE PDF GENERATION
# ============================================================================

def ensure_sample_pdfs(input_dir: Path, n: int = 3, pages_per_pdf: int = 2) -> List[Path]:
    """Create sample PDFs if directory is empty"""
    input_dir.mkdir(parents=True, exist_ok=True)
    existing = list(input_dir.glob("*.pdf"))
    
    if existing:
        logger.info(f"Found {len(existing)} existing PDFs")
        return existing
    
    logger.info(f"Creating {n} sample PDFs with {pages_per_pdf} pages each")
    created = []
    
    for i in range(n):
        doc = fitz.open()  # Create new PDF
        
        for p in range(pages_per_pdf):
            page = doc.new_page()
            content = (
                f"Sample PDF #{i+1} - Page {p+1}\n\n"
                f"Generated at {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                f"Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
                f"Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
                f"Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris "
                f"nisi ut aliquip ex ea commodo consequat.\n\n"
                f"Duis aute irure dolor in reprehenderit in voluptate velit esse "
                f"cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat "
                f"cupidatat non proident, sunt in culpa qui officia deserunt mollit "
                f"anim id est laborum.\n\n"
                f"This is page {p+1} of document {i+1}. The text contains various "
                f"information that can be processed using Daft's powerful document "
                f"processing capabilities."
            )
            
            # Insert text at position (72, 72) with font size 12
            page.insert_text((72, 72), content, fontsize=12)
        
        out_path = input_dir / f"sample_{i+1:03d}.pdf"
        doc.save(out_path.as_posix())
        doc.close()
        created.append(out_path)
    
    logger.info(f"Created {len(created)} sample PDFs in {input_dir}")
    return created


# ============================================================================
# EMBEDDING UTILITIES
# ============================================================================

_EMBEDDER = {"kind": None, "model": None}


def get_embedder(kind: str = "auto"):
    """Get or initialize embedding model"""
    if _EMBEDDER["model"] is not None:
        return _EMBEDDER
    
    logger.info(f"Initializing embedder: {kind}")
    
    if kind == "hash":
        _EMBEDDER.update(kind="hash", model=None)
    elif kind == "auto":
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            _EMBEDDER.update(kind="st", model=model)
            logger.info("Using SentenceTransformers for embeddings")
        except Exception as e:
            logger.warning(f"SentenceTransformers not available ({e}), using hash fallback")
            _EMBEDDER.update(kind="hash", model=None)
    else:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(kind)
            _EMBEDDER.update(kind="st", model=model)
            logger.info(f"Using custom SentenceTransformers model: {kind}")
        except Exception as e:
            logger.error(f"Failed to load embedding model {kind}: {e}")
            raise
    
    return _EMBEDDER


def hash_embed(text: str, dim: int = 128) -> List[float]:
    """Create hash-based embedding for text"""
    vec = [0.0] * dim
    
    for token in text.split():
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 1.0
    
    # L2 normalize
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [float(x / norm) for x in vec]


# ============================================================================
# DAFT UDFs
# ============================================================================

# Define Daft data types for structured returns
DOC_STRUCT = DataType.struct({
    "path": DataType.string(),
    "title": DataType.string(),
    "num_pages": DataType.int64(),
    "total_chars": DataType.int64(),
    "pages": DataType.list(
        DataType.struct({
            "page_num": DataType.int64(),
            "n_chars": DataType.int64(),
            "width": DataType.float64(),
            "height": DataType.float64(),
            "text": DataType.string(),
        })
    ),
    "error": DataType.string(),
})

CHUNK_STRUCT = DataType.struct({
    "page_num": DataType.int64(),
    "chunk_id": DataType.int64(),
    "text": DataType.string(),
    "n_chars": DataType.int64(),
    "char_start": DataType.int64(),
    "char_end": DataType.int64(),
})

CHUNK_LIST = DataType.list(CHUNK_STRUCT)


@udf(return_dtype=DOC_STRUCT)
def parse_pdf_udf(paths, max_chars_per_pages) -> List[Dict[str, Any]]:
    """Parse PDF and extract structured document data"""
    results = []
    
    for path, max_chars_per_page in zip(paths.to_pylist(), max_chars_per_pages.to_pylist()):
        try:
            doc = fitz.open(path)
            
            # Get document title from metadata or filename
            title = (doc.metadata or {}).get("title") or Path(path).name
            
            pages = []
            total_chars = 0
            
            for i, page in enumerate(doc, start=1):
                rect = page.rect
                raw_text = page.get_text("text") or ""
                text = clean_text(raw_text, max_chars_per_page)
                n_chars = len(text)
                total_chars += n_chars
                
                pages.append({
                    "page_num": i,
                    "n_chars": n_chars,
                    "width": float(rect.width),
                    "height": float(rect.height),
                    "text": text,
                })
            
            doc.close()
            
            payload = {
                "path": path,
                "title": title,
                "num_pages": len(pages),
                "total_chars": total_chars,
                "pages": pages,
                "error": None,
            }
            
            # Validate with Pydantic
            DocumentModel(
                path=payload["path"],
                title=payload["title"],
                num_pages=payload["num_pages"],
                total_chars=payload["total_chars"],
                pages=[PageModel(**p) for p in pages],
                error=payload["error"],
            )
            
            results.append(payload)
            
        except Exception as e:
            results.append({
                "path": path,
                "title": Path(path).name,
                "num_pages": 0,
                "total_chars": 0,
                "pages": [],
                "error": f"{type(e).__name__}: {str(e)}",
            })
    
    return results


@udf(return_dtype=DataType.list(CHUNK_STRUCT))
def chunk_pages_udf(pages_list, chunk_sizes, chunk_overlaps) -> List[List[Dict[str, Any]]]:
    """Create text chunks from pages"""
    results = []
    
    for pages, chunk_size, chunk_overlap in zip(pages_list.to_pylist(), chunk_sizes.to_pylist(), chunk_overlaps.to_pylist()):
        out = []
        
        for page in pages or []:
            page_text = page.get("text", "")
            page_num = int(page.get("page_num", 1))
            
            text_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=chunk_overlap)
            
            for chunk_id, (char_start, char_end, chunk_content) in enumerate(text_chunks):
                out.append({
                    "page_num": page_num,
                    "chunk_id": chunk_id,
                    "text": chunk_content,
                    "n_chars": len(chunk_content),
                    "char_start": char_start,
                    "char_end": char_end,
                })
        
        results.append(out)
    
    return results


@udf(return_dtype=DataType.list(DataType.float32()))
def embed_text_udf(texts, embedding_models) -> List[List[float]]:
    """Generate text embeddings"""
    results = []
    
    for text, embedding_model in zip(texts.to_pylist(), embedding_models.to_pylist()):
        emb = get_embedder(embedding_model)
        
        if emb["kind"] == "st":
            vec = emb["model"].encode(text, normalize_embeddings=True).tolist()
            results.append([float(x) for x in vec])
        else:
            results.append(hash_embed(text))
    
    return results


@udf(return_dtype=DataType.string())
def doc_hash_udf(titles, total_chars_list) -> List[str]:
    """Generate document hash for deduplication"""
    return [sha256_text(f"{title}|{total_chars}") for title, total_chars in zip(titles.to_pylist(), total_chars_list.to_pylist())]


@udf(return_dtype=DataType.string())
def chunk_hash_udf(paths, page_nums, chunk_ids) -> List[str]:
    """Generate chunk hash for deduplication"""
    return [sha256_text(f"{path}|{page_num}|{chunk_id}") for path, page_num, chunk_id in zip(paths.to_pylist(), page_nums.to_pylist(), chunk_ids.to_pylist())]


@udf(return_dtype=DataType.int64())
def vec_len_udf(vecs) -> List[int]:
    """Get embedding vector length"""
    return [len(vec or []) for vec in vecs.to_pylist()]


# ============================================================================
# MAIN PROCESSING PIPELINE
# ============================================================================

def build_pipeline(
    input_dir: str,
    output_dir: str,
    partitions: Optional[int] = None,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    max_chars_per_page: int = 20000,
    embedding_model: str = "auto",
    create_samples: int = 3,
    fail_on_error: bool = False,
) -> Dict[str, Any]:
    """
    Build and execute the complete PDF processing pipeline
    
    Returns summary statistics
    """
    logger.info("Starting PDF processing pipeline")
    
    # Step 1: Discover PDF files
    logger.info(f"Scanning for PDFs in: {input_dir}")
    pdf_paths = sorted([str(p) for p in Path(input_dir).glob("**/*.pdf")])
    
    if not pdf_paths and create_samples > 0:
        logger.info("No PDFs found, creating samples")
        ensure_sample_pdfs(Path(input_dir), n=create_samples)
        pdf_paths = sorted([str(p) for p in Path(input_dir).glob("**/*.pdf")])
    
    if not pdf_paths:
        raise SystemExit("No PDFs found and no samples created")
    
    logger.info(f"Found {len(pdf_paths)} PDF files")
    
    # Step 2: Create initial DataFrame
    df_files = daft.from_pydict({"path": pdf_paths})
    
    if partitions is None:
        partitions = min(max(len(pdf_paths), os.cpu_count() or 1), 64)
    
    logger.info(f"Using {partitions} partitions for processing")
    df_files = df_files.repartition(partitions)
    
    # Step 3: Parse PDFs into structured documents
    logger.info("Parsing PDFs...")
    df_docs = df_files.with_column(
        "doc",
        parse_pdf_udf(col("path"), daft.lit(max_chars_per_page))
    )
    
    # Project document-level columns
    df_docs = df_docs.select(
        "path",
        col("doc")["title"].alias("title"),
        col("doc")["num_pages"].alias("num_pages"),
        col("doc")["total_chars"].alias("total_chars"),
        col("doc")["error"].alias("error"),
        col("doc")["pages"].alias("pages"),
    )
    
    # Add document hash and validity flag
    df_docs = df_docs.with_column("doc_hash", doc_hash_udf(col("title"), col("total_chars")))
    df_docs = df_docs.with_column("is_valid", col("error").is_null())
    
    # Check for errors if fail_on_error is set
    if fail_on_error:
        # Collect to check for errors (this will execute the pipeline up to this point)
        error_check = df_docs.where(col("error").is_not_null()).select("path", "error").collect()
        if len(error_check) > 0:
            logger.error(f"Found {len(error_check)} documents with errors:")
            for row in error_check.to_pydict():
                logger.error(f"  {row['path']}: {row['error']}")
            raise SystemExit("Stopping due to parse errors (--fail-on-error)")
    
    # Step 4: Create page-level DataFrame
    logger.info("Exploding to page-level data...")
    df_pages = (
        df_docs.select("path", "title", "pages")
               .explode("pages")
               .with_column("page_num", col("pages")["page_num"])
               .with_column("page_text", col("pages")["text"])
               .with_column("page_chars", col("pages")["n_chars"])
               .exclude("pages")
    )
    
    # Step 5: Generate chunks
    logger.info(f"Creating text chunks (size={chunk_size}, overlap={chunk_overlap})...")
    df_chunklists = (
        df_docs.select("path", "pages")
               .with_column("chunks", chunk_pages_udf(col("pages"), daft.lit(chunk_size), daft.lit(chunk_overlap)))
               .exclude("pages")
    )
    
    df_chunks = (
        df_chunklists.explode("chunks")
                     .with_column("page_num", col("chunks")["page_num"])
                     .with_column("chunk_id", col("chunks")["chunk_id"])
                     .with_column("chunk_text", col("chunks")["text"])
                     .with_column("chunk_chars", col("chunks")["n_chars"])
                     .with_column("char_start", col("chunks")["char_start"])
                     .with_column("char_end", col("chunks")["char_end"])
                     .exclude("chunks")
    )
    
    # Add chunk hash
    df_chunks = df_chunks.with_column("chunk_hash", chunk_hash_udf(col("path"), col("page_num"), col("chunk_id")))
    
    # Step 6: Generate embeddings
    logger.info(f"Generating embeddings using model: {embedding_model}")
    df_chunks = df_chunks.with_column(
        "embedding",
        embed_text_udf(col("chunk_text"), daft.lit(embedding_model))
    )
    
    # Add embedding dimension
    df_chunks = df_chunks.with_column("embedding_dim", vec_len_udf(col("embedding")))
    
    # Step 7: Write outputs to Parquet
    logger.info(f"Writing results to: {output_dir}")
    
    output_path = Path(output_dir)
    docs_out = output_path / "docs_parquet"
    pages_out = output_path / "pages_parquet"
    chunks_out = output_path / "chunks_parquet"
    
    for p in [docs_out, pages_out, chunks_out]:
        p.mkdir(parents=True, exist_ok=True)
    
    # Write document-level data
    df_docs_out = df_docs.select("path", "title", "num_pages", "total_chars", "error", "doc_hash", "is_valid")
    df_docs_out.write_parquet(docs_out.as_posix())
    logger.info(f"Wrote document data to: {docs_out}")
    
    # Write page-level data
    df_pages_out = df_pages.select("path", "title", "page_num", "page_chars", "page_text")
    df_pages_out.write_parquet(pages_out.as_posix())
    logger.info(f"Wrote page data to: {pages_out}")
    
    # Write chunk-level data (with embeddings)
    df_chunks_out = df_chunks.select(
        "path", "page_num", "chunk_id", "char_start", "char_end", 
        "chunk_chars", "chunk_text", "chunk_hash", "embedding", "embedding_dim"
    )
    df_chunks_out.write_parquet(chunks_out.as_posix())
    logger.info(f"Wrote chunk data to: {chunks_out}")
    
    # Collect summary statistics
    logger.info("Collecting summary statistics...")
    
    # Get counts by collecting small aggregated DataFrames
    doc_stats = df_docs.agg([
        daft.col("path").count().alias("total_docs"),
        (~daft.col("error").is_null()).cast(daft.DataType.int64()).sum().alias("docs_with_errors"),
        daft.col("num_pages").sum().alias("total_pages"),
        daft.col("total_chars").sum().alias("total_chars")
    ]).collect()
    
    chunk_stats = df_chunks.agg([
        daft.col("chunk_id").count().alias("total_chunks"),
        daft.col("embedding_dim").max().alias("embedding_dim")
    ]).collect()
    
    # Convert to dictionaries for easier access
    doc_summary = doc_stats.to_pydict()
    chunk_summary = chunk_stats.to_pydict()
    
    summary = {
        "total_docs": doc_summary["total_docs"][0] if doc_summary["total_docs"] else 0,
        "docs_with_errors": doc_summary["docs_with_errors"][0] if doc_summary["docs_with_errors"] else 0,
        "total_pages": doc_summary["total_pages"][0] if doc_summary["total_pages"] else 0,
        "total_chars": doc_summary["total_chars"][0] if doc_summary["total_chars"] else 0,
        "total_chunks": chunk_summary["total_chunks"][0] if chunk_summary["total_chunks"] else 0,
        "embedding_dim": chunk_summary["embedding_dim"][0] if chunk_summary["embedding_dim"] else 0,
        "embedding_model": embedding_model,
    }
    
    return summary, (df_docs_out, df_pages_out, df_chunks_out)


# ============================================================================
# SAMPLE DATA DISPLAY
# ============================================================================

def display_sample_data(
    df_docs_out, df_pages_out, df_chunks_out, 
    sample_size: int = 5, 
    show_embeddings: bool = False
):
    """Display sample data from each output dataset"""
    
    logger.info("=" * 60)
    logger.info("SAMPLE DATA FROM PROCESSED DATASETS")
    logger.info("=" * 60)
    
    # Sample document data
    logger.info(f"\n📄 DOCUMENT DATA (showing up to {sample_size} rows):")
    logger.info("-" * 50)
    try:
        docs_sample = df_docs_out.limit(sample_size).collect()
        print(docs_sample)
        
        # Show document statistics
        doc_data = docs_sample.to_pydict()
        if doc_data and 'path' in doc_data:
            logger.info(f"\n📊 Document Summary:")
            for i, path in enumerate(doc_data['path'][:sample_size]):
                title = doc_data['title'][i] if i < len(doc_data['title']) else 'N/A'
                num_pages = doc_data['num_pages'][i] if i < len(doc_data['num_pages']) else 0
                total_chars = doc_data['total_chars'][i] if i < len(doc_data['total_chars']) else 0
                logger.info(f"  • {title}: {num_pages} pages, {total_chars:,} chars")
    except Exception as e:
        logger.error(f"Error displaying document samples: {e}")
    
    # Sample page data
    logger.info(f"\n📑 PAGE DATA (showing up to {sample_size} rows):")
    logger.info("-" * 50)
    try:
        pages_sample = df_pages_out.limit(sample_size).collect()
        # Show page data without full text to keep output manageable
        pages_display = pages_sample.select("path", "title", "page_num", "page_chars")
        print(pages_display)
        
        # Show sample page text (truncated)
        page_data = pages_sample.to_pydict()
        if page_data and 'page_text' in page_data:
            logger.info(f"\n📝 Sample Page Text (first 200 chars):")
            for i, text in enumerate(page_data['page_text'][:min(2, sample_size)]):
                page_num = page_data['page_num'][i] if i < len(page_data['page_num']) else 'N/A'
                title = page_data['title'][i] if i < len(page_data['title']) else 'N/A'
                preview = (text[:200] + "...") if len(text) > 200 else text
                logger.info(f"  Page {page_num} of '{title}': {preview}")
    except Exception as e:
        logger.error(f"Error displaying page samples: {e}")
    
    # Sample chunk data
    logger.info(f"\n🧩 CHUNK DATA (showing up to {sample_size} rows):")
    logger.info("-" * 50)
    try:
        chunks_sample = df_chunks_out.limit(sample_size).collect()
        
        if show_embeddings:
            print(chunks_sample)
        else:
            # Show chunk data without embeddings to keep output manageable
            chunks_display = chunks_sample.select(
                "path", "page_num", "chunk_id", "char_start", "char_end", 
                "chunk_chars", "chunk_text", "embedding_dim"
            )
            print(chunks_display)
        
        # Show sample chunk text
        chunk_data = chunks_sample.to_pydict()
        if chunk_data and 'chunk_text' in chunk_data:
            logger.info(f"\n🔤 Sample Chunk Text:")
            for i, text in enumerate(chunk_data['chunk_text'][:min(3, sample_size)]):
                chunk_id = chunk_data['chunk_id'][i] if i < len(chunk_data['chunk_id']) else 'N/A'
                page_num = chunk_data['page_num'][i] if i < len(chunk_data['page_num']) else 'N/A'
                chars = len(text)
                preview = (text[:150] + "...") if len(text) > 150 else text
                logger.info(f"  Chunk {chunk_id} (Page {page_num}, {chars} chars): {preview}")
                
        # Show embedding info
        if chunk_data and 'embedding' in chunk_data and chunk_data['embedding']:
            embedding = chunk_data['embedding'][0] if chunk_data['embedding'] else None
            if embedding:
                embedding_preview = [round(x, 4) for x in embedding[:5]]  # First 5 dimensions
                logger.info(f"\n🔢 Sample Embedding (first 5 dimensions): {embedding_preview}")
                logger.info(f"   Full embedding dimension: {len(embedding)}")
                
    except Exception as e:
        logger.error(f"Error displaying chunk samples: {e}")
    
    logger.info("\n" + "=" * 60)


# ============================================================================
# CLI INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PDF Document Processing Pipeline with Daft",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input-dir ./pdfs --output-dir ./out --create-samples 5
  %(prog)s --embedding-model sentence-transformers/all-MiniLM-L6-v2
  %(prog)s --embedding-model hash --chunk-size 300 --chunk-overlap 50
  %(prog)s --partitions 8 --max-chars-per-page 50000
  %(prog)s --show-samples --sample-size 10
  %(prog)s --show-samples --verbose  # Show full sample data with embeddings
        """
    )
    
    parser.add_argument(
        "--input-dir", 
        default="./pdfs",
        help="Directory containing PDF files (default: ./pdfs)"
    )
    
    parser.add_argument(
        "--output-dir", 
        default="./out",
        help="Output directory for results (default: ./out)"
    )
    
    parser.add_argument(
        "--partitions", 
        type=int,
        help="Number of partitions for parallel processing (default: auto)"
    )
    
    parser.add_argument(
        "--chunk-size", 
        type=int, 
        default=500,
        help="Number of words per chunk (default: 500)"
    )
    
    parser.add_argument(
        "--chunk-overlap", 
        type=int, 
        default=50,
        help="Number of words to overlap between chunks (default: 50)"
    )
    
    parser.add_argument(
        "--max-chars-per-page", 
        type=int, 
        default=20000,
        help="Maximum characters per page (default: 20000)"
    )
    
    parser.add_argument(
        "--embedding-model", 
        default="auto",
        help="Embedding model: 'auto', 'hash', or SentenceTransformers model name (default: auto)"
    )
    
    parser.add_argument(
        "--create-samples", 
        type=int, 
        default=3,
        help="Number of sample PDFs to create if input dir is empty (default: 3)"
    )
    
    parser.add_argument(
        "--fail-on-error", 
        action="store_true",
        help="Stop pipeline on first parse error (default: continue)"
    )
    
    parser.add_argument(
        "--verbose", "-v", 
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--show-samples", 
        action="store_true",
        help="Display sample data from each output dataset"
    )
    
    parser.add_argument(
        "--sample-size", 
        type=int, 
        default=5,
        help="Number of sample rows to display (default: 5)"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    logger.info("=" * 60)
    logger.info("PDF Document Processing Pipeline with Daft")
    logger.info("=" * 60)
    
    # Print configuration
    logger.info("Configuration:")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")
    logger.info("")
    
    try:
        start_time = time.time()
        
        # Run the pipeline
        summary, (df_docs_out, df_pages_out, df_chunks_out) = build_pipeline(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            partitions=args.partitions,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            max_chars_per_page=args.max_chars_per_page,
            embedding_model=args.embedding_model,
            create_samples=args.create_samples,
            fail_on_error=args.fail_on_error,
        )
        
        elapsed = time.time() - start_time
        
        # Print summary
        logger.info("=" * 60)
        logger.info("PIPELINE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Processed {summary['total_docs']} documents")
        logger.info(f"Documents with errors: {summary['docs_with_errors']}")
        logger.info(f"Total pages: {summary['total_pages']}")
        logger.info(f"Total characters: {summary['total_chars']:,}")
        logger.info(f"Total chunks: {summary['total_chunks']}")
        logger.info(f"Embedding model: {summary['embedding_model']}")
        logger.info(f"Embedding dimension: {summary['embedding_dim']}")
        logger.info(f"Processing time: {elapsed:.2f} seconds")
        logger.info("")
        logger.info("Output files written to:")
        logger.info(f"  Documents: {args.output_dir}/docs_parquet/")
        logger.info(f"  Pages:     {args.output_dir}/pages_parquet/")
        logger.info(f"  Chunks:    {args.output_dir}/chunks_parquet/")
        logger.info("")
        
        # Display sample data if requested
        if args.show_samples:
            display_sample_data(
                df_docs_out, df_pages_out, df_chunks_out, 
                sample_size=args.sample_size,
                show_embeddings=args.verbose  # Show full embeddings only in verbose mode
            )
        
        logger.info("Pipeline completed successfully!")
        
        return 0
        
    except KeyboardInterrupt:
        logger.error("Pipeline interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
