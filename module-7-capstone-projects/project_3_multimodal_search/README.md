# Capstone Project 3: Multimodal Document Search Engine

Build a search engine that handles documents with text, images, tables, and diagrams.

## Project Overview

Create a multimodal search system that can:
- Process complex documents (PDFs with images, charts, tables)
- Extract and understand visual content
- Enable semantic search across all modalities
- Generate answers that reference both text and visual content

## Learning Objectives

By completing this project, you will demonstrate mastery of:
- Multimodal document processing
- Vision-language models integration
- Table extraction and understanding
- Cross-modal retrieval strategies

## Requirements

### Functional Requirements
1. **Document Ingestion**: Process PDFs, Word docs with mixed content
2. **Image Understanding**: Extract and describe images/charts
3. **Table Extraction**: Parse and index table data
4. **Multimodal Search**: Search across text, images, and tables
5. **Answer Generation**: Generate answers referencing visual content
6. **Citation**: Provide visual citations (page, figure numbers)

### Non-Functional Requirements
- Support documents up to 500 pages
- Process 100 pages in < 10 minutes
- Query response < 10 seconds
- Support PDF, DOCX, PPTX formats

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    MULTIMODAL SEARCH ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │                    DOCUMENT PROCESSING PIPELINE                     │ │
│  │                                                                     │ │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐        │ │
│  │  │  PDF     │   │  Image   │   │  Table   │   │  Text    │        │ │
│  │  │ Parsing  │──▶│ Extract  │──▶│ Extract  │──▶│ Extract  │        │ │
│  │  └──────────┘   └──────────┘   └──────────┘   └──────────┘        │ │
│  │                      │              │              │               │ │
│  │                      ▼              ▼              ▼               │ │
│  │               ┌──────────┐   ┌──────────┐   ┌──────────┐          │ │
│  │               │  Vision  │   │  Table   │   │  Text    │          │ │
│  │               │  Model   │   │ Parser   │   │ Chunker  │          │ │
│  │               └──────────┘   └──────────┘   └──────────┘          │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                              │              │              │            │
│                              ▼              ▼              ▼            │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │                      UNIFIED VECTOR INDEX                          │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │ │
│  │  │   Image     │  │   Table     │  │    Text     │                │ │
│  │  │ Embeddings  │  │ Embeddings  │  │ Embeddings  │                │ │
│  │  │ (CLIP/desc) │  │  (text)     │  │  (text)     │                │ │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                    │                                    │
│                                    ▼                                    │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │                    MULTIMODAL RAG GENERATION                       │ │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │ │
│  │  │   Query     │──│  Retrieve   │──│  Generate   │                │ │
│  │  │  Analysis   │  │  All Types  │  │ w/ Visuals  │                │ │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
project_3_multimodal_search/
├── README.md
├── requirements.txt
├── config.py
├── src/
│   ├── __init__.py
│   ├── processing/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py
│   │   ├── image_extractor.py
│   │   ├── table_extractor.py
│   │   └── text_processor.py
│   ├── understanding/
│   │   ├── __init__.py
│   │   ├── vision_model.py
│   │   ├── table_analyzer.py
│   │   └── layout_analyzer.py
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   └── multimodal_store.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── multimodal_retriever.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm.py
│   │   └── response_builder.py
│   └── api/
│       ├── __init__.py
│       └── routes.py
├── tests/
│   ├── test_processing.py
│   ├── test_understanding.py
│   └── test_retrieval.py
├── sample_docs/
│   └── README.md
├── Dockerfile
└── docker-compose.yml
```

## Implementation Guide

### Step 1: PDF Processing (src/processing/pdf_processor.py)

```python
import fitz  # PyMuPDF
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import io

@dataclass
class PageContent:
    """Content extracted from a single page."""
    page_num: int
    text: str
    images: List[dict]  # {image_bytes, bbox, description}
    tables: List[dict]  # {data, bbox, summary}

@dataclass
class DocumentContent:
    """Full document content."""
    file_path: str
    total_pages: int
    pages: List[PageContent]
    metadata: dict

class PDFProcessor:
    """Process PDF documents extracting all content types."""

    def __init__(self, dpi: int = 150):
        self.dpi = dpi

    def process_document(self, file_path: str) -> DocumentContent:
        """Process a PDF document."""
        doc = fitz.open(file_path)
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_content = self._process_page(page, page_num)
            pages.append(page_content)

        return DocumentContent(
            file_path=file_path,
            total_pages=len(doc),
            pages=pages,
            metadata={
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", "")
            }
        )

    def _process_page(self, page, page_num: int) -> PageContent:
        """Process a single page."""
        # Extract text
        text = page.get_text("text")

        # Extract images
        images = self._extract_images(page, page_num)

        # Extract tables (using text blocks heuristic)
        tables = self._extract_tables(page, page_num)

        return PageContent(
            page_num=page_num + 1,  # 1-indexed
            text=text,
            images=images,
            tables=tables
        )

    def _extract_images(self, page, page_num: int) -> List[dict]:
        """Extract images from page."""
        images = []
        image_list = page.get_images()

        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = page.parent.extract_image(xref)
            image_bytes = base_image["image"]

            # Get image position
            for img_rect in page.get_image_rects(xref):
                bbox = {
                    "x0": img_rect.x0,
                    "y0": img_rect.y0,
                    "x1": img_rect.x1,
                    "y1": img_rect.y1
                }
                break
            else:
                bbox = None

            images.append({
                "image_bytes": image_bytes,
                "bbox": bbox,
                "page_num": page_num + 1,
                "image_index": img_index,
                "format": base_image["ext"],
                "description": None  # Will be filled by vision model
            })

        return images

    def _extract_tables(self, page, page_num: int) -> List[dict]:
        """Extract tables using layout analysis."""
        # Use tabula or camelot for better table extraction
        # This is a simplified version
        tables = []

        # Find table-like structures using blocks
        blocks = page.get_text("dict")["blocks"]

        for block in blocks:
            if self._is_table_block(block):
                tables.append({
                    "data": self._parse_table_block(block),
                    "bbox": block.get("bbox"),
                    "page_num": page_num + 1,
                    "summary": None  # Will be filled by table analyzer
                })

        return tables

    def _is_table_block(self, block: dict) -> bool:
        """Detect if a block is likely a table."""
        # Simple heuristic: multiple lines with similar structure
        if "lines" not in block:
            return False
        lines = block["lines"]
        if len(lines) < 3:
            return False
        # Check for consistent column structure
        spans_per_line = [len(line.get("spans", [])) for line in lines]
        if len(set(spans_per_line)) <= 2 and max(spans_per_line) > 2:
            return True
        return False

    def _parse_table_block(self, block: dict) -> List[List[str]]:
        """Parse a table block into rows and columns."""
        rows = []
        for line in block.get("lines", []):
            row = []
            for span in line.get("spans", []):
                row.append(span.get("text", ""))
            if row:
                rows.append(row)
        return rows
```

### Step 2: Image Understanding (src/understanding/vision_model.py)

```python
import base64
from openai import OpenAI
from typing import List, Optional

class VisionModel:
    """Use vision-language models to understand images."""

    def __init__(self, model: str = "gpt-4o"):
        self.client = OpenAI()
        self.model = model

    def describe_image(self, image_bytes: bytes, context: str = "") -> str:
        """Generate a description of an image."""
        base64_image = base64.b64encode(image_bytes).decode('utf-8')

        prompt = "Describe this image in detail. "
        if context:
            prompt += f"This image appears in a document about: {context}. "
        prompt += "Include any text, data, charts, or diagrams you see."

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=500
        )

        return response.choices[0].message.content

    def analyze_chart(self, image_bytes: bytes) -> dict:
        """Analyze a chart or graph image."""
        base64_image = base64.b64encode(image_bytes).decode('utf-8')

        prompt = """Analyze this chart/graph and extract:
1. Chart type (bar, line, pie, etc.)
2. Title (if visible)
3. Axes labels and ranges
4. Key data points or trends
5. Main takeaway

Format as JSON."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=500
        )

        return response.choices[0].message.content

    def answer_about_image(self, image_bytes: bytes, question: str) -> str:
        """Answer a specific question about an image."""
        base64_image = base64.b64encode(image_bytes).decode('utf-8')

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=500
        )

        return response.choices[0].message.content
```

### Step 3: Table Analysis (src/understanding/table_analyzer.py)

```python
import pandas as pd
from typing import List, Optional
from langchain_openai import ChatOpenAI

class TableAnalyzer:
    """Analyze and summarize tables."""

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)

    def analyze_table(self, table_data: List[List[str]]) -> dict:
        """Analyze a table and generate summary."""
        # Convert to dataframe for easier analysis
        if not table_data or len(table_data) < 2:
            return {"summary": "Empty or minimal table", "columns": [], "stats": {}}

        try:
            df = pd.DataFrame(table_data[1:], columns=table_data[0])
        except:
            df = pd.DataFrame(table_data)

        # Generate summary using LLM
        table_str = df.to_string()
        prompt = f"""Analyze this table and provide:
1. What the table shows (1-2 sentences)
2. Key columns and their meaning
3. Notable values or patterns
4. Questions this table could answer

Table:
{table_str[:2000]}  # Truncate if too long
"""
        response = self.llm.invoke(prompt)

        return {
            "summary": response.content,
            "columns": list(df.columns),
            "row_count": len(df),
            "column_count": len(df.columns),
            "table_markdown": df.to_markdown()
        }

    def query_table(self, table_data: List[List[str]], question: str) -> str:
        """Answer a question about a table."""
        try:
            df = pd.DataFrame(table_data[1:], columns=table_data[0])
        except:
            df = pd.DataFrame(table_data)

        table_str = df.to_markdown()
        prompt = f"""Answer this question based on the table:

Question: {question}

Table:
{table_str}

Provide a specific answer with relevant numbers from the table."""

        response = self.llm.invoke(prompt)
        return response.content
```

### Step 4: Multimodal Indexing (src/indexing/multimodal_store.py)

```python
from typing import List, Dict, Optional
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dataclasses import dataclass

@dataclass
class MultimodalChunk:
    """A chunk that can be text, image, or table."""
    content_type: str  # "text", "image", "table"
    text_content: str  # Searchable text (description for images)
    raw_content: any   # Original content (bytes for image, data for table)
    metadata: dict     # Page num, position, etc.

class MultimodalStore:
    """Store and retrieve multimodal content."""

    def __init__(self, persist_dir: str = "./multimodal_index"):
        self.embeddings = OpenAIEmbeddings()
        self.persist_dir = persist_dir
        self.vectorstore = None
        self.raw_content = {}  # Store original images/tables by ID

    def index_document(self, doc_content, image_descriptions: dict, table_analyses: dict):
        """Index all content from a document."""
        chunks = []

        for page in doc_content.pages:
            # Index text
            if page.text.strip():
                chunks.append(MultimodalChunk(
                    content_type="text",
                    text_content=page.text,
                    raw_content=page.text,
                    metadata={
                        "page_num": page.page_num,
                        "file_path": doc_content.file_path,
                        "content_type": "text"
                    }
                ))

            # Index images with descriptions
            for img in page.images:
                img_id = f"{page.page_num}_{img['image_index']}"
                description = image_descriptions.get(img_id, "Image")

                self.raw_content[f"img_{img_id}"] = img['image_bytes']

                chunks.append(MultimodalChunk(
                    content_type="image",
                    text_content=f"[IMAGE] {description}",
                    raw_content=img_id,
                    metadata={
                        "page_num": page.page_num,
                        "file_path": doc_content.file_path,
                        "content_type": "image",
                        "image_id": img_id,
                        "bbox": img.get('bbox')
                    }
                ))

            # Index tables with analyses
            for i, table in enumerate(page.tables):
                table_id = f"{page.page_num}_{i}"
                analysis = table_analyses.get(table_id, {})

                self.raw_content[f"table_{table_id}"] = table['data']

                searchable_text = f"[TABLE] {analysis.get('summary', '')} "
                searchable_text += f"Columns: {', '.join(analysis.get('columns', []))}"

                chunks.append(MultimodalChunk(
                    content_type="table",
                    text_content=searchable_text,
                    raw_content=table_id,
                    metadata={
                        "page_num": page.page_num,
                        "file_path": doc_content.file_path,
                        "content_type": "table",
                        "table_id": table_id,
                        "columns": analysis.get('columns', []),
                        "markdown": analysis.get('table_markdown', '')
                    }
                ))

        # Create vector store
        self.vectorstore = Chroma.from_texts(
            texts=[c.text_content for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embedding=self.embeddings,
            persist_directory=self.persist_dir
        )

    def search(self, query: str, k: int = 10, content_types: List[str] = None) -> List[Dict]:
        """Search across all modalities."""
        results = self.vectorstore.similarity_search_with_score(query, k=k*2)

        # Filter by content type if specified
        if content_types:
            results = [(doc, score) for doc, score in results
                      if doc.metadata.get('content_type') in content_types]

        # Enhance results with raw content
        enhanced_results = []
        for doc, score in results[:k]:
            result = {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            }

            # Add raw content if available
            content_type = doc.metadata.get('content_type')
            if content_type == 'image':
                img_id = doc.metadata.get('image_id')
                result['raw_image'] = self.raw_content.get(f"img_{img_id}")
            elif content_type == 'table':
                table_id = doc.metadata.get('table_id')
                result['raw_table'] = self.raw_content.get(f"table_{table_id}")

            enhanced_results.append(result)

        return enhanced_results
```

### Step 5: Multimodal Response Generation (src/generation/response_builder.py)

```python
from typing import List, Dict
from openai import OpenAI
import base64

class MultimodalResponseBuilder:
    """Build responses that reference text, images, and tables."""

    def __init__(self, model: str = "gpt-4o"):
        self.client = OpenAI()
        self.model = model

    def generate_response(self, query: str, results: List[Dict]) -> Dict:
        """Generate a response incorporating all content types."""
        # Separate results by type
        text_results = [r for r in results if r['metadata'].get('content_type') == 'text']
        image_results = [r for r in results if r['metadata'].get('content_type') == 'image']
        table_results = [r for r in results if r['metadata'].get('content_type') == 'table']

        # Build context
        context_parts = []

        # Add text context
        for r in text_results[:5]:
            context_parts.append(f"[Text from page {r['metadata']['page_num']}]\n{r['text']}")

        # Add table context
        for r in table_results[:3]:
            markdown = r['metadata'].get('markdown', '')
            context_parts.append(f"[Table from page {r['metadata']['page_num']}]\n{markdown}")

        # Add image descriptions
        for r in image_results[:3]:
            context_parts.append(f"[Image from page {r['metadata']['page_num']}]\n{r['text']}")

        context = "\n\n---\n\n".join(context_parts)

        # Build messages for multimodal model
        messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant answering questions about documents.
Use the provided context including text, tables, and image descriptions.
Always cite the page number when referencing information.
If information comes from a table, describe the relevant data.
If information comes from an image/figure, reference it clearly."""
            }
        ]

        # Add user message with context
        user_content = [
            {
                "type": "text",
                "text": f"Context from document:\n{context}\n\nQuestion: {query}"
            }
        ]

        # Add actual images if available (limit to 3)
        for r in image_results[:3]:
            if r.get('raw_image'):
                base64_img = base64.b64encode(r['raw_image']).decode('utf-8')
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_img}",
                        "detail": "low"
                    }
                })

        messages.append({"role": "user", "content": user_content})

        # Generate response
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1000
        )

        # Build response with citations
        answer = response.choices[0].message.content

        # Collect citations
        citations = []
        for r in results:
            citations.append({
                "type": r['metadata'].get('content_type'),
                "page": r['metadata'].get('page_num'),
                "file": r['metadata'].get('file_path')
            })

        return {
            "answer": answer,
            "citations": citations,
            "images_used": len([r for r in image_results if r.get('raw_image')]),
            "tables_used": len(table_results)
        }
```

### Step 6: API Layer (src/api/routes.py)

```python
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import tempfile
import os

app = FastAPI(title="Multimodal Document Search")

class SearchRequest(BaseModel):
    query: str
    content_types: Optional[List[str]] = None  # ["text", "image", "table"]
    k: int = 10

class SearchResult(BaseModel):
    answer: str
    citations: List[dict]
    images_used: int
    tables_used: int

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document."""
    from src.processing.pdf_processor import PDFProcessor
    from src.understanding.vision_model import VisionModel
    from src.understanding.table_analyzer import TableAnalyzer
    from src.indexing.multimodal_store import MultimodalStore

    # Save uploaded file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Process document
        processor = PDFProcessor()
        doc_content = processor.process_document(tmp_path)

        # Analyze images
        vision_model = VisionModel()
        image_descriptions = {}
        for page in doc_content.pages:
            for img in page.images:
                img_id = f"{page.page_num}_{img['image_index']}"
                description = vision_model.describe_image(
                    img['image_bytes'],
                    context=doc_content.metadata.get('title', '')
                )
                image_descriptions[img_id] = description

        # Analyze tables
        table_analyzer = TableAnalyzer()
        table_analyses = {}
        for page in doc_content.pages:
            for i, table in enumerate(page.tables):
                table_id = f"{page.page_num}_{i}"
                analysis = table_analyzer.analyze_table(table['data'])
                table_analyses[table_id] = analysis

        # Index everything
        store = MultimodalStore()
        store.index_document(doc_content, image_descriptions, table_analyses)

        return {
            "status": "success",
            "file_name": file.filename,
            "pages": doc_content.total_pages,
            "images_found": sum(len(p.images) for p in doc_content.pages),
            "tables_found": sum(len(p.tables) for p in doc_content.pages)
        }

    finally:
        os.unlink(tmp_path)

@app.post("/search", response_model=SearchResult)
async def search(request: SearchRequest):
    """Search the document."""
    from src.indexing.multimodal_store import MultimodalStore
    from src.generation.response_builder import MultimodalResponseBuilder

    store = MultimodalStore()
    results = store.search(
        request.query,
        k=request.k,
        content_types=request.content_types
    )

    builder = MultimodalResponseBuilder()
    response = builder.generate_response(request.query, results)

    return SearchResult(**response)

@app.get("/health")
async def health():
    return {"status": "healthy"}
```

## Evaluation Criteria

### Document Processing (25%)
- Accurate text extraction
- Image detection and extraction
- Table structure preservation
- Handling of complex layouts

### Multimodal Understanding (25%)
- Quality of image descriptions
- Table analysis accuracy
- Cross-modal relationships
- Context awareness

### Search Quality (25%)
- Relevant retrieval across types
- Proper content type filtering
- Score-based ranking
- Cross-modal search

### Response Generation (25%)
- Accurate answers
- Proper citations
- Visual content integration
- Natural language quality

## Submission Requirements

1. **Source Code**: Complete implementation
2. **Demo**: Process 3 different document types (report, presentation, research paper)
3. **Evaluation**: Show search results for queries requiring each modality
4. **Documentation**: Processing pipeline documentation

## Bonus Challenges

1. **OCR Integration**: Handle scanned documents
2. **Diagram Understanding**: Special handling for flowcharts, architecture diagrams
3. **Cross-Document Search**: Search across multiple documents
4. **Interactive Visualization**: UI showing search results with visual highlights

## Sample Documents for Testing

Include documents with:
- Financial reports (charts, tables, text)
- Technical documentation (diagrams, code snippets)
- Research papers (figures, equations, tables)
- Presentations (slides with mixed content)

## Resources

- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)
- [OpenAI Vision API](https://platform.openai.com/docs/guides/vision)
- [Unstructured.io](https://unstructured.io/) - Document processing
- [Camelot](https://camelot-py.readthedocs.io/) - Table extraction
