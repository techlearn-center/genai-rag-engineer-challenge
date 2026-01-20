"""
Module 6.3: Multimodal RAG - Images, PDFs, and Audio
====================================================

This module covers building RAG systems that handle multiple content types:
images, PDFs with complex layouts, tables, charts, and audio transcripts.

Learning Objectives:
- Process PDFs with tables and images
- Build image-aware RAG with vision models
- Handle audio transcription in RAG pipelines
- Combine multiple modalities effectively

Prerequisites:
- Basic RAG pipeline (Module 1)
- pip install pymupdf pdf2image pytesseract pillow openai whisper unstructured
"""

from typing import List, Dict, Optional, Any, Union
from dataclasses import dataclass
from pathlib import Path
import base64
import io

# =============================================================================
# PART 1: THE MULTIMODAL CHALLENGE
# =============================================================================

"""
MULTIMODAL RAG: BEYOND TEXT
===========================

Real-world documents contain more than just text:
- PDFs with tables, charts, images
- Presentations with diagrams
- Technical manuals with schematics
- Meeting recordings and videos

┌─────────────────────────────────────────────────────────────────────────────┐
│                    MULTIMODAL RAG ARCHITECTURE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│   │   PDFs      │  │   Images    │  │   Audio     │  │   Video     │       │
│   │   Tables    │  │   Charts    │  │  Recordings │  │  Frames     │       │
│   └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘       │
│          │                │                │                │               │
│          ▼                ▼                ▼                ▼               │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │                 CONTENT EXTRACTION                               │       │
│   │  • PyMuPDF/Unstructured for PDFs                                │       │
│   │  • OCR for scanned documents                                    │       │
│   │  • Whisper for audio transcription                              │       │
│   │  • GPT-4V/Gemini for image understanding                        │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│          │                                                                   │
│          ▼                                                                   │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │              UNIFIED TEXT + METADATA                             │       │
│   │  Text chunks with:                                               │       │
│   │  • source_type: "pdf_text", "table", "image_caption", "audio"   │       │
│   │  • page_number, timestamp, image_path                           │       │
│   │  • Original content reference                                   │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│          │                                                                   │
│          ▼                                                                   │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │              VECTOR STORE + RETRIEVAL                            │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│          │                                                                   │
│          ▼                                                                   │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │              MULTIMODAL LLM (GPT-4V, Gemini, Claude)            │       │
│   │  • Can see images directly                                      │       │
│   │  • Understands tables                                           │       │
│   │  • Processes all context types                                  │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 2: PDF PROCESSING WITH TABLES AND IMAGES
# =============================================================================

def pdf_processing():
    """
    Extract text, tables, and images from PDFs.
    """

    print("PDF PROCESSING WITH TABLES AND IMAGES")
    print("=" * 60)

    pdf_code = """
import fitz  # PyMuPDF
from PIL import Image
import io
from typing import List, Dict
from dataclasses import dataclass

@dataclass
class PDFElement:
    \"\"\"Represents an extracted element from a PDF.\"\"\"
    content: str
    element_type: str  # "text", "table", "image"
    page_number: int
    bbox: tuple = None  # Bounding box (x0, y0, x1, y1)
    image_path: str = None  # For images
    metadata: dict = None

class AdvancedPDFLoader:
    \"\"\"
    Extract text, tables, and images from PDFs.
    \"\"\"

    def __init__(self, extract_images: bool = True, extract_tables: bool = True):
        self.extract_images = extract_images
        self.extract_tables = extract_tables

    def load(self, pdf_path: str) -> List[PDFElement]:
        \"\"\"Load and extract all elements from PDF.\"\"\"
        elements = []
        doc = fitz.open(pdf_path)

        for page_num, page in enumerate(doc):
            # Extract text blocks
            text_blocks = self._extract_text_blocks(page, page_num)
            elements.extend(text_blocks)

            # Extract tables
            if self.extract_tables:
                tables = self._extract_tables(page, page_num)
                elements.extend(tables)

            # Extract images
            if self.extract_images:
                images = self._extract_images(page, page_num, pdf_path)
                elements.extend(images)

        doc.close()
        return elements

    def _extract_text_blocks(self, page, page_num: int) -> List[PDFElement]:
        \"\"\"Extract text blocks from a page.\"\"\"
        blocks = page.get_text("blocks")
        elements = []

        for block in blocks:
            if block[6] == 0:  # Text block (not image)
                text = block[4].strip()
                if text:
                    elements.append(PDFElement(
                        content=text,
                        element_type="text",
                        page_number=page_num + 1,
                        bbox=block[:4]
                    ))

        return elements

    def _extract_tables(self, page, page_num: int) -> List[PDFElement]:
        \"\"\"Extract tables using pymupdf's table detection.\"\"\"
        elements = []

        try:
            # PyMuPDF 1.23+ has table extraction
            tables = page.find_tables()

            for table in tables:
                # Convert table to markdown format
                markdown = self._table_to_markdown(table)
                elements.append(PDFElement(
                    content=markdown,
                    element_type="table",
                    page_number=page_num + 1,
                    bbox=table.bbox,
                    metadata={"rows": len(table.cells), "cols": len(table.cells[0]) if table.cells else 0}
                ))
        except Exception as e:
            print(f"Table extraction error on page {page_num}: {e}")

        return elements

    def _table_to_markdown(self, table) -> str:
        \"\"\"Convert table to markdown format.\"\"\"
        rows = []
        for row in table.extract():
            cells = [str(cell) if cell else "" for cell in row]
            rows.append("| " + " | ".join(cells) + " |")

        if len(rows) > 1:
            # Add header separator
            header_sep = "| " + " | ".join(["---"] * len(rows[0].split("|")[1:-1])) + " |"
            rows.insert(1, header_sep)

        return "\\n".join(rows)

    def _extract_images(self, page, page_num: int, pdf_path: str) -> List[PDFElement]:
        \"\"\"Extract images from a page.\"\"\"
        elements = []
        image_list = page.get_images()

        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                base_image = page.parent.extract_image(xref)
                image_bytes = base_image["image"]

                # Save image
                image_path = f"{pdf_path}_page{page_num + 1}_img{img_index}.png"
                with open(image_path, "wb") as f:
                    f.write(image_bytes)

                elements.append(PDFElement(
                    content=f"[Image: {image_path}]",
                    element_type="image",
                    page_number=page_num + 1,
                    image_path=image_path,
                    metadata={"width": base_image.get("width"), "height": base_image.get("height")}
                ))
            except Exception as e:
                print(f"Image extraction error: {e}")

        return elements


# Using Unstructured for better parsing
from unstructured.partition.pdf import partition_pdf

def load_pdf_with_unstructured(pdf_path: str) -> List[Dict]:
    \"\"\"
    Use Unstructured library for sophisticated PDF parsing.
    Better at handling complex layouts, tables, and figures.
    \"\"\"
    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",  # Use vision model for complex layouts
        infer_table_structure=True,
        extract_images_in_pdf=True,
    )

    parsed = []
    for element in elements:
        parsed.append({
            "content": str(element),
            "type": type(element).__name__,
            "metadata": element.metadata.to_dict() if hasattr(element, 'metadata') else {}
        })

    return parsed


# Usage
loader = AdvancedPDFLoader(extract_images=True, extract_tables=True)
elements = loader.load("document.pdf")

for elem in elements:
    print(f"[{elem.element_type}] Page {elem.page_number}: {elem.content[:100]}...")
"""

    print(pdf_code)


# =============================================================================
# PART 3: IMAGE UNDERSTANDING WITH VISION MODELS
# =============================================================================

def vision_model_integration():
    """
    Use vision models to understand images in RAG.
    """

    print("\nIMAGE UNDERSTANDING WITH VISION MODELS")
    print("=" * 60)

    vision_code = """
import base64
from openai import OpenAI
from pathlib import Path

class VisionImageProcessor:
    \"\"\"
    Process images using GPT-4 Vision or similar models.

    Two approaches:
    1. Generate text descriptions (for vector search)
    2. Pass images directly to multimodal LLM (for Q&A)
    \"\"\"

    def __init__(self, model: str = "gpt-4o"):
        self.client = OpenAI()
        self.model = model

    def encode_image(self, image_path: str) -> str:
        \"\"\"Encode image to base64 for API.\"\"\"
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def describe_image(self, image_path: str, context: str = "") -> str:
        \"\"\"
        Generate detailed text description of an image.
        This description can be embedded for semantic search.
        \"\"\"
        base64_image = self.encode_image(image_path)

        prompt = \"\"\"Describe this image in detail. Include:
1. What type of image it is (chart, diagram, photo, screenshot, etc.)
2. All text visible in the image
3. Key data points if it's a chart/graph
4. Relationships shown if it's a diagram
5. Any important visual elements

Be thorough as this description will be used for search.\"\"\"

        if context:
            prompt += f"\\n\\nContext from surrounding document: {context}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=1000
        )

        return response.choices[0].message.content

    def answer_with_image(self, question: str, image_paths: List[str], context: str = "") -> str:
        \"\"\"
        Answer a question using images directly.
        Pass images to multimodal LLM along with the question.
        \"\"\"
        content = [{"type": "text", "text": f\"\"\"
Answer the following question using the provided images and context.

Context: {context}

Question: {question}

Analyze the images carefully and provide a detailed answer.
\"\"\"}]

        # Add images
        for path in image_paths:
            base64_image = self.encode_image(path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64_image}"}
            })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=1500
        )

        return response.choices[0].message.content

    def extract_chart_data(self, image_path: str) -> dict:
        \"\"\"Extract structured data from charts/graphs.\"\"\"
        base64_image = self.encode_image(image_path)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": \"\"\"Analyze this chart/graph and extract the data.
Return a JSON object with:
{
  "chart_type": "bar/line/pie/scatter/etc",
  "title": "chart title if visible",
  "x_axis": "x-axis label",
  "y_axis": "y-axis label",
  "data_points": [{"label": "...", "value": ...}, ...],
  "key_insights": ["insight 1", "insight 2"]
}

If you can't determine exact values, provide best estimates.\"\"\"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            max_tokens=1000
        )

        import json
        try:
            return json.loads(response.choices[0].message.content)
        except:
            return {"raw_response": response.choices[0].message.content}


# Usage
processor = VisionImageProcessor()

# Generate searchable description
description = processor.describe_image(
    "quarterly_sales_chart.png",
    context="This is from the Q3 2024 financial report"
)
# "This is a bar chart showing quarterly sales for 2024. The x-axis shows
#  Q1 through Q4, with Q3 highlighted. Y-axis shows revenue in millions.
#  Q1: $45M, Q2: $52M, Q3: $61M (current quarter), Q4: projected at $58M..."

# Extract structured data from chart
chart_data = processor.extract_chart_data("quarterly_sales_chart.png")
# {"chart_type": "bar", "title": "Quarterly Sales 2024",
#  "data_points": [{"label": "Q1", "value": 45}, ...]}

# Answer question with images
answer = processor.answer_with_image(
    question="What was the sales trend in 2024?",
    image_paths=["quarterly_sales_chart.png", "sales_breakdown.png"],
    context="From Q3 2024 earnings report"
)
"""

    print(vision_code)


# =============================================================================
# PART 4: AUDIO TRANSCRIPTION
# =============================================================================

def audio_processing():
    """
    Transcribe and process audio for RAG.
    """

    print("\nAUDIO TRANSCRIPTION FOR RAG")
    print("=" * 60)

    audio_code = """
from openai import OpenAI
import whisper
from pydub import AudioSegment
from typing import List, Dict
from dataclasses import dataclass

@dataclass
class TranscriptSegment:
    \"\"\"A segment of transcribed audio.\"\"\"
    text: str
    start_time: float
    end_time: float
    speaker: str = None

class AudioProcessor:
    \"\"\"
    Transcribe audio files for RAG.

    Options:
    1. OpenAI Whisper API (cloud, best quality)
    2. Local Whisper model (privacy, free)
    \"\"\"

    def __init__(self, use_local: bool = False, model_size: str = "base"):
        self.use_local = use_local
        if use_local:
            self.model = whisper.load_model(model_size)
        else:
            self.client = OpenAI()

    def transcribe(self, audio_path: str) -> List[TranscriptSegment]:
        \"\"\"Transcribe audio file with timestamps.\"\"\"
        if self.use_local:
            return self._transcribe_local(audio_path)
        else:
            return self._transcribe_api(audio_path)

    def _transcribe_api(self, audio_path: str) -> List[TranscriptSegment]:
        \"\"\"Use OpenAI Whisper API.\"\"\"
        with open(audio_path, "rb") as audio_file:
            # Get detailed transcription with timestamps
            response = self.client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="verbose_json",
                timestamp_granularities=["segment"]
            )

        segments = []
        for seg in response.segments:
            segments.append(TranscriptSegment(
                text=seg["text"],
                start_time=seg["start"],
                end_time=seg["end"]
            ))

        return segments

    def _transcribe_local(self, audio_path: str) -> List[TranscriptSegment]:
        \"\"\"Use local Whisper model.\"\"\"
        result = self.model.transcribe(audio_path)

        segments = []
        for seg in result["segments"]:
            segments.append(TranscriptSegment(
                text=seg["text"],
                start_time=seg["start"],
                end_time=seg["end"]
            ))

        return segments

    def chunk_transcript(
        self,
        segments: List[TranscriptSegment],
        chunk_duration: float = 60.0,  # seconds
        overlap: float = 5.0
    ) -> List[Dict]:
        \"\"\"
        Chunk transcript by time for better retrieval.
        Each chunk includes timestamp metadata.
        \"\"\"
        chunks = []
        current_chunk = []
        chunk_start = 0

        for seg in segments:
            current_chunk.append(seg)

            # Check if chunk duration exceeded
            chunk_end = seg.end_time
            if chunk_end - chunk_start >= chunk_duration:
                # Create chunk
                chunk_text = " ".join([s.text for s in current_chunk])
                chunks.append({
                    "text": chunk_text,
                    "start_time": chunk_start,
                    "end_time": chunk_end,
                    "start_formatted": self._format_time(chunk_start),
                    "end_formatted": self._format_time(chunk_end)
                })

                # Start new chunk with overlap
                overlap_segments = [s for s in current_chunk if s.end_time > chunk_end - overlap]
                current_chunk = overlap_segments
                chunk_start = overlap_segments[0].start_time if overlap_segments else chunk_end

        # Add remaining
        if current_chunk:
            chunk_text = " ".join([s.text for s in current_chunk])
            chunks.append({
                "text": chunk_text,
                "start_time": chunk_start,
                "end_time": current_chunk[-1].end_time,
                "start_formatted": self._format_time(chunk_start),
                "end_formatted": self._format_time(current_chunk[-1].end_time)
            })

        return chunks

    def _format_time(self, seconds: float) -> str:
        \"\"\"Format seconds as HH:MM:SS.\"\"\"
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class MeetingRAG:
    \"\"\"
    RAG system specifically for meeting recordings.
    \"\"\"

    def __init__(self, vectorstore, llm):
        self.audio_processor = AudioProcessor()
        self.vectorstore = vectorstore
        self.llm = llm

    def ingest_meeting(self, audio_path: str, meeting_metadata: dict = None):
        \"\"\"Process and ingest a meeting recording.\"\"\"
        # Transcribe
        segments = self.audio_processor.transcribe(audio_path)
        print(f"Transcribed {len(segments)} segments")

        # Chunk
        chunks = self.audio_processor.chunk_transcript(segments)
        print(f"Created {len(chunks)} chunks")

        # Add to vector store with metadata
        texts = []
        metadatas = []

        for chunk in chunks:
            texts.append(chunk["text"])
            metadatas.append({
                "source": audio_path,
                "type": "meeting_transcript",
                "start_time": chunk["start_formatted"],
                "end_time": chunk["end_formatted"],
                **(meeting_metadata or {})
            })

        self.vectorstore.add_texts(texts, metadatas=metadatas)
        return len(chunks)

    def query_meeting(self, question: str, k: int = 5) -> dict:
        \"\"\"Query meeting content with timestamps.\"\"\"
        docs = self.vectorstore.similarity_search(question, k=k)

        # Build context with timestamps
        context_parts = []
        for doc in docs:
            time_ref = f"[{doc.metadata.get('start_time', 'N/A')} - {doc.metadata.get('end_time', 'N/A')}]"
            context_parts.append(f"{time_ref}\\n{doc.page_content}")

        context = "\\n\\n".join(context_parts)

        # Generate answer
        prompt = f\"\"\"Based on the meeting transcript excerpts below, answer the question.
Include timestamps when referencing specific parts of the meeting.

Transcript excerpts:
{context}

Question: {question}

Answer:\"\"\"

        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "sources": [
                {
                    "text": doc.page_content[:200] + "...",
                    "timestamp": doc.metadata.get("start_time")
                }
                for doc in docs
            ]
        }


# Usage
meeting_rag = MeetingRAG(vectorstore, llm)

# Ingest meeting
meeting_rag.ingest_meeting(
    "team_standup_2024_01_15.mp3",
    meeting_metadata={"meeting_type": "standup", "date": "2024-01-15"}
)

# Query
result = meeting_rag.query_meeting("What blockers were mentioned?")
print(result["answer"])
# "At 00:05:23, John mentioned being blocked on the API integration..."
"""

    print(audio_code)


# =============================================================================
# PART 5: COMPLETE MULTIMODAL RAG
# =============================================================================

def complete_multimodal_rag():
    """
    Complete multimodal RAG system.
    """

    print("\nCOMPLETE MULTIMODAL RAG SYSTEM")
    print("=" * 60)

    complete_code = """
from typing import List, Dict, Union
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import os

class MultimodalRAG:
    \"\"\"
    RAG system that handles text, PDFs, images, and audio.
    \"\"\"

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = Chroma(
            embedding_function=self.embeddings,
            collection_name="multimodal_docs"
        )

        # Processors
        self.pdf_loader = AdvancedPDFLoader()
        self.vision_processor = VisionImageProcessor()
        self.audio_processor = AudioProcessor()

        # Store image paths for retrieval
        self.image_store = {}  # doc_id -> image_path

    def ingest(self, file_path: str, metadata: dict = None) -> int:
        \"\"\"
        Ingest any supported file type.
        \"\"\"
        extension = Path(file_path).suffix.lower()
        metadata = metadata or {}
        metadata["source_file"] = file_path

        if extension == ".pdf":
            return self._ingest_pdf(file_path, metadata)
        elif extension in [".png", ".jpg", ".jpeg", ".gif", ".webp"]:
            return self._ingest_image(file_path, metadata)
        elif extension in [".mp3", ".wav", ".m4a", ".mp4"]:
            return self._ingest_audio(file_path, metadata)
        elif extension in [".txt", ".md"]:
            return self._ingest_text(file_path, metadata)
        else:
            raise ValueError(f"Unsupported file type: {extension}")

    def _ingest_pdf(self, pdf_path: str, metadata: dict) -> int:
        \"\"\"Ingest PDF with text, tables, and images.\"\"\"
        elements = self.pdf_loader.load(pdf_path)
        texts = []
        metadatas = []

        for elem in elements:
            if elem.element_type == "image":
                # Generate description for images
                description = self.vision_processor.describe_image(elem.image_path)
                texts.append(f"[Image Description]\\n{description}")

                # Store image path for later retrieval
                doc_id = f"img_{len(self.image_store)}"
                self.image_store[doc_id] = elem.image_path

                metadatas.append({
                    **metadata,
                    "type": "image",
                    "page": elem.page_number,
                    "image_id": doc_id
                })
            else:
                texts.append(elem.content)
                metadatas.append({
                    **metadata,
                    "type": elem.element_type,
                    "page": elem.page_number
                })

        self.vectorstore.add_texts(texts, metadatas=metadatas)
        return len(texts)

    def _ingest_image(self, image_path: str, metadata: dict) -> int:
        \"\"\"Ingest standalone image.\"\"\"
        description = self.vision_processor.describe_image(image_path)

        doc_id = f"img_{len(self.image_store)}"
        self.image_store[doc_id] = image_path

        self.vectorstore.add_texts(
            [f"[Image Description]\\n{description}"],
            metadatas=[{**metadata, "type": "image", "image_id": doc_id}]
        )
        return 1

    def _ingest_audio(self, audio_path: str, metadata: dict) -> int:
        \"\"\"Ingest audio file.\"\"\"
        segments = self.audio_processor.transcribe(audio_path)
        chunks = self.audio_processor.chunk_transcript(segments)

        texts = []
        metadatas = []

        for chunk in chunks:
            texts.append(chunk["text"])
            metadatas.append({
                **metadata,
                "type": "audio_transcript",
                "start_time": chunk["start_formatted"],
                "end_time": chunk["end_formatted"]
            })

        self.vectorstore.add_texts(texts, metadatas=metadatas)
        return len(chunks)

    def _ingest_text(self, text_path: str, metadata: dict) -> int:
        \"\"\"Ingest plain text file.\"\"\"
        with open(text_path, 'r') as f:
            content = f.read()

        # Simple chunking
        chunk_size = 1000
        chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]

        metadatas = [{**metadata, "type": "text", "chunk": i} for i in range(len(chunks))]
        self.vectorstore.add_texts(chunks, metadatas=metadatas)
        return len(chunks)

    def query(self, question: str, k: int = 5, include_images: bool = True) -> dict:
        \"\"\"
        Query the multimodal knowledge base.
        \"\"\"
        # Retrieve relevant documents
        docs = self.vectorstore.similarity_search(question, k=k)

        # Separate text context and images
        text_context = []
        image_paths = []

        for doc in docs:
            if doc.metadata.get("type") == "image" and include_images:
                image_id = doc.metadata.get("image_id")
                if image_id in self.image_store:
                    image_paths.append(self.image_store[image_id])
                text_context.append(doc.page_content)
            else:
                source_info = ""
                if doc.metadata.get("type") == "audio_transcript":
                    source_info = f"[Audio {doc.metadata.get('start_time')}]"
                elif doc.metadata.get("page"):
                    source_info = f"[Page {doc.metadata.get('page')}]"

                text_context.append(f"{source_info}\\n{doc.page_content}")

        # Generate answer
        if image_paths and include_images:
            # Use vision model with images
            answer = self.vision_processor.answer_with_image(
                question=question,
                image_paths=image_paths[:3],  # Limit images
                context="\\n\\n".join(text_context)
            )
        else:
            # Text-only answer
            prompt = f\"\"\"Answer the question based on the following context.

Context:
{"\\n\\n".join(text_context)}

Question: {question}

Answer:\"\"\"
            response = self.llm.invoke(prompt)
            answer = response.content

        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content[:200],
                    "type": doc.metadata.get("type"),
                    "source": doc.metadata.get("source_file")
                }
                for doc in docs
            ],
            "images_used": len(image_paths)
        }


# Usage
rag = MultimodalRAG()

# Ingest various content
rag.ingest("quarterly_report.pdf", {"category": "finance"})
rag.ingest("architecture_diagram.png", {"category": "technical"})
rag.ingest("team_meeting.mp3", {"category": "meeting"})

# Query across all content types
result = rag.query("What were the Q3 sales figures and were there any concerns raised in the meeting?")
print(result["answer"])
"""

    print(complete_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.3: MULTIMODAL RAG - IMAGES, PDFS, AND AUDIO")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: PDF Processing")
    print("=" * 70)
    pdf_processing()

    print("\n" + "=" * 70)
    print("PART 2: Vision Model Integration")
    print("=" * 70)
    vision_model_integration()

    print("\n" + "=" * 70)
    print("PART 3: Audio Processing")
    print("=" * 70)
    audio_processing()

    print("\n" + "=" * 70)
    print("PART 4: Complete Multimodal RAG")
    print("=" * 70)
    complete_multimodal_rag()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. PDF PROCESSING:
       - PyMuPDF for text and basic extraction
       - Unstructured for complex layouts
       - Extract tables as markdown for LLM understanding

    2. IMAGE UNDERSTANDING:
       - Generate text descriptions for vector search
       - Pass images directly to GPT-4V/Gemini for Q&A
       - Extract structured data from charts

    3. AUDIO TRANSCRIPTION:
       - Whisper (API or local) for transcription
       - Chunk by time with overlap
       - Include timestamps in metadata for citations

    4. UNIFIED APPROACH:
       - Convert all content to text + metadata
       - Store original artifacts for direct use
       - Use multimodal LLMs for complex queries

    NEXT: Module 6.4 - Vector Database Comparison
    """)
