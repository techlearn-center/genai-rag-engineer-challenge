"""
Multimodal RAG Pipeline
=======================

RAG system for documents with mixed content:
- PDF text extraction
- Image analysis with vision models
- Table extraction and parsing
- Unified vector search
"""

import os
import base64
import uuid
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma

from config import settings, get_llm, get_embeddings, get_vision_llm


@dataclass
class IndexedDocument:
    """Represents an indexed document"""
    doc_id: str
    filename: str
    filepath: str
    indexed_at: str
    pages: int = 0
    text_chunks: int = 0
    images: int = 0
    tables: int = 0


class MultimodalRAGPipeline:
    """
    Multimodal RAG for documents with text, images, and tables
    """

    def __init__(self, persist_directory: str = "./multimodal_chroma"):
        self.persist_directory = persist_directory
        self.embeddings = get_embeddings()
        self.llm = get_llm()

        # Vision model (for image analysis)
        try:
            self.vision_llm = get_vision_llm()
        except:
            self.vision_llm = None
            print("⚠️ Vision model not available - image analysis disabled")

        # Vector stores for different content types
        self.text_store = Chroma(
            persist_directory=f"{persist_directory}/text",
            collection_name="text_content",
            embedding_function=self.embeddings,
        )

        self.image_store = Chroma(
            persist_directory=f"{persist_directory}/images",
            collection_name="image_descriptions",
            embedding_function=self.embeddings,
        )

        self.table_store = Chroma(
            persist_directory=f"{persist_directory}/tables",
            collection_name="table_content",
            embedding_function=self.embeddings,
        )

        # Document registry
        self.documents: Dict[str, IndexedDocument] = {}

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

        # Build prompts
        self._build_prompts()

    def _build_prompts(self):
        """Build prompts for multimodal search"""

        self.search_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on document content.

You have access to:
- Text excerpts from documents
- Descriptions of images and charts
- Data from tables

Use all relevant information to provide a comprehensive answer.
Always cite the source (document name, page number) when referencing specific information.

Retrieved Content:
{context}
"""),
            ("human", "{question}"),
        ])

        self.image_description_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at describing images for document indexing.

Describe this image in detail for search purposes:
1. What type of image is it (chart, diagram, photo, screenshot)?
2. What is the main subject or topic?
3. Key details, data points, or text visible
4. Any trends or insights (for charts/graphs)

Be thorough but concise. Focus on searchable content."""),
            ("human", [
                {"type": "text", "text": "Describe this image:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,{image_base64}"}}
            ]),
        ])

    def index_document(self, filepath: str) -> Dict:
        """
        Index a document (PDF, image, or text file)

        Args:
            filepath: Path to the document

        Returns:
            Indexing statistics
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise ValueError(f"File not found: {filepath}")

        doc_id = str(uuid.uuid4())[:8]
        extension = filepath.suffix.lower()

        stats = {
            "doc_id": doc_id,
            "filename": filepath.name,
            "text_chunks": 0,
            "images": 0,
            "tables": 0,
            "pages": 0,
        }

        if extension == ".pdf":
            stats = self._index_pdf(filepath, doc_id, stats)
        elif extension in [".png", ".jpg", ".jpeg"]:
            stats = self._index_image(filepath, doc_id, stats)
        elif extension in [".txt", ".md"]:
            stats = self._index_text_file(filepath, doc_id, stats)
        else:
            raise ValueError(f"Unsupported file type: {extension}")

        # Register document
        self.documents[doc_id] = IndexedDocument(
            doc_id=doc_id,
            filename=filepath.name,
            filepath=str(filepath),
            indexed_at=datetime.now().isoformat(),
            pages=stats.get("pages", 0),
            text_chunks=stats.get("text_chunks", 0),
            images=stats.get("images", 0),
            tables=stats.get("tables", 0),
        )

        return stats

    def _index_pdf(self, filepath: Path, doc_id: str, stats: Dict) -> Dict:
        """Index a PDF document"""
        try:
            from langchain_community.document_loaders import PyPDFLoader
        except ImportError:
            raise ImportError("PyPDFLoader not available. Install with: pip install pypdf")

        # Load PDF
        loader = PyPDFLoader(str(filepath))
        pages = loader.load()
        stats["pages"] = len(pages)

        # Extract and index text
        text_chunks = []
        for page in pages:
            page_num = page.metadata.get("page", 0)
            chunks = self.text_splitter.split_text(page.page_content)

            for i, chunk in enumerate(chunks):
                text_chunks.append(Document(
                    page_content=chunk,
                    metadata={
                        "doc_id": doc_id,
                        "filename": filepath.name,
                        "page": page_num,
                        "chunk_index": i,
                        "content_type": "text",
                    }
                ))

        if text_chunks:
            self.text_store.add_documents(text_chunks)
            stats["text_chunks"] = len(text_chunks)

        # Try to extract images (if pypdfium2 available)
        try:
            stats = self._extract_pdf_images(filepath, doc_id, stats)
        except Exception as e:
            print(f"⚠️ Could not extract images: {e}")

        # Try to extract tables (if camelot available)
        try:
            stats = self._extract_pdf_tables(filepath, doc_id, stats)
        except Exception as e:
            print(f"⚠️ Could not extract tables: {e}")

        return stats

    def _extract_pdf_images(self, filepath: Path, doc_id: str, stats: Dict) -> Dict:
        """Extract and index images from PDF"""
        if self.vision_llm is None:
            return stats

        # This is a simplified implementation
        # Production would use pypdfium2 or pdf2image
        # For now, we'll skip actual image extraction
        return stats

    def _extract_pdf_tables(self, filepath: Path, doc_id: str, stats: Dict) -> Dict:
        """Extract and index tables from PDF"""
        try:
            import camelot
        except ImportError:
            return stats

        try:
            tables = camelot.read_pdf(str(filepath), pages='all')
        except Exception:
            return stats

        table_docs = []
        for i, table in enumerate(tables):
            # Convert table to text representation
            df = table.df
            table_text = f"Table {i+1}:\n"
            table_text += df.to_string()

            # Also create a structured summary
            summary = f"Table with {len(df)} rows and {len(df.columns)} columns. "
            if len(df.columns) > 0:
                summary += f"Columns: {', '.join(str(c) for c in df.columns[:5])}"

            table_docs.append(Document(
                page_content=table_text,
                metadata={
                    "doc_id": doc_id,
                    "filename": filepath.name,
                    "table_index": i,
                    "content_type": "table",
                    "summary": summary,
                    "rows": len(df),
                    "columns": len(df.columns),
                }
            ))

        if table_docs:
            self.table_store.add_documents(table_docs)
            stats["tables"] = len(table_docs)

        return stats

    def _index_image(self, filepath: Path, doc_id: str, stats: Dict) -> Dict:
        """Index a standalone image"""
        if self.vision_llm is None:
            raise ValueError("Vision model not available for image indexing")

        # Read and encode image
        with open(filepath, "rb") as f:
            image_data = f.read()
        image_base64 = base64.b64encode(image_data).decode("utf-8")

        # Get description from vision model
        description = self._describe_image(image_base64)

        # Index the description
        doc = Document(
            page_content=description,
            metadata={
                "doc_id": doc_id,
                "filename": filepath.name,
                "content_type": "image",
                "image_path": str(filepath),
            }
        )
        self.image_store.add_documents([doc])
        stats["images"] = 1

        return stats

    def _index_text_file(self, filepath: Path, doc_id: str, stats: Dict) -> Dict:
        """Index a text file"""
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = self.text_splitter.split_text(content)
        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "doc_id": doc_id,
                    "filename": filepath.name,
                    "chunk_index": i,
                    "content_type": "text",
                }
            )
            for i, chunk in enumerate(chunks)
        ]

        if docs:
            self.text_store.add_documents(docs)
            stats["text_chunks"] = len(docs)
            stats["pages"] = 1

        return stats

    def _describe_image(self, image_base64: str) -> str:
        """Get description of an image using vision model"""
        if self.vision_llm is None:
            return "Image description not available"

        try:
            from langchain_core.messages import HumanMessage

            message = HumanMessage(
                content=[
                    {"type": "text", "text": "Describe this image in detail for document search indexing. Include any text, data, or key visual elements."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                ]
            )
            response = self.vision_llm.invoke([message])
            return response.content
        except Exception as e:
            return f"Error describing image: {e}"

    def search(
        self,
        query: str,
        content_types: List[str] = None,
        max_results: int = 5,
    ) -> Dict:
        """
        Search across all content types

        Args:
            query: Search query
            content_types: Types to search ('text', 'image', 'table')
            max_results: Maximum results per type

        Returns:
            Search results with answer
        """
        if content_types is None:
            content_types = ["text", "image", "table"]

        all_results = []
        content_breakdown = {"text": 0, "image": 0, "table": 0}

        # Search each content type
        if "text" in content_types:
            text_results = self.text_store.similarity_search(query, k=max_results)
            for doc in text_results:
                doc.metadata["content_type"] = "text"
            all_results.extend(text_results)
            content_breakdown["text"] = len(text_results)

        if "image" in content_types:
            image_results = self.image_store.similarity_search(query, k=max_results)
            for doc in image_results:
                doc.metadata["content_type"] = "image"
            all_results.extend(image_results)
            content_breakdown["image"] = len(image_results)

        if "table" in content_types:
            table_results = self.table_store.similarity_search(query, k=max_results)
            for doc in table_results:
                doc.metadata["content_type"] = "table"
            all_results.extend(table_results)
            content_breakdown["table"] = len(table_results)

        # Format context
        context_parts = []
        results = []

        for doc in all_results:
            content_type = doc.metadata.get("content_type", "text")
            filename = doc.metadata.get("filename", "unknown")

            header = f"[{content_type.upper()} from {filename}]"
            if "page" in doc.metadata:
                header += f" (Page {doc.metadata['page']})"

            context_parts.append(f"{header}\n{doc.page_content}")

            results.append({
                "content_type": content_type,
                "filename": filename,
                "preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "metadata": doc.metadata,
            })

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer
        chain = self.search_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": query,
        })

        return {
            "answer": answer,
            "results": results,
            "content_breakdown": content_breakdown,
        }

    def analyze_image(self, image_data: bytes, question: str) -> str:
        """
        Analyze an image and answer a question about it

        Args:
            image_data: Image bytes
            question: Question about the image

        Returns:
            Answer based on image analysis
        """
        if self.vision_llm is None:
            return "Vision model not available"

        image_base64 = base64.b64encode(image_data).decode("utf-8")

        from langchain_core.messages import HumanMessage
        message = HumanMessage(
            content=[
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
            ]
        )

        response = self.vision_llm.invoke([message])
        return response.content

    def get_document_count(self) -> int:
        """Get total number of indexed documents"""
        return len(self.documents)

    def get_indexed_documents(self) -> List[Dict]:
        """Get list of all indexed documents"""
        return [
            {
                "doc_id": doc.doc_id,
                "filename": doc.filename,
                "indexed_at": doc.indexed_at,
                "content": {
                    "pages": doc.pages,
                    "text_chunks": doc.text_chunks,
                    "images": doc.images,
                    "tables": doc.tables,
                }
            }
            for doc in self.documents.values()
        ]

    def get_document_info(self, doc_id: str) -> Optional[Dict]:
        """Get information about a specific document"""
        doc = self.documents.get(doc_id)
        if doc is None:
            return None
        return {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "filepath": doc.filepath,
            "indexed_at": doc.indexed_at,
            "pages": doc.pages,
            "text_chunks": doc.text_chunks,
            "images": doc.images,
            "tables": doc.tables,
        }

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the index"""
        if doc_id not in self.documents:
            return False

        # Delete from all stores
        for store in [self.text_store, self.image_store, self.table_store]:
            try:
                store.delete(where={"doc_id": doc_id})
            except:
                pass

        del self.documents[doc_id]
        return True


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("🔧 Testing Multimodal RAG Pipeline...")

    # Create test files
    test_dir = Path("./test_multimodal")
    test_dir.mkdir(exist_ok=True)

    # Create a test text file
    test_content = """
    # Quarterly Report Q4 2024

    Revenue increased by 25% compared to Q3, reaching $4.2 million.
    Customer acquisition cost decreased to $45 per customer.

    ## Key Metrics
    - Monthly Active Users: 150,000
    - Churn Rate: 2.5%
    - Net Promoter Score: 72

    ## Outlook
    We expect continued growth in Q1 2025.
    """
    (test_dir / "report.txt").write_text(test_content)

    # Initialize
    rag = MultimodalRAGPipeline(persist_directory="./test_multimodal_chroma")

    print("📚 Indexing test document...")
    stats = rag.index_document(str(test_dir / "report.txt"))
    print(f"✅ Indexed: {stats}")

    # Test search
    queries = [
        "What was the revenue?",
        "What is the churn rate?",
        "What are the key metrics?",
    ]

    for query in queries:
        print(f"\n❓ Query: {query}")
        result = rag.search(query)
        print(f"💬 Answer: {result['answer'][:200]}...")

    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    shutil.rmtree("./test_multimodal_chroma", ignore_errors=True)

    print("\n✅ Test complete!")
