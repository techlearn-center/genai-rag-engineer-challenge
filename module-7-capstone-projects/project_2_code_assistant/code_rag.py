"""
Code RAG Pipeline
=================

Specialized RAG for code repositories with:
- AST-based code parsing
- Function/class extraction
- Semantic code search
- Multi-file context aggregation
"""

import os
import ast
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma

from config import settings, get_llm, get_embeddings


@dataclass
class CodeChunk:
    """Represents a code chunk with metadata"""
    content: str
    file_path: str
    language: str
    chunk_type: str  # 'function', 'class', 'module', 'snippet'
    name: Optional[str] = None
    start_line: int = 0
    end_line: int = 0
    docstring: Optional[str] = None


class CodeRAGPipeline:
    """
    RAG pipeline specialized for code repositories
    """

    # Language to file extension mapping
    LANGUAGE_EXTENSIONS = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".ts": Language.TS,
        ".java": Language.JAVA,
        ".go": Language.GO,
        ".rs": Language.RUST,
        ".cpp": Language.CPP,
        ".c": Language.C,
        ".rb": Language.RUBY,
        ".php": Language.PHP,
    }

    def __init__(self, persist_directory: str = "./code_chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = get_embeddings()
        self.llm = get_llm()

        # Initialize vector store
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            collection_name="code_repository",
            embedding_function=self.embeddings,
        )

        # Track indexed files
        self.indexed_files: Dict[str, dict] = {}

        # Build prompts
        self._build_prompts()

    def _build_prompts(self):
        """Build prompts for code assistance"""

        self.query_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert code assistant helping developers understand a codebase.

Based on the retrieved code snippets, answer the user's question.

Guidelines:
- Be specific and reference actual function/class names from the code
- Include relevant code snippets in your answer when helpful
- Explain the code's purpose and how different parts connect
- If the code doesn't contain the answer, say so clearly

Retrieved Code Context:
{context}
"""),
            ("human", "{question}"),
        ])

        self.explain_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert code reviewer and educator.

Explain the following code clearly and concisely.

Include:
1. What the code does (high-level purpose)
2. Key components and their roles
3. Important patterns or techniques used
4. Potential improvements or issues (if any)

{context}
"""),
            ("human", "Explain this {language} code:\n\n```{language}\n{code}\n```"),
        ])

    def index_repository(
        self,
        repo_path: str,
        extensions: List[str] = None,
    ) -> Dict:
        """
        Index a code repository

        Args:
            repo_path: Path to repository
            extensions: File extensions to include

        Returns:
            Indexing statistics
        """
        if extensions is None:
            extensions = [".py", ".js", ".ts", ".java", ".go"]

        repo_path = Path(repo_path)
        if not repo_path.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")

        all_chunks: List[Document] = []
        stats = {
            "files_processed": 0,
            "chunks_created": 0,
            "functions_found": 0,
            "classes_found": 0,
            "errors": [],
        }

        # Find all matching files
        for ext in extensions:
            for file_path in repo_path.rglob(f"*{ext}"):
                # Skip common directories to ignore
                if any(skip in str(file_path) for skip in [
                    "__pycache__", "node_modules", ".git", "venv", ".venv",
                    "dist", "build", ".next", ".nuxt", "target"
                ]):
                    continue

                try:
                    chunks = self._process_file(file_path, ext)
                    all_chunks.extend(chunks)
                    stats["files_processed"] += 1

                    # Track indexed file
                    self.indexed_files[str(file_path)] = {
                        "chunks": len(chunks),
                        "language": ext,
                    }

                except Exception as e:
                    stats["errors"].append(f"{file_path}: {str(e)}")

        # Count chunk types
        for chunk in all_chunks:
            chunk_type = chunk.metadata.get("chunk_type", "")
            if chunk_type == "function":
                stats["functions_found"] += 1
            elif chunk_type == "class":
                stats["classes_found"] += 1

        # Add to vector store
        if all_chunks:
            self.vectorstore.add_documents(all_chunks)
            stats["chunks_created"] = len(all_chunks)

        return stats

    def _process_file(self, file_path: Path, extension: str) -> List[Document]:
        """Process a single code file"""
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        chunks = []
        rel_path = str(file_path)

        # Try AST parsing for Python
        if extension == ".py":
            chunks = self._parse_python_ast(content, rel_path)

        # Fallback to language-aware splitting
        if not chunks:
            chunks = self._split_by_language(content, rel_path, extension)

        return chunks

    def _parse_python_ast(self, content: str, file_path: str) -> List[Document]:
        """Parse Python code using AST"""
        chunks = []

        try:
            tree = ast.parse(content)
        except SyntaxError:
            return []

        lines = content.split("\n")

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                # Extract function
                start = node.lineno - 1
                end = node.end_lineno if hasattr(node, 'end_lineno') else start + 20
                func_code = "\n".join(lines[start:end])

                # Get docstring
                docstring = ast.get_docstring(node) or ""

                chunks.append(Document(
                    page_content=func_code,
                    metadata={
                        "file_path": file_path,
                        "language": "python",
                        "chunk_type": "function",
                        "name": node.name,
                        "start_line": start + 1,
                        "end_line": end,
                        "docstring": docstring[:500] if docstring else "",
                        "signature": self._get_function_signature(node),
                    }
                ))

            elif isinstance(node, ast.ClassDef):
                # Extract class
                start = node.lineno - 1
                end = node.end_lineno if hasattr(node, 'end_lineno') else start + 50
                class_code = "\n".join(lines[start:end])

                # Get docstring
                docstring = ast.get_docstring(node) or ""

                # Get methods
                methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

                chunks.append(Document(
                    page_content=class_code,
                    metadata={
                        "file_path": file_path,
                        "language": "python",
                        "chunk_type": "class",
                        "name": node.name,
                        "start_line": start + 1,
                        "end_line": end,
                        "docstring": docstring[:500] if docstring else "",
                        "methods": methods[:10],  # Limit for metadata
                    }
                ))

        return chunks

    def _get_function_signature(self, node: ast.FunctionDef) -> str:
        """Extract function signature"""
        args = []
        for arg in node.args.args:
            arg_str = arg.arg
            if arg.annotation:
                try:
                    arg_str += f": {ast.unparse(arg.annotation)}"
                except:
                    pass
            args.append(arg_str)

        return_str = ""
        if node.returns:
            try:
                return_str = f" -> {ast.unparse(node.returns)}"
            except:
                pass

        return f"def {node.name}({', '.join(args)}){return_str}"

    def _split_by_language(
        self,
        content: str,
        file_path: str,
        extension: str,
    ) -> List[Document]:
        """Split code using language-aware splitter"""
        language = self.LANGUAGE_EXTENSIONS.get(extension)

        if language:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=language,
                chunk_size=1500,
                chunk_overlap=200,
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=200,
            )

        chunks = splitter.create_documents(
            [content],
            metadatas=[{
                "file_path": file_path,
                "language": extension.lstrip("."),
                "chunk_type": "snippet",
            }],
        )

        return chunks

    def query(
        self,
        query: str,
        file_filter: Optional[str] = None,
        max_files: int = 5,
    ) -> Dict:
        """
        Query the code repository

        Args:
            query: Natural language query
            file_filter: Optional glob pattern to filter files
            max_files: Maximum number of file contexts to include

        Returns:
            Answer with relevant code snippets
        """
        # Build filter if provided
        search_kwargs = {"k": max_files * 2}  # Retrieve more, then dedupe

        if file_filter:
            search_kwargs["filter"] = {"file_path": {"$contains": file_filter}}

        # Retrieve relevant chunks
        docs = self.vectorstore.similarity_search(query, **search_kwargs)

        # Deduplicate by file and aggregate context
        file_contexts: Dict[str, List] = {}
        for doc in docs:
            file_path = doc.metadata.get("file_path", "unknown")
            if file_path not in file_contexts:
                file_contexts[file_path] = []
            if len(file_contexts) <= max_files:
                file_contexts[file_path].append(doc)

        # Format context
        context_parts = []
        relevant_files = []
        code_snippets = []

        for file_path, file_docs in file_contexts.items():
            relevant_files.append({
                "path": file_path,
                "chunks": len(file_docs),
            })

            for doc in file_docs:
                chunk_type = doc.metadata.get("chunk_type", "snippet")
                name = doc.metadata.get("name", "")

                header = f"# File: {file_path}"
                if name:
                    header += f" | {chunk_type}: {name}"

                context_parts.append(f"{header}\n```\n{doc.page_content}\n```")

                code_snippets.append({
                    "file": file_path,
                    "type": chunk_type,
                    "name": name,
                    "preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                })

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer
        chain = self.query_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": query,
        })

        return {
            "answer": answer,
            "relevant_files": relevant_files,
            "code_snippets": code_snippets,
        }

    def explain_code(
        self,
        code: str,
        language: Optional[str] = None,
        context: Optional[str] = None,
    ) -> str:
        """
        Explain a code snippet

        Args:
            code: Code to explain
            language: Programming language
            context: Additional context

        Returns:
            Explanation of the code
        """
        if language is None:
            language = self._detect_language(code)

        context_str = f"\nAdditional context: {context}" if context else ""

        chain = self.explain_prompt | self.llm | StrOutputParser()
        explanation = chain.invoke({
            "code": code,
            "language": language,
            "context": context_str,
        })

        return explanation

    def _detect_language(self, code: str) -> str:
        """Simple language detection heuristic"""
        indicators = {
            "python": ["def ", "import ", "from ", "class ", "    "],
            "javascript": ["function ", "const ", "let ", "var ", "=>", "require("],
            "typescript": ["interface ", ": string", ": number", "export "],
            "java": ["public class", "private ", "void ", "System.out"],
            "go": ["func ", "package ", "import (", "go "],
        }

        scores = {lang: 0 for lang in indicators}
        for lang, patterns in indicators.items():
            for pattern in patterns:
                if pattern in code:
                    scores[lang] += 1

        return max(scores, key=scores.get) if max(scores.values()) > 0 else "unknown"

    def get_file_count(self) -> int:
        """Get number of indexed files"""
        return len(self.indexed_files)

    def get_indexed_files(self) -> List[str]:
        """Get list of indexed files"""
        return list(self.indexed_files.keys())

    def clear(self):
        """Clear the index"""
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            collection_name="code_repository",
            embedding_function=self.embeddings,
        )
        self.indexed_files = {}


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("🔧 Testing Code RAG Pipeline...")

    # Create test code files
    test_dir = Path("./test_repo")
    test_dir.mkdir(exist_ok=True)

    # Sample Python file
    sample_code = '''
"""User authentication module"""

from typing import Optional
from datetime import datetime

class UserAuth:
    """Handles user authentication and sessions"""

    def __init__(self, secret_key: str):
        self.secret_key = secret_key
        self.sessions = {}

    def login(self, username: str, password: str) -> Optional[str]:
        """
        Authenticate user and create session

        Args:
            username: User's username
            password: User's password

        Returns:
            Session token if successful, None otherwise
        """
        # In real code, verify against database
        if self._verify_credentials(username, password):
            token = self._create_session(username)
            return token
        return None

    def _verify_credentials(self, username: str, password: str) -> bool:
        """Verify user credentials against database"""
        # Placeholder - implement actual verification
        return True

    def _create_session(self, username: str) -> str:
        """Create new session for user"""
        import uuid
        token = str(uuid.uuid4())
        self.sessions[token] = {
            "username": username,
            "created": datetime.now(),
        }
        return token
'''

    (test_dir / "auth.py").write_text(sample_code)

    # Initialize and test
    rag = CodeRAGPipeline(persist_directory="./test_code_chroma")

    print("📚 Indexing test repository...")
    stats = rag.index_repository(str(test_dir))
    print(f"✅ {stats}")

    # Test queries
    queries = [
        "How does user authentication work?",
        "What does the login function do?",
        "How are sessions created?",
    ]

    for query in queries:
        print(f"\n❓ Query: {query}")
        result = rag.query(query)
        print(f"💬 Answer: {result['answer'][:300]}...")
        print(f"📁 Files: {result['relevant_files']}")

    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    shutil.rmtree("./test_code_chroma", ignore_errors=True)

    print("\n✅ Test complete!")
