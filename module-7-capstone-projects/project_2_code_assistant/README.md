# Capstone Project 2: Code Repository Q&A Assistant

Build an AI-powered code assistant that can answer questions about any GitHub repository.

## Project Overview

Create a code understanding assistant that can:
- Clone and index any GitHub repository
- Answer questions about code architecture and functionality
- Explain specific functions, classes, or modules
- Find relevant code examples
- Suggest improvements and identify issues

## Learning Objectives

By completing this project, you will demonstrate mastery of:
- Code-specific embedding and chunking strategies
- AST (Abstract Syntax Tree) parsing
- Multi-file context retrieval
- Code-aware response generation

## Requirements

### Functional Requirements
1. **Repository Ingestion**: Clone and process GitHub repositories
2. **Code Parsing**: Extract functions, classes, imports, and docstrings
3. **Semantic Search**: Find relevant code based on natural language queries
4. **Code Explanation**: Generate clear explanations of code functionality
5. **Cross-Reference**: Link related code across files
6. **Example Generation**: Provide usage examples

### Non-Functional Requirements
- Support repositories up to 10,000 files
- Index update time < 5 minutes
- Query response < 5 seconds
- Support Python, JavaScript, TypeScript

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CODE ASSISTANT ARCHITECTURE                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    INGESTION PIPELINE                      │   │
│  │  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐   │   │
│  │  │  Clone  │──▶│  Parse  │──▶│  Chunk  │──▶│  Embed  │   │   │
│  │  │  Repo   │   │   AST   │   │  Code   │   │ Vectors │   │   │
│  │  └─────────┘   └─────────┘   └─────────┘   └─────────┘   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │                                   │
│                              ▼                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                      VECTOR STORES                         │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │   │
│  │  │  Functions  │  │   Classes   │  │  Docstrings │       │   │
│  │  │   Index     │  │    Index    │  │    Index    │       │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │                                   │
│                              ▼                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    RETRIEVAL & GENERATION                  │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │   │
│  │  │   Query     │──│  Retrieve   │──│  Generate   │       │   │
│  │  │  Analyzer   │  │  + Rerank   │  │  Response   │       │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
project_2_code_assistant/
├── README.md
├── requirements.txt
├── config.py
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── git_clone.py
│   │   ├── code_parser.py
│   │   └── chunker.py
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── query_analyzer.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm.py
│   │   └── prompts.py
│   └── api/
│       ├── __init__.py
│       └── routes.py
├── tests/
│   ├── test_parser.py
│   ├── test_retrieval.py
│   └── test_generation.py
├── Dockerfile
└── docker-compose.yml
```

## Implementation Guide

### Step 1: Repository Cloning (src/ingestion/git_clone.py)

```python
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional

class GitCloner:
    """Clone and manage Git repositories."""

    def __init__(self, cache_dir: str = "./repo_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def clone_repo(self, repo_url: str, branch: str = "main") -> Path:
        """Clone a repository and return the local path."""
        # Create unique directory name from repo URL
        repo_name = repo_url.split("/")[-1].replace(".git", "")
        owner = repo_url.split("/")[-2]
        local_path = self.cache_dir / f"{owner}_{repo_name}"

        if local_path.exists():
            # Update existing repo
            subprocess.run(
                ["git", "pull"],
                cwd=local_path,
                check=True,
                capture_output=True
            )
        else:
            # Clone new repo
            subprocess.run(
                ["git", "clone", "--depth", "1", "-b", branch, repo_url, str(local_path)],
                check=True,
                capture_output=True
            )

        return local_path

    def get_file_list(self, repo_path: Path, extensions: list = None) -> list:
        """Get list of files to process."""
        extensions = extensions or [".py", ".js", ".ts", ".tsx", ".jsx"]
        files = []
        for ext in extensions:
            files.extend(repo_path.rglob(f"*{ext}"))
        # Exclude common directories
        exclude_dirs = ["node_modules", "venv", ".git", "__pycache__", "dist", "build"]
        files = [f for f in files if not any(d in str(f) for d in exclude_dirs)]
        return files
```

### Step 2: Code Parsing (src/ingestion/code_parser.py)

```python
import ast
from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path

@dataclass
class CodeEntity:
    """Represents a parsed code entity."""
    name: str
    type: str  # function, class, method
    file_path: str
    start_line: int
    end_line: int
    code: str
    docstring: Optional[str]
    signature: Optional[str]
    imports: List[str]
    dependencies: List[str]

class PythonParser:
    """Parse Python files into code entities."""

    def parse_file(self, file_path: Path) -> List[CodeEntity]:
        """Parse a Python file and extract code entities."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            source = f.read()

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        entities = []
        imports = self._extract_imports(tree)

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                entities.append(self._parse_function(node, file_path, source, imports))
            elif isinstance(node, ast.ClassDef):
                entities.append(self._parse_class(node, file_path, source, imports))

        return [e for e in entities if e is not None]

    def _extract_imports(self, tree: ast.AST) -> List[str]:
        """Extract import statements."""
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imports.extend(f"{module}.{alias.name}" for alias in node.names)
        return imports

    def _parse_function(self, node: ast.FunctionDef, file_path: Path, source: str, imports: List[str]) -> CodeEntity:
        """Parse a function definition."""
        lines = source.split('\n')
        code = '\n'.join(lines[node.lineno - 1:node.end_lineno])

        # Get signature
        args = []
        for arg in node.args.args:
            arg_str = arg.arg
            if arg.annotation:
                arg_str += f": {ast.unparse(arg.annotation)}"
            args.append(arg_str)

        return_type = ""
        if node.returns:
            return_type = f" -> {ast.unparse(node.returns)}"

        signature = f"def {node.name}({', '.join(args)}){return_type}"

        return CodeEntity(
            name=node.name,
            type="function",
            file_path=str(file_path),
            start_line=node.lineno,
            end_line=node.end_lineno,
            code=code,
            docstring=ast.get_docstring(node),
            signature=signature,
            imports=imports,
            dependencies=self._find_dependencies(node, imports)
        )

    def _parse_class(self, node: ast.ClassDef, file_path: Path, source: str, imports: List[str]) -> CodeEntity:
        """Parse a class definition."""
        lines = source.split('\n')
        code = '\n'.join(lines[node.lineno - 1:node.end_lineno])

        bases = [ast.unparse(base) for base in node.bases]
        signature = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"

        return CodeEntity(
            name=node.name,
            type="class",
            file_path=str(file_path),
            start_line=node.lineno,
            end_line=node.end_lineno,
            code=code,
            docstring=ast.get_docstring(node),
            signature=signature,
            imports=imports,
            dependencies=self._find_dependencies(node, imports)
        )

    def _find_dependencies(self, node: ast.AST, imports: List[str]) -> List[str]:
        """Find what external names this code depends on."""
        names = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                names.add(child.id)
            elif isinstance(child, ast.Attribute):
                if isinstance(child.value, ast.Name):
                    names.add(child.value.id)
        # Filter to only include imported names
        return [name for name in names if any(name in imp for imp in imports)]
```

### Step 3: Code-Aware Chunking (src/ingestion/chunker.py)

```python
from typing import List
from dataclasses import dataclass

@dataclass
class CodeChunk:
    """A chunk of code with metadata."""
    content: str
    metadata: dict

class CodeChunker:
    """Chunk code for embedding with context preservation."""

    def __init__(self, max_tokens: int = 1500):
        self.max_tokens = max_tokens

    def chunk_entity(self, entity) -> List[CodeChunk]:
        """Chunk a code entity, preserving structure."""
        chunks = []

        # Create summary chunk
        summary = self._create_summary(entity)
        chunks.append(CodeChunk(
            content=summary,
            metadata={
                "name": entity.name,
                "type": entity.type,
                "file_path": entity.file_path,
                "chunk_type": "summary",
                "start_line": entity.start_line,
                "end_line": entity.end_line
            }
        ))

        # Create code chunk(s)
        if len(entity.code) < self.max_tokens * 4:  # Rough token estimate
            chunks.append(CodeChunk(
                content=entity.code,
                metadata={
                    "name": entity.name,
                    "type": entity.type,
                    "file_path": entity.file_path,
                    "chunk_type": "code",
                    "start_line": entity.start_line,
                    "end_line": entity.end_line
                }
            ))
        else:
            # Split large code blocks
            code_chunks = self._split_code(entity.code, entity)
            chunks.extend(code_chunks)

        return chunks

    def _create_summary(self, entity) -> str:
        """Create a natural language summary of the code entity."""
        summary_parts = [
            f"{entity.type.title()}: {entity.name}",
            f"File: {entity.file_path}",
            f"Lines: {entity.start_line}-{entity.end_line}",
        ]

        if entity.signature:
            summary_parts.append(f"Signature: {entity.signature}")

        if entity.docstring:
            summary_parts.append(f"Description: {entity.docstring}")

        if entity.dependencies:
            summary_parts.append(f"Dependencies: {', '.join(entity.dependencies)}")

        return "\n".join(summary_parts)

    def _split_code(self, code: str, entity) -> List[CodeChunk]:
        """Split large code blocks while preserving meaning."""
        lines = code.split('\n')
        chunks = []
        current_chunk = []
        current_size = 0

        for i, line in enumerate(lines):
            line_size = len(line)
            if current_size + line_size > self.max_tokens * 4 and current_chunk:
                chunks.append(CodeChunk(
                    content='\n'.join(current_chunk),
                    metadata={
                        "name": entity.name,
                        "type": entity.type,
                        "file_path": entity.file_path,
                        "chunk_type": "code_part",
                        "chunk_index": len(chunks),
                        "start_line": entity.start_line + i - len(current_chunk),
                        "end_line": entity.start_line + i
                    }
                ))
                current_chunk = []
                current_size = 0

            current_chunk.append(line)
            current_size += line_size

        if current_chunk:
            chunks.append(CodeChunk(
                content='\n'.join(current_chunk),
                metadata={
                    "name": entity.name,
                    "type": entity.type,
                    "file_path": entity.file_path,
                    "chunk_type": "code_part",
                    "chunk_index": len(chunks),
                    "start_line": entity.start_line + len(lines) - len(current_chunk),
                    "end_line": entity.end_line
                }
            ))

        return chunks
```

### Step 4: Query Analysis (src/retrieval/query_analyzer.py)

```python
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional
from langchain_openai import ChatOpenAI

class QueryType(Enum):
    EXPLANATION = "explanation"  # "What does X do?"
    LOCATION = "location"        # "Where is X defined?"
    USAGE = "usage"              # "How do I use X?"
    ARCHITECTURE = "architecture" # "How does the project structure work?"
    DEBUGGING = "debugging"      # "Why doesn't X work?"
    COMPARISON = "comparison"    # "What's the difference between X and Y?"

@dataclass
class AnalyzedQuery:
    """Analyzed user query with extracted information."""
    original_query: str
    query_type: QueryType
    target_entities: List[str]  # Function/class names mentioned
    file_hints: List[str]       # File paths mentioned
    keywords: List[str]         # Technical keywords
    search_queries: List[str]   # Queries to run against vector store

class QueryAnalyzer:
    """Analyze user queries to improve retrieval."""

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4", temperature=0)

    def analyze(self, query: str) -> AnalyzedQuery:
        """Analyze a user query."""
        prompt = f"""Analyze this code question and extract key information.

Question: {query}

Respond in this exact format:
QUERY_TYPE: [explanation|location|usage|architecture|debugging|comparison]
TARGET_ENTITIES: [comma-separated function/class names, or "none"]
FILE_HINTS: [comma-separated file paths or patterns, or "none"]
KEYWORDS: [comma-separated technical keywords]
SEARCH_QUERIES: [2-3 different ways to search for this, semicolon-separated]
"""
        response = self.llm.invoke(prompt)
        return self._parse_response(query, response.content)

    def _parse_response(self, original_query: str, response: str) -> AnalyzedQuery:
        """Parse LLM response into AnalyzedQuery."""
        lines = response.strip().split('\n')
        parsed = {}
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                parsed[key.strip()] = value.strip()

        query_type = QueryType(parsed.get('QUERY_TYPE', 'explanation').lower())

        entities = parsed.get('TARGET_ENTITIES', 'none')
        entities = [] if entities == 'none' else [e.strip() for e in entities.split(',')]

        files = parsed.get('FILE_HINTS', 'none')
        files = [] if files == 'none' else [f.strip() for f in files.split(',')]

        keywords = [k.strip() for k in parsed.get('KEYWORDS', '').split(',')]
        search_queries = [q.strip() for q in parsed.get('SEARCH_QUERIES', original_query).split(';')]

        return AnalyzedQuery(
            original_query=original_query,
            query_type=query_type,
            target_entities=entities,
            file_hints=files,
            keywords=keywords,
            search_queries=search_queries
        )
```

### Step 5: Multi-Index Retrieval (src/retrieval/retriever.py)

```python
from typing import List, Dict
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

class CodeRetriever:
    """Retrieve relevant code using multiple strategies."""

    def __init__(self, persist_dir: str = "./code_index"):
        self.embeddings = OpenAIEmbeddings()
        self.persist_dir = persist_dir
        self.indexes = {}

    def create_indexes(self, chunks: List):
        """Create separate indexes for different chunk types."""
        # Group chunks by type
        summary_chunks = [c for c in chunks if c.metadata.get('chunk_type') == 'summary']
        code_chunks = [c for c in chunks if c.metadata.get('chunk_type') in ['code', 'code_part']]

        # Create summary index (for semantic search)
        self.indexes['summary'] = Chroma.from_texts(
            texts=[c.content for c in summary_chunks],
            metadatas=[c.metadata for c in summary_chunks],
            embedding=self.embeddings,
            persist_directory=f"{self.persist_dir}/summary"
        )

        # Create code index (for exact code search)
        self.indexes['code'] = Chroma.from_texts(
            texts=[c.content for c in code_chunks],
            metadatas=[c.metadata for c in code_chunks],
            embedding=self.embeddings,
            persist_directory=f"{self.persist_dir}/code"
        )

    def retrieve(self, analyzed_query, k: int = 10) -> List[Dict]:
        """Retrieve relevant code based on analyzed query."""
        results = []

        # Strategy 1: Semantic search on summaries
        for search_query in analyzed_query.search_queries:
            summary_results = self.indexes['summary'].similarity_search_with_score(
                search_query, k=k//2
            )
            results.extend(summary_results)

        # Strategy 2: If specific entities mentioned, search code directly
        if analyzed_query.target_entities:
            for entity in analyzed_query.target_entities:
                code_results = self.indexes['code'].similarity_search_with_score(
                    entity, k=k//2
                )
                results.extend(code_results)

        # Strategy 3: Filter by file hints
        if analyzed_query.file_hints:
            filtered = []
            for doc, score in results:
                for hint in analyzed_query.file_hints:
                    if hint.lower() in doc.metadata.get('file_path', '').lower():
                        filtered.append((doc, score * 0.8))  # Boost matching files
                        break
                else:
                    filtered.append((doc, score))
            results = filtered

        # Deduplicate and sort by score
        seen = set()
        unique_results = []
        for doc, score in sorted(results, key=lambda x: x[1]):
            key = (doc.metadata.get('name'), doc.metadata.get('file_path'))
            if key not in seen:
                seen.add(key)
                unique_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'score': score
                })

        return unique_results[:k]
```

### Step 6: Code-Aware Generation (src/generation/prompts.py)

```python
EXPLANATION_PROMPT = """You are a code expert explaining code to developers.

Context - Relevant code from the repository:
{context}

Question: {question}

Provide a clear, technical explanation that:
1. Explains what the code does
2. Describes how it works internally
3. Notes any important patterns or dependencies
4. Mentions potential edge cases or gotchas

Format your response with:
- A brief summary
- Detailed explanation
- Code references (file:line)
"""

USAGE_PROMPT = """You are a code expert helping developers use a codebase.

Context - Relevant code from the repository:
{context}

Question: {question}

Provide a helpful usage guide that includes:
1. Basic usage example
2. Required imports
3. Parameter explanations
4. Common patterns
5. Related functions/classes to explore

Include code examples where helpful.
"""

ARCHITECTURE_PROMPT = """You are a software architect explaining codebase structure.

Context - Relevant code from the repository:
{context}

Question: {question}

Explain the architecture by covering:
1. High-level structure and organization
2. Key components and their responsibilities
3. How components interact
4. Design patterns used
5. Entry points and main flows

Use clear headings and bullet points.
"""

DEBUGGING_PROMPT = """You are a debugging expert helping solve code issues.

Context - Relevant code from the repository:
{context}

Question: {question}

Help debug by:
1. Identifying the likely issue
2. Explaining why it might occur
3. Suggesting specific fixes with code
4. Recommending how to prevent similar issues

Reference specific lines and files.
"""
```

## Evaluation Criteria

### Code Parsing (25%)
- Accurate AST extraction
- Multi-language support
- Metadata preservation
- Error handling for malformed files

### Retrieval Quality (25%)
- Relevant code retrieval
- Multi-strategy search
- Cross-file context
- Deduplication and ranking

### Response Quality (25%)
- Accurate explanations
- Proper code references
- Appropriate detail level
- Code examples when relevant

### Production Features (25%)
- API design
- Caching for large repos
- Incremental updates
- Performance optimization

## Submission Requirements

1. **Source Code**: Complete implementation
2. **Demo**: Video showing Q&A on a real repository (e.g., Flask, FastAPI)
3. **Evaluation**: Run on 3 different repositories with sample questions
4. **Documentation**: Setup and architecture docs

## Bonus Challenges

1. **Multi-language**: Add JavaScript/TypeScript parsing
2. **Code Generation**: Add ability to generate new code
3. **Dependency Graph**: Visualize code dependencies
4. **Git History**: Include commit history in context

## Resources

- [Python AST Documentation](https://docs.python.org/3/library/ast.html)
- [Tree-sitter](https://tree-sitter.github.io/) - Multi-language parsing
- [Code Search Best Practices](https://github.blog/2021-12-08-improving-github-code-search/)
