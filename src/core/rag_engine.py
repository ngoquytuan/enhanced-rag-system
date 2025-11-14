"""Enhanced RAG Engine with Vietnamese optimization and GPU support.

This module provides the core RAG (Retrieval-Augmented Generation) functionality
with specific optimizations for Vietnamese text processing.
"""

import os
import shutil
import logging
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path

from langchain.schema import Document
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.prompts import ChatPromptTemplate

from ..preprocessing.vietnamese import VietnameseTextProcessor, VietnameseTextSplitter
from .embeddings import EnhancedEmbeddings
from ..utils.config import ConfigManager

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Enhanced RAG engine with Vietnamese optimization.

    Features:
    - GPU-accelerated embeddings
    - Vietnamese text preprocessing
    - Optimized chunking for Vietnamese
    - Conversation memory
    - ChromaDB 1.0.0 support
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 embedding_model: Optional[str] = None,
                 device: Optional[str] = None,
                 llm_provider = None):
        """
        Initialize the RAG engine.

        Args:
            config_path: Path to configuration file
            embedding_model: Embedding model name (None for auto-select)
            device: Device to use for embeddings ('cuda', 'cpu', or None for auto)
            llm_provider: LLM provider instance
        """
        logger.info("Initializing Enhanced RAG Engine...")

        # Load configuration
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.get_all()

        # Initialize LLM
        if llm_provider is None:
            from ..llm.providers import get_llm_from_provider
            self.llm = get_llm_from_provider()
        else:
            self.llm = llm_provider

        logger.info("LLM provider initialized")

        # Initialize embeddings with GPU support
        model_name = embedding_model or self.config.get("embedding_model")
        self.embeddings = EnhancedEmbeddings(
            model_name=model_name,
            device=device,
            prefer_vietnamese=True
        )

        logger.info(f"Embeddings initialized: {self.embeddings.get_model_info()}")

        # Initialize Vietnamese text processor
        self.text_processor = VietnameseTextProcessor(
            normalize_unicode=True,
            remove_extra_whitespace=True,
            preserve_newlines=False
        )

        # Initialize text splitter
        chunk_size = self.config.get("chunk_size", 1000)
        chunk_overlap = self.config.get("chunk_overlap", 200)

        self.text_splitter = VietnameseTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        logger.info(f"Text splitter configured: chunk_size={chunk_size}, overlap={chunk_overlap}")

        # Initialize prompt
        self.prompt = self._create_prompt()

        # Initialize storage
        self.vector_store: Optional[Chroma] = None
        self.retriever = None
        self.documents: List[Document] = []

        # Initialize conversation memory
        from ..memory.chat_memory import ChatMemoryManager
        self.memory = ChatMemoryManager()

        # Chroma settings
        self.chroma_persist_directory = self.config.get(
            "chroma_persist_directory",
            "chroma_db"
        )

        logger.info("RAG Engine initialization complete")

    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create the RAG prompt template.

        Returns:
            ChatPromptTemplate instance
        """
        # Get prompt from config or use default
        template = self.config.get("prompt_template")

        if not template:
            # Default Vietnamese-friendly prompt
            template = """Bạn là trợ lý AI thông minh và hữu ích. Hãy sử dụng thông tin sau đây để trả lời câu hỏi của người dùng một cách chính xác và đầy đủ.

Ngữ cảnh:
{context}

Lịch sử hội thoại:
{chat_history}

Câu hỏi: {question}

Hãy trả lời chi tiết và chính xác dựa trên ngữ cảnh được cung cấp. Nếu ngữ cảnh không chứa đủ thông tin để trả lời hoàn chỉnh câu hỏi, hãy nói rõ điều đó."""

        return ChatPromptTemplate.from_template(template)

    def ingest(self,
               file_info: List[Tuple[str, str]],
               preprocess: bool = True) -> Dict[str, Any]:
        """
        Ingest documents with Vietnamese preprocessing.

        Args:
            file_info: List of (file_path, original_filename) tuples
            preprocess: Whether to apply Vietnamese preprocessing

        Returns:
            Dictionary with ingestion statistics

        Raises:
            ValueError: If no valid documents found
        """
        logger.info(f"Starting document ingestion for {len(file_info)} files...")

        stats = {
            "total_files": len(file_info),
            "valid_files": 0,
            "total_chunks": 0,
            "errors": []
        }

        try:
            # Load documents
            from ..loaders.document_loader import load_documents
            self.documents = load_documents(file_info)

            if not self.documents:
                raise ValueError("No documents were successfully loaded")

            # Filter valid documents
            valid_documents = [
                doc for doc in self.documents
                if not doc.metadata.get('error', False)
            ]

            if not valid_documents:
                raise ValueError("No valid documents found after filtering errors")

            stats["valid_files"] = len(valid_documents)
            logger.info(f"Loaded {len(valid_documents)} valid documents")

            # Preprocess if requested
            if preprocess:
                logger.info("Applying Vietnamese preprocessing...")
                valid_documents = self._preprocess_documents(valid_documents)

            # Split documents into chunks using Vietnamese-optimized splitter
            chunks = self._split_documents(valid_documents)
            chunks = filter_complex_metadata(chunks)

            stats["total_chunks"] = len(chunks)
            logger.info(f"Created {len(chunks)} text chunks")

            # Create vector store with ChromaDB 1.0.0
            self._create_vector_store(chunks)

            logger.info("Document ingestion completed successfully")
            return stats

        except Exception as e:
            logger.error(f"Error during ingestion: {e}", exc_info=True)
            stats["errors"].append(str(e))
            raise

    def _preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """
        Preprocess documents using Vietnamese text processor.

        Args:
            documents: List of documents to preprocess

        Returns:
            List of preprocessed documents
        """
        preprocessed = []

        for doc in documents:
            try:
                # Check if document is Vietnamese
                is_vietnamese = self.text_processor.is_vietnamese(doc.page_content)

                if is_vietnamese:
                    # Apply Vietnamese preprocessing
                    cleaned_text = self.text_processor.preprocess(
                        doc.page_content,
                        clean_text=True,
                        remove_urls=True,
                        remove_emails=True,
                        remove_special_chars=False
                    )
                else:
                    # Just normalize for non-Vietnamese text
                    cleaned_text = self.text_processor.normalize(doc.page_content)

                # Create new document with preprocessed text
                new_doc = Document(
                    page_content=cleaned_text,
                    metadata={
                        **doc.metadata,
                        "is_vietnamese": is_vietnamese,
                        "preprocessed": True
                    }
                )

                preprocessed.append(new_doc)

            except Exception as e:
                logger.warning(f"Error preprocessing document: {e}")
                # Keep original if preprocessing fails
                preprocessed.append(doc)

        return preprocessed

    def _split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents using Vietnamese-optimized text splitter.

        Args:
            documents: Documents to split

        Returns:
            List of document chunks
        """
        chunks = []

        for doc in documents:
            try:
                # Use Vietnamese text splitter
                text_chunks = self.text_splitter.split_text(doc.page_content)

                # Create Document objects for each chunk
                for i, chunk_text in enumerate(text_chunks):
                    chunk = Document(
                        page_content=chunk_text,
                        metadata={
                            **doc.metadata,
                            "chunk_index": i,
                            "total_chunks": len(text_chunks)
                        }
                    )
                    chunks.append(chunk)

            except Exception as e:
                logger.warning(f"Error splitting document: {e}")
                # Use original document if splitting fails
                chunks.append(doc)

        return chunks

    def _create_vector_store(self, chunks: List[Document]):
        """
        Create ChromaDB vector store.

        Args:
            chunks: Document chunks to store
        """
        logger.info("Creating ChromaDB vector store...")

        try:
            # Create Chroma vector store with persistence
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.chroma_persist_directory,
                collection_metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )

            # Reset retriever
            self.retriever = None

            logger.info(f"Vector store created with {len(chunks)} chunks")

        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise

    def ask(self,
            query: str,
            k: int = 5,
            score_threshold: float = 0.2,
            use_memory: bool = True) -> Tuple[str, List[str]]:
        """
        Answer a query using the RAG pipeline.

        Args:
            query: User's question
            k: Number of documents to retrieve
            score_threshold: Minimum similarity score threshold
            use_memory: Whether to use conversation memory

        Returns:
            Tuple of (answer, source_references)

        Raises:
            ValueError: If no vector store exists
        """
        if not self.vector_store:
            raise ValueError("No vector store found. Please ingest documents first.")

        logger.info(f"Processing query: {query[:100]}...")

        try:
            # Preprocess query if Vietnamese
            if self.text_processor.is_vietnamese(query):
                processed_query = self.text_processor.preprocess(
                    query,
                    clean_text=False  # Don't over-clean queries
                )
            else:
                processed_query = query

            # Initialize retriever if needed
            if not self.retriever:
                self.retriever = self.vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": k}
                )

            # Retrieve relevant documents
            retrieved_docs = self.retriever.invoke(processed_query)

            if not retrieved_docs:
                response = "Tôi không tìm thấy thông tin liên quan trong tài liệu để trả lời câu hỏi của bạn."
                if use_memory:
                    self.memory.add_user_message(query)
                    self.memory.add_ai_message(response)
                return response, []

            # Format context
            context = "\n\n".join(doc.page_content for doc in retrieved_docs)

            # Get chat history if using memory
            chat_history = ""
            if use_memory:
                chat_history = self.memory.get_memory_context()

            # Prepare input
            formatted_input = {
                "context": context,
                "chat_history": chat_history,
                "question": query
            }

            # Build RAG chain
            chain = (
                RunnablePassthrough()
                | self.prompt
                | self.llm
                | StrOutputParser()
            )

            # Generate response
            logger.info("Generating response...")
            response = chain.invoke(formatted_input)

            # Update memory
            if use_memory:
                self.memory.add_user_message(query)
                self.memory.add_ai_message(response)

            # Extract sources
            sources = list(set([
                doc.metadata.get('source_file', 'Unknown')
                for doc in retrieved_docs
            ]))

            logger.info("Response generated successfully")
            return response, sources

        except Exception as e:
            logger.error(f"Error generating response: {e}", exc_info=True)
            error_msg = f"Đã xảy ra lỗi khi xử lý câu hỏi: {str(e)}"
            return error_msg, []

    def get_document_summary(self) -> str:
        """
        Get summary of ingested documents.

        Returns:
            Formatted summary string
        """
        if not self.documents:
            return "Chưa có tài liệu nào được tải lên."

        file_stats = {}
        total_chars = 0
        error_count = 0
        vietnamese_count = 0

        for doc in self.documents:
            if doc.metadata.get('error', False):
                error_count += 1
                continue

            source_file = doc.metadata.get('source_file', 'unknown')
            file_type = doc.metadata.get('file_type', 'unknown')
            is_vietnamese = doc.metadata.get('is_vietnamese', False)

            if is_vietnamese:
                vietnamese_count += 1

            if source_file not in file_stats:
                file_stats[source_file] = {
                    'type': file_type,
                    'chars': 0,
                    'is_vietnamese': is_vietnamese
                }

            file_stats[source_file]['chars'] += len(doc.page_content)
            total_chars += len(doc.page_content)

        summary = "**Tóm tắt tài liệu:**\n"
        summary += f"- Tổng số file: {len(file_stats)}\n"
        summary += f"- File hợp lệ: {len(file_stats)}\n"
        summary += f"- File tiếng Việt: {vietnamese_count}\n"
        if error_count > 0:
            summary += f"- File lỗi: {error_count}\n"
        summary += f"- Tổng nội dung: {total_chars:,} ký tự\n\n"
        summary += "**Chi tiết:**\n"

        for filename, info in file_stats.items():
            vn_marker = "🇻🇳 " if info['is_vietnamese'] else ""
            summary += f"- {vn_marker}{filename} ({info['type']}): {info['chars']:,} ký tự\n"

        return summary

    def clear(self):
        """Clear all data and reset the engine."""
        logger.info("Clearing RAG engine...")

        # Clear vector store
        if self.vector_store:
            del self.vector_store
        if self.retriever:
            del self.retriever

        self.vector_store = None
        self.retriever = None
        self.documents = []

        # Clear memory
        self.memory.clear_memory()

        # Remove persistent storage
        if os.path.exists(self.chroma_persist_directory):
            try:
                shutil.rmtree(self.chroma_persist_directory)
                logger.info("ChromaDB cleared successfully")
            except Exception as e:
                logger.warning(f"Could not clear ChromaDB: {e}")

        logger.info("RAG engine cleared")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get engine statistics.

        Returns:
            Dictionary with statistics
        """
        return {
            "embedding_model": self.embeddings.model_name,
            "device": self.embeddings.device,
            "embedding_dimension": self.embeddings.get_embedding_dimension(),
            "total_documents": len(self.documents),
            "chunk_size": self.config.get("chunk_size"),
            "chunk_overlap": self.config.get("chunk_overlap"),
            "vector_store_exists": self.vector_store is not None,
            "memory_messages": len(self.memory.memory.chat_memory.messages) if hasattr(self.memory, 'memory') else 0
        }
