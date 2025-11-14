"""Enhanced embeddings with GPU support and Vietnamese optimization.

This module provides embedding functionality with:
- Automatic GPU detection and utilization
- Fallback to CPU if GPU unavailable
- Support for Vietnamese-optimized models
- Error handling and logging
"""

import logging
from typing import List, Optional
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EnhancedEmbeddings:
    """
    Enhanced embedding class with GPU support and Vietnamese optimization.

    This class wraps SentenceTransformer with:
    - Automatic GPU/CPU device selection
    - Better error handling
    - Vietnamese model recommendations
    - Performance optimization
    """

    # Recommended models for Vietnamese (in order of preference)
    VIETNAMESE_MODELS = [
        "keepitreal/vietnamese-sbert",  # Specialized Vietnamese model
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # Good multilingual
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # Faster multilingual
        "intfloat/multilingual-e5-base",  # Good for Vietnamese
    ]

    # Fallback models
    DEFAULT_MODELS = [
        "all-MiniLM-L6-v2",  # Fast, general purpose
        "all-mpnet-base-v2",  # Better quality, slower
    ]

    def __init__(self,
                 model_name: Optional[str] = None,
                 device: Optional[str] = None,
                 normalize_embeddings: bool = True,
                 prefer_vietnamese: bool = True):
        """
        Initialize embeddings with GPU support.

        Args:
            model_name: Name of the SentenceTransformer model.
                       If None, will auto-select best Vietnamese model
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            normalize_embeddings: Whether to normalize embeddings to unit length
            prefer_vietnamese: If True, prefer Vietnamese-optimized models
        """
        self.normalize_embeddings = normalize_embeddings

        # Auto-detect device if not specified
        if device is None:
            self.device = self._detect_device()
        else:
            self.device = device

        logger.info(f"Using device: {self.device}")

        # Select model
        if model_name is None:
            model_name = self._select_best_model(prefer_vietnamese)

        self.model_name = model_name

        # Load model
        self.model = self._load_model(model_name)

        logger.info(f"Embeddings initialized with model: {self.model_name}")
        if self.device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    def _detect_device(self) -> str:
        """
        Detect available device (CUDA GPU or CPU).

        Returns:
            'cuda' if GPU available, else 'cpu'
        """
        if torch.cuda.is_available():
            # Check if GPU is actually usable
            try:
                torch.cuda.init()
                device_count = torch.cuda.device_count()
                logger.info(f"CUDA available with {device_count} GPU(s)")
                return "cuda"
            except Exception as e:
                logger.warning(f"CUDA detected but not usable: {e}")
                return "cpu"
        else:
            logger.info("CUDA not available, using CPU")
            return "cpu"

    def _select_best_model(self, prefer_vietnamese: bool) -> str:
        """
        Select the best available model.

        Args:
            prefer_vietnamese: Whether to prefer Vietnamese models

        Returns:
            Model name
        """
        if prefer_vietnamese:
            # Try Vietnamese models first
            for model in self.VIETNAMESE_MODELS:
                try:
                    # Quick test to see if model is available
                    logger.info(f"Checking availability of {model}...")
                    # We'll try to load it in _load_model, just return the first one
                    return model
                except Exception as e:
                    logger.debug(f"Model {model} not immediately available: {e}")
                    continue

        # Fallback to default models
        return self.VIETNAMESE_MODELS[0] if prefer_vietnamese else self.DEFAULT_MODELS[0]

    def _load_model(self, model_name: str) -> SentenceTransformer:
        """
        Load the SentenceTransformer model with error handling.

        Args:
            model_name: Name of the model to load

        Returns:
            Loaded SentenceTransformer model

        Raises:
            RuntimeError: If no model could be loaded
        """
        # Try to load the specified model
        try:
            logger.info(f"Loading model: {model_name}")
            model = SentenceTransformer(
                model_name,
                device=self.device,
                trust_remote_code=True
            )
            logger.info(f"Successfully loaded {model_name}")
            return model
        except Exception as e:
            logger.error(f"Failed to load {model_name}: {e}")

            # Try Vietnamese models as fallback
            logger.info("Attempting fallback models...")
            for fallback_model in self.VIETNAMESE_MODELS + self.DEFAULT_MODELS:
                if fallback_model == model_name:
                    continue  # Skip the one we just tried

                try:
                    logger.info(f"Trying fallback model: {fallback_model}")
                    model = SentenceTransformer(
                        fallback_model,
                        device=self.device,
                        trust_remote_code=True
                    )
                    logger.warning(f"Loaded fallback model: {fallback_model}")
                    self.model_name = fallback_model  # Update model name
                    return model
                except Exception as fallback_error:
                    logger.debug(f"Fallback {fallback_model} failed: {fallback_error}")
                    continue

            # If all fallbacks failed
            raise RuntimeError(
                f"Could not load any embedding model. Last error: {e}"
            )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embeddings (each embedding is a list of floats)

        Raises:
            ValueError: If texts is empty
            RuntimeError: If embedding fails
        """
        if not texts:
            raise ValueError("Cannot embed empty text list")

        try:
            logger.debug(f"Embedding {len(texts)} documents...")

            embeddings = self.model.encode(
                texts,
                convert_to_tensor=False,
                show_progress_bar=len(texts) > 10,  # Show progress for large batches
                normalize_embeddings=self.normalize_embeddings,
                device=self.device,
            )

            # Convert to list of lists
            if isinstance(embeddings, torch.Tensor):
                embeddings = embeddings.cpu().numpy()

            result = embeddings.tolist()

            logger.debug(f"Successfully embedded {len(texts)} documents")
            return result

        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise RuntimeError(f"Failed to embed documents: {e}")

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query.

        Args:
            text: Query text to embed

        Returns:
            Embedding vector as list of floats

        Raises:
            ValueError: If text is empty
            RuntimeError: If embedding fails
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        try:
            logger.debug("Embedding query...")

            embedding = self.model.encode(
                [text],
                convert_to_tensor=False,
                show_progress_bar=False,
                normalize_embeddings=self.normalize_embeddings,
                device=self.device,
            )

            # Convert to list
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().numpy()

            result = embedding[0].tolist()

            logger.debug("Successfully embedded query")
            return result

        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise RuntimeError(f"Failed to embed query: {e}")

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.

        Returns:
            Embedding dimension
        """
        return self.model.get_sentence_embedding_dimension()

    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "embedding_dimension": self.get_embedding_dimension(),
            "normalize_embeddings": self.normalize_embeddings,
            "max_seq_length": self.model.max_seq_length,
        }

    def to(self, device: str):
        """
        Move model to specified device.

        Args:
            device: Device to move to ('cuda' or 'cpu')
        """
        self.device = device
        self.model = self.model.to(device)
        logger.info(f"Model moved to {device}")


def create_embeddings(model_name: Optional[str] = None,
                     device: Optional[str] = None,
                     prefer_vietnamese: bool = True) -> EnhancedEmbeddings:
    """
    Factory function to create embeddings instance.

    Args:
        model_name: Model name (None for auto-select)
        device: Device to use (None for auto-detect)
        prefer_vietnamese: Prefer Vietnamese-optimized models

    Returns:
        EnhancedEmbeddings instance
    """
    return EnhancedEmbeddings(
        model_name=model_name,
        device=device,
        prefer_vietnamese=prefer_vietnamese
    )
