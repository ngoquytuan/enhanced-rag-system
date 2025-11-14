"""Configuration management utilities."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Configuration manager for the RAG system.

    Handles loading, validation, and access to configuration settings.
    """

    DEFAULT_CONFIG = {
        "embedding_model": "keepitreal/vietnamese-sbert",
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chroma_persist_directory": "chroma_db",
        "pipeline": "enhanced_rag",
        "prompt_template": None,  # Will be loaded from prompt.json if available
    }

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to config JSON file. If None, looks for config.json
        """
        self.config_path = config_path or "config/config.json"
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from file or use defaults.

        Returns:
            Configuration dictionary
        """
        config = self.DEFAULT_CONFIG.copy()

        # Try to load from file
        if Path(self.config_path).exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    file_config = json.load(f)
                    config.update(file_config)
                    logger.info(f"Configuration loaded from {self.config_path}")
            except Exception as e:
                logger.error(f"Error loading config from {self.config_path}: {e}")
                logger.info("Using default configuration")
        else:
            # Check old location for backward compatibility
            old_path = "config.json"
            if Path(old_path).exists():
                try:
                    with open(old_path, 'r', encoding='utf-8') as f:
                        file_config = json.load(f)
                        config.update(file_config)
                        logger.info(f"Configuration loaded from {old_path} (legacy location)")
                except Exception as e:
                    logger.error(f"Error loading config from {old_path}: {e}")

        # Load prompt template if not in config
        if config.get("prompt_template") is None:
            config["prompt_template"] = self._load_prompt_template()

        # Validate config
        self._validate_config(config)

        return config

    def _load_prompt_template(self) -> Optional[str]:
        """
        Load prompt template from prompt.json.

        Returns:
            Prompt template string or None
        """
        # Try new location first
        prompt_paths = ["config/prompt.json", "prompt.json"]

        for path in prompt_paths:
            if Path(path).exists():
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        prompt_config = json.load(f)
                        template = prompt_config.get("prompt_template")
                        if template:
                            logger.info(f"Prompt template loaded from {path}")
                            return template
                except Exception as e:
                    logger.warning(f"Error loading prompt from {path}: {e}")

        logger.info("No prompt template found, will use default")
        return None

    def _validate_config(self, config: Dict[str, Any]):
        """
        Validate configuration values.

        Args:
            config: Configuration dictionary

        Raises:
            ValueError: If configuration is invalid
        """
        # Validate chunk_size
        chunk_size = config.get("chunk_size")
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError(f"Invalid chunk_size: {chunk_size}")

        # Validate chunk_overlap
        chunk_overlap = config.get("chunk_overlap")
        if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
            raise ValueError(f"Invalid chunk_overlap: {chunk_overlap}")

        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})")

        # Validate embedding_model
        embedding_model = config.get("embedding_model")
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError(f"Invalid embedding_model: {embedding_model}")

        logger.info("Configuration validated successfully")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.

        Args:
            key: Configuration key
            default: Default value if key not found

        Returns:
            Configuration value
        """
        return self.config.get(key, default)

    def get_all(self) -> Dict[str, Any]:
        """
        Get all configuration.

        Returns:
            Complete configuration dictionary
        """
        return self.config.copy()

    def set(self, key: str, value: Any):
        """
        Set configuration value (runtime only, not persisted).

        Args:
            key: Configuration key
            value: Configuration value
        """
        self.config[key] = value
        logger.debug(f"Configuration updated: {key} = {value}")

    def save(self, path: Optional[str] = None):
        """
        Save current configuration to file.

        Args:
            path: Path to save to (uses self.config_path if None)
        """
        save_path = path or self.config_path

        try:
            # Create directory if needed
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)

            # Don't save prompt_template to config.json
            config_to_save = {
                k: v for k, v in self.config.items()
                if k != "prompt_template"
            }

            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(config_to_save, f, indent=2, ensure_ascii=False)

            logger.info(f"Configuration saved to {save_path}")

        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
            raise
