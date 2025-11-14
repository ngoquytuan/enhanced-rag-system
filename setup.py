"""Setup configuration for Enhanced RAG System."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="enhanced-rag-system",
    version="2.0.0",
    description="Enhanced RAG System optimized for Vietnamese with GPU support",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Enhanced RAG Team",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.29.0",
        "streamlit-chat>=0.1.1",
        "langchain>=0.1.0",
        "langchain-community>=0.0.10",
        "langchain-core>=0.1.0",
        "langchain-groq>=0.0.1",
        "langchain-google-genai>=0.0.5",
        "langchain-openai>=0.0.5",
        "chromadb==1.0.0",
        "sentence-transformers>=2.2.2",
        "torch>=2.0.0",
        "pypdf>=3.17.0",
        "python-docx>=1.1.0",
        "unstructured[html,md]>=0.11.0",
        "python-dotenv>=1.0.0",
        "chardet>=5.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
        "gpu": [
            "nvidia-ml-py3>=7.352.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "enhanced-rag=run:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
