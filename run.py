"""Entry point for Enhanced RAG System."""

import sys
import subprocess
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def main():
    """Run the Streamlit application."""
    app_path = Path(__file__).parent / "src" / "ui" / "streamlit_app.py"

    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port=8501",
        "--server.address=0.0.0.0"
    ])


if __name__ == "__main__":
    main()
