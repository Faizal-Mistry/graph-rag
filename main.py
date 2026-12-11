"""Entry point:  python main.py --help"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# neo4j-graphrag warns that GraphRAG.search's return_context default will
# change in 2.0; we always pass it explicitly.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="neo4j_graphrag")

from graphrag_app.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
