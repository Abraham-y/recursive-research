"""Research Frontier Miner — see spec.md."""

__version__ = "0.1.0"

# Load .env before any submodule reads os.environ (config.py reads model ids
# and embed settings at import time).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv not installed; env must be set in the shell
    pass
