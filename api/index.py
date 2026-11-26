"""Vercel Serverless Function entry point for Brain MRI Image Restoration webapp."""
import sys
from pathlib import Path

# Ensure project root is in sys.path so webapp and src modules are resolvable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import Flask app instance
from webapp.app import app

# Vercel's Python runtime directly detects the 'app' WSGI object
