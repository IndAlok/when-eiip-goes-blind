"""Streamlit Community Cloud entry point.

Makes the src/ package importable, then runs the demo. The app itself lives
in src/eiipblind/demo_app.py. Deploy with main file streamlit_app.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import eiipblind.demo_app  # noqa: F401
