"""Make the project root importable when running pytest from it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
