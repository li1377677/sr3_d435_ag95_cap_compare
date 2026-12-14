# -*- coding: utf-8 -*-
"""Add the shared xCoreSDK package root for the copied vendor example."""
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
SDK_ROOT = PROJECT_DIR.parent / "repo" / "xcoresdk_python-v0.7.0"
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))
