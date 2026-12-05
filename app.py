"""Streamlit Community Cloud and local entry point."""
from pathlib import Path
import sys, runpy
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'dashboard'))
runpy.run_path(str(root/'dashboard/app.py'),run_name='__main__')
