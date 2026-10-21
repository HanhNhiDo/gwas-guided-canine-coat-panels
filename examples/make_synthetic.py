"""Source-tree wrapper for the packaged independent synthetic generator."""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.example_data import generate
if __name__=='__main__':
    generate(Path(__file__).parent/'synthetic')
