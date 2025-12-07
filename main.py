"""
Main entry point for the cirrhosis survival prediction project.
Run this script from the project root directory.
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Now import from src package
from src.train import main

if __name__ == "__main__":
    main()

