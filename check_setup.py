"""Quick sanity check that the virtual environment is set up correctly."""

import importlib.metadata
import sys

packages = [
    "langchain",
    "langchain-openai",
    "langchain-community",
    "python-dotenv",
    "jupyter",
]

print(f"Python: {sys.version.split()[0]}")
for package in packages:
    print(f"{package}: {importlib.metadata.version(package)}")
print("All packages are installed.")
