# Installs the Python packages the project needs:  pip install -e .
# The code itself is run as scripts/notebooks from the Code/ folders (see README.md).
from setuptools import setup

with open("requirements.txt") as f:
    reqs = [line.split("#")[0].strip() for line in f]
    reqs = [r for r in reqs if r]

setup(
    name="ece253-barcode-reading",
    version="1.0",
    description="ECE 253 final project: barcode reading under curvature, motion blur and low light",
    author="Tarunika Ponnusamy, Nisha Kumar, Nishant Amit Sahasrabudhe",
    python_requires=">=3.9",
    install_requires=reqs,
    py_modules=[],
)
