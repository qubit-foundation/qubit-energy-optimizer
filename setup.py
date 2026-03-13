"""Setup configuration for qubit-energy-optimizer."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="qubit-energy-optimizer",
    version="0.1.0",
    author="Qubit Foundation",
    author_email="dev@qubit.energy",
    description="Optimization algorithms for energy management and scheduling",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/qubit-foundation/qubit-energy-optimizer",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "scipy": ["scipy>=1.9.0"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "ruff>=0.1.0",
            "mypy>=1.0.0",
        ],
    },
)
