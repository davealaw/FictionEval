#!/usr/bin/env python3
"""
Setup script for fictionEval - LM Studio Story Evaluation Benchmark
"""

from setuptools import setup, find_packages
import os

# Read the README file for long description
def read_readme():
    try:
        with open("README.md", "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return "LM Studio Story Evaluation Benchmark - A comprehensive benchmarking tool for evaluating creative writing capabilities of local LLMs."

# Read requirements
def read_requirements():
    try:
        with open("requirements.txt", "r", encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip() and not line.startswith("#")]
    except FileNotFoundError:
        return [
            "lmstudio>=0.2.0",
            "openai>=1.0.0",
            "tqdm>=4.64.0",
            "pandas>=1.5.0",
            "matplotlib>=3.5.0",
            "seaborn>=0.12.0",
            "datasets>=2.0.0",
        ]

setup(
    name="fictioneval",
    version="1.2.1",
    author="Dave A. Law",
    description="LM Studio Story Evaluation Benchmark - Comprehensive LLM creative writing assessment",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/fictioneval",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/fictioneval/issues",
        "Source": "https://github.com/yourusername/fictioneval",
        "Documentation": "https://github.com/yourusername/fictioneval/blob/main/README.md",
    },
    packages=find_packages(exclude=["tests*", "archive*", "output*", "logs*"]),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Testing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "pytest-mock>=3.10.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=1.0.0",
        ],
        "test": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "pytest-mock>=3.10.0",
            "psutil>=5.9.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "fictioneval=story_pipeline:main",
            "fictioneval-enhanced=story_pipeline_enhanced:main",
            "fictioneval-batch=batch_story_runner:main",
        ],
    },
    include_package_data=True,
    package_data={
        "config": ["*.json", "*.yaml"],
        "data": ["*.jsonl"],
        "scripts": ["*.py", "*.sh"],
    },
    zip_safe=False,
)
