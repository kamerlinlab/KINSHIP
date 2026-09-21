"""Setup script for KINSHIP package."""

from setuptools import Extension, find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

ext_modules = []
try:
    from Cython.Build import cythonize
    import numpy as np

    ext_modules = cythonize(
        [
            Extension(
                "kinship.contacts.fast._score_pairs",
                ["kinship/contacts/fast/_score_pairs.pyx"],
                include_dirs=[np.get_include()],
                optional=True,
            )
        ],
        language_level=3,
    )
except ImportError:
    pass

setup(
    name="kinship",
    version="0.1.0",
    author="Dariia Yehorova, Alfie-Louise R. Brownless, Rory M. Crean",
    author_email="dyehorova3@gatech.edu",
    description="A unified package for analyzing protein interaction networks (KIN and KIF)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/abrownless1/KINSHIP",
    packages=find_packages(),
    ext_modules=ext_modules,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "networkx>=2.6.0",
        "MDAnalysis>=2.4.0",
        "biopython>=1.79",
        "scikit-learn>=1.3.0",
        "joblib>=1.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.12",
            "black>=21.0",
            "flake8>=3.9",
            "cython>=3.0",
        ],
        "fast": [
            "cython>=3.0",
        ],
    },
)
