from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent

setup(
    name="bls-oacnns",
    version="0.1.0",
    description="Broad-learning OA-CNNs for efficient 3D semantic segmentation",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/kayyds/BLS-OACNNs",
    license="MIT",
    packages=find_packages(exclude=("tests", "tests.*")),
    python_requires=">=3.10",
    install_requires=[
        "addict>=2.4",
        "einops>=0.7",
        "numpy>=1.24,<3",
        "packaging>=23",
        "PyYAML>=6",
        "regex>=2023.0",
        "scipy>=1.10",
        "tensorboardX>=2.6",
        "termcolor>=2.3",
        "timm>=1.0",
        "torch-geometric>=2.5,<3",
        "tqdm>=4.66",
        "yapf>=0.40",
    ],
)
