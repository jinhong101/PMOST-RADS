"""Filesystem roots supplied by the repository command-line entry point."""
import os
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent


def data_root():
    return Path(os.environ["PMOST_DATA_DIR"]).resolve()


def output_root():
    return Path(os.environ["PMOST_OUTPUT_DIR"]).resolve()
