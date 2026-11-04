"""Compatibility shim.

Project metadata lives in ``pyproject.toml``; this file only keeps
``python setup.py ...`` invocations working with older tooling.
"""

from setuptools import setup

setup()
