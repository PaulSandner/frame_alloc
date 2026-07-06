"""Shared, schema-neutral plotting infrastructure.

Currently exposes the cell grading/value engine (`Grader`); a plotting script
binds it to its dataset once and every figure it draws then drops and grades
cells identically.
"""
from .grading import Grader

__all__ = ["Grader"]
