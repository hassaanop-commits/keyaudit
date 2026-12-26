"""keyaudit: find wrong answer keys in multiple-choice benchmarks from model predictions."""

from .core import AuditResult, Item, ItemResult, audit, rescore
from .io import import_mmlu_pro, load_items, load_predictions

__all__ = [
    "AuditResult",
    "Item",
    "ItemResult",
    "audit",
    "rescore",
    "import_mmlu_pro",
    "load_items",
    "load_predictions",
]
__version__ = "0.1.0"
