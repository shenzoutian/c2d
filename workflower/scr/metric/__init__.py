"""The single post-run evaluator; it never re-enters inference or publication."""
from .end_to_end import evaluate_run

__all__=['evaluate_run']
