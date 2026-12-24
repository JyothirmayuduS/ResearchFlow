"""Compatibility imports: production and benchmark share the same claim screens."""
from app.claim_screen import causal_overclaim, feasibility_overclaim, novel_literal_spans

__all__ = ["causal_overclaim", "feasibility_overclaim", "novel_literal_spans"]
