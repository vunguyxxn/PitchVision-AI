"""Deterministic standard-library evidence reports and bounded tactical Q&A."""
from .evidence import EvidenceClaim, extract_evidence_claims
from .analyst import AnalystAnswer, generate_tactical_report_markdown, answer_question

__all__ = ["EvidenceClaim", "extract_evidence_claims", "AnalystAnswer",
           "generate_tactical_report_markdown", "answer_question"]
