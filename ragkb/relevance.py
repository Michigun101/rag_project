"""Оценка качества retrieval"""
from .config import MIN_SIMILARITY


def filter_hits(hits, min_similarity=MIN_SIMILARITY):
    """Делит фрагменты на релевантные и слабые"""
    relevant, weak = [], []
    for hit in hits:
        if hit.similarity is not None and hit.similarity >= min_similarity:
            relevant.append(hit)
        else:
            weak.append(hit)
    return tuple(relevant), tuple(weak)
