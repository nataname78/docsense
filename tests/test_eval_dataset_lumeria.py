"""Verifie la coherence du jeu Lumeria avec le PDF d'exemple, sans appel d'API ni LLM.

Les faits attendus doivent etre dans le document, a la page indiquee ; les termes 'absents' ne doivent pas y etre.
"""
import ast
import re
import unicodedata
from pathlib import Path

import pytest

from tests.evaluation_dataset_lumeria import LUMERIA_DATASET

ROOT = Path(__file__).resolve().parent.parent


def _norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def _load_sample():
    """Lit SAMPLE_PAGES et SAMPLE_TABLE dans app.py sans importer Streamlit."""
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("SAMPLE_PAGES", "SAMPLE_TABLE"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    pages = []
    for i, blocks in enumerate(vals["SAMPLE_PAGES"]):
        text = " ".join(t for t, _ in blocks if t)
        if i == len(vals["SAMPLE_PAGES"]) - 1:
            text += " " + " ".join(" ".join(row) for row in vals["SAMPLE_TABLE"])
        pages.append(_norm(text))
    return pages


PAGES = _load_sample()
ALL = " ".join(PAGES)


def test_dataset_size_and_categories():
    assert len(LUMERIA_DATASET) >= 50
    assert sum(1 for e in LUMERIA_DATASET if e["category"] == "anti_hallucination") >= 10


@pytest.mark.parametrize("entry", LUMERIA_DATASET, ids=[f"q{i+1}" for i in range(len(LUMERIA_DATASET))])
def test_entry_consistent_with_document(entry):
    for fact in entry["facts"]:
        assert _norm(fact) in ALL, f"fait introuvable dans le document : {fact!r}"
        if entry["expected_pages"] and entry["category"] not in ("calcul", "paraphrase"):
            assert any(_norm(fact) in PAGES[p - 1] for p in entry["expected_pages"]), (
                f"fait {fact!r} absent des pages {entry['expected_pages']}")
    for term in entry["absent_terms"]:
        assert _norm(term) not in ALL, f"terme cense etre absent, present dans le document : {term!r}"
    if entry["category"] == "anti_hallucination":
        assert entry["expected_pages"] == []
