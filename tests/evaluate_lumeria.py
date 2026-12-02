"""
Evaluation du RAG sur le rapport d'exemple Lumeria (50 questions, jeu : tests/evaluation_dataset_lumeria.py).

Utilisation (a lancer par toi, avec ta cle dans .env) :
    python -m tests.evaluate_lumeria            # les 50 questions
    python -m tests.evaluate_lumeria --limit 10 # un essai rapide

Aucun LLM-juge : les scores sont calcules par des regles simples et reproductibles.
- recherche : une des pages attendues est-elle dans les passages retrouves ? (questions avec reponse)
- reponse   : tous les nombres de la reponse attendue sont-ils dans la reponse generee ?
- refus     : pour les questions sans reponse dans le document, le systeme dit-il qu'il ne sait pas,
              et n'invente-t-il aucun chiffre ?
Si chaque appel reseau met ~3 min (IPv6 casse sous Windows), lancer avec DOCSENSE_FORCE_IPV4=1.
Cout : environ 50 appels de generation + quelques embeddings (reste dans les quotas gratuits de Gemini).
Resultats : data/eval_results/lumeria_<date>.json et .md
"""
import argparse
import ast
import json
import re
import sys
import tempfile
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import os  # noqa: E402

if os.getenv("DOCSENSE_FORCE_IPV4") == "1":
    # Certains reseaux (IPv6 casse) font attendre ~3 min chaque connexion : on force l'IPv4.
    import httpx  # noqa: E402

    _orig_init = httpx.Client.__init__

    def _init_ipv4(self, *a, **k):
        if "transport" not in k and "mounts" not in k:
            k["transport"] = httpx.HTTPTransport(local_address="0.0.0.0")
        _orig_init(self, *a, **k)

    httpx.Client.__init__ = _init_ipv4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.evaluation_dataset_lumeria import LUMERIA_DATASET  # noqa: E402

REFUSAL_MARKERS = [
    "pas disponible", "ne figure pas", "pas mention", "n'est pas indique", "n'est pas precise",
    "pas d'information", "aucune information", "ne contient pas", "ne permet pas", "pas dans le document",
    "pas dans ce document", "ne trouve pas", "introuvable", "ne dispose pas", "pas abord",
    "n'apparait pas", "n'est pas fourni", "pas fournie", "pas communique", "pas present",
]


def _norm(s):
    s = unicodedata.normalize("NFD", (s or "").lower().replace("’", "'"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"(?<=\d)\.(?=\d)", ",", s)          # 8.9 -> 8,9
    s = re.sub(r"(?<=\d)[\s  ](?=\d{3}\b)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers(s):
    return re.findall(r"\d+(?:,\d+)?", _norm(s))


def make_sample_pdf(path):
    """Reutilise make_sample_pdf d'app.py sans importer Streamlit."""
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("SAMPLE_PAGES", "SAMPLE_TABLE"))
            or (isinstance(n, ast.FunctionDef) and n.name == "make_sample_pdf")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "app.py", "exec"), ns)
    ns["make_sample_pdf"](path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from src.pipeline import index_pdf, build_hybrid_retriever, ask

    tmp = Path(tempfile.mkdtemp()) / "Lumeria_rapport_annuel_2025_exemple.pdf"
    make_sample_pdf(tmp)
    vs, chunks, _tables, _meta = index_pdf(str(tmp))
    retriever = build_hybrid_retriever(vs, chunks)

    data = LUMERIA_DATASET[: args.limit] if args.limit else LUMERIA_DATASET
    rows = []
    for i, e in enumerate(data, 1):
        t0 = time.time()
        try:
            res = ask(retriever, e["question"], k=4, use_hybrid=True, use_reranking=True, retrieve_n=20)
            answer, srcs = res["answer"], res["sources"]
            err = None
        except Exception as ex:  # quota, reseau...
            answer, srcs, err = "", [], str(ex)
        pages = sorted({s.metadata.get("page") for s in srcs})
        a = _norm(answer)
        row = {"i": i, "question": e["question"], "category": e["category"], "difficulty": e["difficulty"],
               "answer": answer, "pages_retrieved": pages, "error": err, "seconds": round(time.time() - t0, 1)}
        if e["category"] == "anti_hallucination":
            refused = any(m in a for m in REFUSAL_MARKERS)
            invented = [n for n in numbers(answer) if n not in {"2023", "2024", "2025", "2026"}] if not refused else []
            row.update(kind="refus", ok=bool(refused and not invented), refused=refused, invented_numbers=invented)
        else:
            want = [n for n in dict.fromkeys(numbers(e["expected_answer"]))]
            if not want:  # reponse purement textuelle : mots-cles de la reponse attendue
                kw = re.findall(r"[a-z]{4,}", _norm(e["expected_answer"]))
                ans_ok = bool(kw) and sum(w in a for w in kw) / len(kw) >= 0.6
            else:
                ans_ok = all(n in a for n in want)
            hit = any(p in pages for p in e["expected_pages"])
            row.update(kind="reponse", ok=bool(ans_ok), retrieval_hit=hit, expected_numbers=want)
        rows.append(row)
        print(f"[{i}/{len(data)}] {e['category']:<20} {'OK ' if row['ok'] else 'KO '} {e['question'][:60]}")
        time.sleep(1.5)

    def rate(sel):
        sel = list(sel)
        return (sum(1 for r in sel if r["ok"]) / len(sel)) if sel else None

    ans = [r for r in rows if r["kind"] == "reponse"]
    ref = [r for r in rows if r["kind"] == "refus"]
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_questions": len(rows),
        "answer_accuracy": rate(ans),
        "retrieval_hit_rate": (sum(1 for r in ans if r["retrieval_hit"]) / len(ans)) if ans else None,
        "refusal_accuracy": rate(ref),
        "by_category": {c: rate(r for r in rows if r["category"] == c) for c in sorted({r["category"] for r in rows})},
        "errors": sum(1 for r in rows if r["error"]),
    }
    out = ROOT / "data" / "eval_results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    (out / f"lumeria_{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f} %"
    md = [f"# Evaluation Lumeria ({summary['date']})", "",
          f"- Questions : {summary['n_questions']} (erreurs d'appel : {summary['errors']})",
          f"- Bonne reponse (questions avec reponse) : {pct(summary['answer_accuracy'])}",
          f"- Bon passage retrouve : {pct(summary['retrieval_hit_rate'])}",
          f"- Refus correct, sans invention (questions sans reponse) : {pct(summary['refusal_accuracy'])}", "",
          "| Categorie | Reussite |", "|---|---|"]
    md += [f"| {c} | {pct(v)} |" for c, v in summary["by_category"].items()]
    md += ["", "Echecs :"] + [f"- Q{r['i']} ({r['category']}) {r['question']}" for r in rows if not r["ok"]]
    (out / f"lumeria_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
