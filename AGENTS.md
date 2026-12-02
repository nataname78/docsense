# AGENTS.md

Consignes pour les assistants de code (Copilot, Claude Code, Codex...) qui travaillent sur DocSense.

## Le projet en bref
DocSense est un agent d'analyse documentaire (RAG) : on pose une question sur un PDF, il répond avec la page source, ou refuse quand l'information n'est pas dans le document.
Recherche hybride BM25 + FAISS, reranking cross-encoder, LLM Gemini (défaut) ou Mistral, interface Streamlit.

## Commandes
```bash
pip install -r requirements.txt
cp .env.example .env            # puis renseigner LLM_API_KEY
streamlit run app.py            # application sur http://localhost:8501
python -m pytest --ignore=tests/test_api.py   # tests, sans appel d'API (c'est ce que lance la CI)
python -m tests.evaluate_lumeria              # évaluation sur 50 questions
docker compose up               # lancement via Docker (nécessite un fichier .env)
```

## Organisation
- `src/` : modules métier (ingestion, chunking, embeddings, retrieval, reranker, generation, agent ReAct, anti-hallucination)
- `prompts/` : prompts externalisés en fichiers texte ; les modifier là, pas dans le code
- `tests/` : tests pytest et scripts d'évaluation
- `data/` : PDF, index et caches (ignoré par git)

## Règles à respecter
- Ne jamais commiter de clé API ni de fichier `.env`.
- Les tests de la CI ne doivent appeler aucune API : toute dépendance à un LLM se simule ou se met dans un script d'évaluation à part.
- Une modification de la recherche, du reranking ou des prompts doit être suivie d'un `python -m tests.evaluate_lumeria` ; ne pas annoncer d'amélioration sans chiffres avant/après.
- Garder le comportement de refus : si la réponse n'est pas dans les documents, DocSense le dit au lieu d'inventer. Ne pas assouplir les prompts anti-hallucination sans mesurer l'effet sur les 13 questions sans réponse.
- Changer de fournisseur d'embeddings impose de supprimer `data/indexes/` (vecteurs de tailles différentes).
- Le README annonce des chiffres mesurés : s'ils changent, les mettre à jour avec la date et la méthode.
- Code et commentaires en français, comme le reste du projet.
