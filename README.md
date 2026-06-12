# Lethe AI service

Pipeline d'anonymisation de documents (PDF, DOCX, XLSX, CSV) du SaaS
[Lethe](https://lethe.kaizenic.fr) : extraction texte + coordonnées,
détection multi-méthodes (règles déterministes françaises validées — Luhn,
mod-97, clé NIR —, NER Presidio/spaCy), fusion des spans, et **caviardage
irréversible** par format avec mise en page préservée.

**Zero-retention** : aucune écriture disque, tous les buffers en mémoire
(`io.BytesIO`) ; une fixture pytest fait échouer tout test qui écrirait du
contenu utilisateur sur disque. Les journaux ne contiennent jamais de valeurs
détectées — uniquement des hachés SHA-256, des compteurs et des durées ; les
termes fournis par l'utilisateur (`custom_terms`, `excluded_values`) ne sont
jamais journalisés, y compris dans les erreurs de validation.

> **Dépôt miroir** : ce dépôt publie le code source correspondant à chaque
> version déployée (un commit taggé par release). Le développement a lieu
> dans un dépôt privé — les pull requests ne sont pas mergées ici ;
> signalements et suggestions bienvenus via les issues.

## Licence

Ce microservice est publié sous **GNU AGPL v3** (voir [LICENSE](LICENSE)),
car il utilise [PyMuPDF](https://pymupdf.readthedocs.io/) (AGPL-3.0). Le code
publié correspond à la version déployée du service.

Le reste de la plateforme Lethe (backend, frontend, infrastructure) est un
logiciel propriétaire distinct qui communique avec ce service par HTTP.
« Lethe » est une marque de Kaizenic ; cette licence couvre le code, pas la
marque. Le modèle spaCy `fr_core_news_lg` est sous licence LGPL-LR.

## Démarrage local

```bash
uv sync
uv run uvicorn lethe_ai.main:app --reload --port 8000
curl http://localhost:8000/health
```

Le NER (Presidio + spaCy) est optionnel : `uv sync --extra presidio` puis
`LETHE_ENABLE_PRESIDIO=true`. Sans lui, seule la couche déterministe tourne.

## Tests

```bash
uv run pytest          # tests unitaires + intégration + golden corpus
uv run ruff check && uv run ruff format --check
uv run mypy src/
```

## Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `LETHE_INTERNAL_TOKEN` | `dev-internal-token` | Header `X-Internal-Token` exigé par /detect, /preview et /redact |
| `LETHE_ENABLE_PRESIDIO` | `false` | Active la couche NER (Presidio + spaCy) |
| `LETHE_ENABLE_PRIVACY_FILTER` | `false` | Active le token-classifier HF |
| `LETHE_PRIVACY_FILTER_MODEL` | `openai/privacy-filter` | Modèle HF chargé au lifespan |
| `LETHE_SPACY_MODEL` | `fr_core_news_lg` | Modèle spaCy pour Presidio FR |
| `LETHE_MAX_FILE_SIZE_BYTES` | `52428800` | Limite dure (50 MB) |
| `LETHE_MIN_CONFIDENCE` | `0.5` | Filtre des spans détectés |
| `LETHE_MAX_CONCURRENT_PIPELINES` | `2` | Admission control (503 + Retry-After au-delà) |
