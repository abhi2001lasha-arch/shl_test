# SHL Assessment Recommender

Conversational agent that turns a hiring need into a shortlist of SHL assessments (Individual Test Solutions).
See [APPROACH.md](APPROACH.md) for the design (the API contract comes from SHL's starter repository).

## Run
```bash
cp .env.example .env   # fill OPENAI_API_KEY and OPENAI_BASE_URL
docker build -t shl-recommender . && docker run --env-file .env -e PORT=8000 -p 8000:8000 shl-recommender
# or locally: pip install -r requirements.txt && uvicorn app.main:app --port 8000
```

## Layout
- `app/` – FastAPI service (`main.py`), agent (`agent.py`), prompts, hybrid retrieval, catalog, LLM client
- `index/chroma/` – committed Chroma index; rebuild with `python scripts/build_index.py`
- `eval/` – `run_eval.py` (simulated-user replay, Recall@5) and `probes.py` (behaviour probes)
- `data/`, `sample_cases/` – catalog and sample traces from the starter repo

## Evaluate
```bash
python -m eval.run_eval --url http://localhost:8000 --mode strict
python -m eval.probes --url http://localhost:8000
./scripts/validate_submission.sh
```
