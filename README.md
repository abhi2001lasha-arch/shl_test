# SHL Assessment Recommender

Conversational agent that turns a hiring need into a shortlist of SHL assessments (Individual Test Solutions).
See [APPROACH.md](APPROACH.md) for the design (the API contract comes from SHL's starter repository).

## Run with Docker (same way the evaluator runs it)
```bash
git clone https://github.com/abhi2001lasha-arch/shl_test && cd shl_test
cp .env.example .env          # then fill OPENAI_API_KEY and OPENAI_BASE_URL in .env
docker build -t shl-recommender .
docker run --rm --env-file .env -p 8000:8000 shl-recommender
```
Open http://localhost:8000/ for a small test chat page, or call the API:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hiring a mid-level Java developer"}]}'
```

## Run locally with Python (3.11 or 3.12)
The app reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the environment (it does not read `.env` itself).
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
set -a && source .env && set +a                         # Windows: $env:OPENAI_API_KEY="..."; $env:OPENAI_BASE_URL="..."
uvicorn app.main:app --port 8000 --reload
```

## Layout
- `app/` – FastAPI service (`main.py`), agent (`agent.py`), prompts, hybrid retrieval, catalog, LLM client, test page (`static/`)
- `index/chroma/` – committed Chroma index; rebuild with `python scripts/build_index.py`
- `eval/` – `run_eval.py` (simulated-user replay, Recall@5) and `probes.py` (behaviour probes)
- `data/`, `sample_cases/` – catalog and sample traces from the starter repo

## Evaluate (with the service running)
```bash
python -m eval.probes --url http://localhost:8000
python -m eval.run_eval --url http://localhost:8000 --mode strict
./scripts/validate_submission.sh
```
