# MedlinePlus Health Bot

**Can retrieval make an answer worse?** In my original 20-question evaluation, the no-retrieval setting outscored the baseline under model-assisted grading. I added local search and an experimental hybrid mode so the retrieval step can be inspected separately.

## Try it without an API key

Python 3.11+, no installation needed for these commands.

```sh
python retrieval.py "A1C"
python retrieval.py
python -m unittest
```

The first command returns source titles and links. The second reports the expected source title in the top three for **14 of 17 labeled questions**. Three questions lack a target title. This small in-sample check measures retrieval only. It cannot establish answer correctness or clinical safety.

| Mode | What happens | Access |
|---|---|---|
| Local sources | Title-weighted BM25 keyword ranking with links to MedlinePlus | Offline search, no token |
| Hybrid chat | Reciprocal rank fusion combines BM25 and Chroma candidates before generation | NRP |
| Vector chat | Original embedding-based search and optional answer revision | NRP |

Hybrid is new and has not been independently evaluated. The original 420 answers predate it. Local mode does not send queries to an LLM. Chat transmits the question and recent conversation to NRP. Do not enter personal health information. The source snapshot can age. Consult the linked current sources.

This is an educational health information prototype, not a diagnostic tool. A numbered citation check confirms only that cited document numbers exist; it does **not** prove that the answer is medically correct or supported by the cited passage.

## Stack and architecture

- Python, Streamlit, ChromaDB, and the OpenAI compatible client
- NRP `gpt-oss` chat and `qwen3-embedding` models through the course NRP endpoint
- Embedded MedlinePlus summaries in `corpus.py`; Chroma index built on first chat launch and cached locally
- Retrieval → source constrained draft → optional model review and revision → citation format check

## Run locally

Use Python 3.11 or a compatible version. For chat only, obtain an NRP token from the [NRP token page](https://nrp.ai/llmtoken). The NRP service must be available to your account.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional for chat: set NRP_API_KEY in your shell
bash run.sh
```

Open `http://127.0.0.1:8502`. The first chat launch embeds 1,013 documents and can take time and incur service usage. Never commit a token or `.env` file. The course helper also checks `~/persistent/.env`, which may take precedence over the environment variable.

## Evaluation

The saved coursework evaluation contains **420 responses**: 20 questions across seven settings and three runs per setting. The settings vary temperature, retrieval count, prompt length, retrieval, and reflection. `eval.ipynb`, `eval_questions.json`, `evaluation_runs.jsonl`, `review_scores.csv`, `scoring_audit.jsonl`, and `results_summary.csv` preserve the setup and outputs. See `report.pdf` for the original analysis.

| Setting | Mean assisted accuracy | Sample SD |
| --- | ---: | ---: |
| Baseline | 60.0% | 8.66 pp |
| Brief prompt | 65.0% | 13.23 pp |
| No reflection | 48.33% | 2.89 pp |
| No retrieval | 88.33% | 2.89 pp |

**Interpretation:** These scores were produced with model assisted grading; the 420 answers were not independently human graded. The no retrieval setting scored highest under this rubric, so the results do not establish that retrieval improved answer quality. They also do not measure clinical safety. Treat the comparisons as exploratory. Review the scoring records and manually audit a representative sample before making stronger claims.

## Repository contents

- `app.py`: interface, retrieval modes, prompts, and response checks
- `retrieval.py`: local ranking, rank fusion and offline benchmark
- `corpus.py`: original summaries extracted unchanged from app.py
- `coursekit.py`: NRP API client wrapper used by the coursework
- `eval.ipynb` and evaluation data: saved experiment and grading records
- `report.pdf`: original course report

The 92 MB edited demo video is intentionally left out of the repository package. A smaller hosted demo or short GIF could be linked here after review. The original project was based on an earlier homework app; the code and analysis should be represented as coursework, with any collaborators or assistance disclosed accurately.

## Data and provenance

The corpus contains MedlinePlus summaries with source URLs embedded alongside each record. MedlinePlus is a service of the U.S. National Library of Medicine. Check the [MedlinePlus reuse guidance](https://medlineplus.gov/about/usingcontent/) before redistributing the embedded text. No separate software license is included until ownership and course requirements are confirmed.

Patrick Taylor · individual IU course project. The public search modes and regression tests were added with AI coding assistance.
