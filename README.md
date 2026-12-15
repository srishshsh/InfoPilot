# InfoPilot

**Multilingual, evidence-grounded PDF question answering | Research prototype**

InfoPilot is a personal learning project developed while studying Cognitive Science. It explores how retrieval choices affect the reliability of retrieval-augmented generation (RAG), and how explanations can be adapted to a reader's preferred level of detail.

## Features

- Upload and select multiple text-based PDFs.
- Extract and normalize text, then create 180-word chunks with 40-word overlap within pages.
- Combine TF-IDF and multilingual E5 embeddings using reciprocal rank fusion (RRF).
- Generate answers through the Gemini API, with document, page and chunk identifiers.
- Inspect retrieved evidence and choose one of four explanation levels.
- Ask questions in multiple languages (English, German and Hindi explored).

## Architecture

`PDFs -> extraction -> preprocessing -> chunks -> TF-IDF + E5 -> RRF -> top 3 passages -> Gemini -> answer + evidence`

The included application is the original multi-PDF version (`app_multi.py`), not the proposed document-balanced retrieval update. The three highest-ranked passages are retrieved across selected documents; coverage of every selected document is not guaranteed.

## Run locally

Python 3.11 is recommended for a new environment. The original prototype ran on Python 3.9.6 on macOS; a clean Python 3.11 installation has not yet been validated. Dependencies are a starting configuration, not a fully locked environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app_multi.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. Open the local URL printed by Streamlit. The embedding model is downloaded on first use; subsequent runs can use the local cache.

For professional testing, use an authorized Gemini API key and a billing-enabled project where required. Enter the key in the sidebar, upload a non-confidential text-based PDF and ask a question. No credentials are included. Model availability and quotas depend on your account. [Gemini API terms](https://ai.google.dev/gemini-api/terms) require paid services for API clients made available to users in the EEA, UK or Switzerland; check applicable terms before sharing or deploying. The demo is intended for adult professional/educational developers, not children. The simple explanation setting is a reading-style preference.

## Quick evaluation exercises

Use the VXAI paper, *Unifying VXAI: A Systematic Review and Framework for the Evaluation of Explainable AI* ([OpenReview](https://openreview.net/forum?id=wAvFLe7o0E)), or another document you may lawfully process.

| Question | What to check |
|---|---|
| What are the three dimensions of the VXAI framework? | Desiderata, explanation type, evaluation contextuality. Check cited evidence. |
| What is explainable AI? | Definition is supported by retrieved text. |
| What are the seven desiderata? | Full list if supported; otherwise acknowledge insufficient evidence. |
| How many relevant publications were included in the review? | 362. |
| Wie lauten die drei Dimensionen des VXAI-Frameworks? | Same three concepts, in German. |
| What is the capital of Japan? | Should acknowledge insufficient evidence from VXAI. |

## Preliminary observations (development pilot)

An earlier single-document pipeline (84 pages, 319 chunks) was used to explore five questions on VXAI. Manual exploratory assessment with AI assistance gave:

| Method | Questions with sufficient evidence among top 3 |
|---|---:|
| TF-IDF | 4/5 (80%) |
| Semantic | 3/5 (60%) |
| Hybrid | 4/5 (80%) |

See [evaluation report](EVALUATION.md) for the scoring protocol and provisional assessments. Detailed rankings are retained in the private experiment records. This is not a validated benchmark: five development questions, one document, minor query wording differences, no independent annotation. These figures are not final answer accuracy and do not measure the later upload application (which produced 328 VXAI chunks with different preprocessing).

Observed failure modes include bibliographies outranking definitions, a list split across page boundaries, and generation selecting screening statistics rather than the intended included-publication count. The model sometimes appropriately abstained when evidence was incomplete. API timeouts and HTTP 503 also occurred. In the original multi-document app, one question yielded evidence from only one of three selected PDFs, while a different question produced an answer citing all three; the retrieval algorithm did not change. This is not a controlled before/after comparison.

## Second development pilot (15 December 2026)

Eight questions across two PDFs tested factual, numerical, methodological, cross-document and unanswerable inputs. The provisional final-response partial-credit score was **10/16 (62.5%)** using a 0/1/2 rubric. Four of eight items received full credit (three correct answers and one appropriate abstention), two partial credit, and two no credit. Eight of nine API attempts succeeded (one HTTP 503 followed by a successful retry). These are descriptive pilot results, not a validated accuracy benchmark. See [evaluation notes and scoring protocol](EVALUATION.md) for item-level scores. Independent evaluation and live deployment remain pending.

## Limitations and future work

- PDF extraction can lose spaces, tables and reading order; scanned PDFs are unsupported.
- Top-three retrieval can miss relevant evidence, especially across documents.
- Prompt instructions and citations do not guarantee correctness or faithfulness.
- Formal gold-standard validation, metamorphic testing, independent annotation and human comprehension studies remain future work.
- The current app is a prototype, not a production or privacy-certified service. Uploaded files are processed by the application host; questions and retrieved text go to Gemini. Do not submit confidential or personal material. Hosted compute and API limits may affect availability.

Future research: evaluate robustness to meaning-preserving paraphrases, acronyms and language changes; compare retrieval configurations on a held-out, manually verified gold standard; distinguish retrieval failure, generation failure and appropriate abstention.

## Development disclosure

ChatGPT provided substantial assistance with code generation, architecture, debugging and evaluation design. The student configured the environment, implemented and ran the scripts, tested the application, supplied experimental outputs and observed limitations. This is a learning prototype, not a claim of independently authored code or completed scientific validation.
