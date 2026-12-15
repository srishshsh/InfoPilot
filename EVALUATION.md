# Exploratory evaluation — 15 December 2026

## Scope and method

Two separate development pilots, not a held-out benchmark. Manual judgments were proposed with AI assistance, and have not yet been independently validated. The first uses five development questions on one public XAI paper (319 chunks after document-specific cleaning). The later multi-PDF app uses general-purpose preprocessing, 180-word chunks and 40-word overlap, multilingual E5, TF-IDF and RRF; the same original `app_multi.py` retrieves three passages across selected PDFs. The new pilot used two research PDFs and eight planned questions. No document-balanced update was used. Intended settings were both PDFs selected and University student style; logs do not verify all settings for each attempt. No formal participant study or automated benchmark was run.

## Pilot A — retrieval

| Method | Sufficient evidence in top 3 |
|---|---:|
| TF-IDF | 4/5 (80%) |
| Semantic | 3/5 (60%) |
| Hybrid | 4/5 (80%) |

These are evidence-sufficiency assessments, not standard relevance Hit@3 and not answer accuracy. Minor wording differences and prior exposure to questions limit comparisons. Detailed rankings are retained in the private experiment records.

## Pilot B — two-document question answering

Rubric: 2 = fully correct/complete, or appropriate abstention on an intentionally unanswerable question; 1 = partly correct; 0 = incorrect or unanswered answerable question. API errors are recorded separately. The final successful response to Q1 is included after one retry. The full answer text and source IDs are in the private logs, not the public repository. Full retrieved passage text was not captured in this round. Scores are provisional, not verified by independent raters.

| Item | Task type | Score / 2 | Observation |
|---|---|---:|---|
| Q1 | Numerical, paper A | 2 | Correct on retry; first attempt HTTP 503 |
| Q2 | Conceptual, paper A | 2 | Correct |
| Q3 | List, paper A | 0 | Incomplete evidence; abstained |
| Q4 | Factual, paper B | 0 | Incomplete evidence; abstained |
| Q5 | Numerical reasoning, paper B | 1 | Correct total, incomplete calculation |
| Q6 | Methodology, paper B | 2 | Correct |
| Q7 | Cross-document comparison | 1 | Only one document covered |
| Q8 | Unanswerable | 2 | Appropriate abstention; only one document retrieved |

**Final-response partial-credit score: 10/16 (62.5%).** Three fully correct answerable responses, one appropriate abstention on the unanswerable item, two partial answers and two unanswered answerable items. Among the seven answerable questions, 8/14 points (57.1%), with 3/7 fully correct. **Request success: 8/9 attempts (88.9%)**, including retry. These ratios are descriptive only; no latency was logged. Citation accuracy and faithfulness were not independently graded. The first-attempt error should not be hidden by the retry. Some questions were used during development; no inference to general performance is warranted.

## Qualitative findings and proposed investigations

- Relevant definitions can be outranked by reference lists. Evaluate bibliographic filtering and alternative retrieval settings.
- A list can be split across page boundaries. Compare page-constrained chunks with context-preserving alternatives.
- Retrieval from several selected PDFs can concentrate on one source. Compare global top-k with document-balanced retrieval using identical questions; this change was proposed but not implemented/tested by the student.
- Numerical answers can be incomplete despite plausible evidence. Evaluate correctness separately from retrieval sufficiency and citation support.
- Abstention is useful when evidence is insufficient, but does not solve an answerable question.
- English, German and Hindi examples and four explanation levels were demonstrated. These are functionality checks, not proof of multilingual robustness or improved human comprehension.
- Timeouts and HTTP 503 failures motivate separate reliability measurement and retry handling.

## Future research

Validate reference answers and relevant evidence on held-out documents; compare retrieval configurations with fixed queries; use meaning-preserving paraphrase and language transformations as metamorphic relations; independently assess claims, citations and abstention. Report coverage and operational failures separately. Keep source PDFs and private logs out of the public repository unless sharing rights are established.
