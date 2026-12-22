# Guideline data

This folder holds short, word-for-word excerpts from four WHO manuals. They are for a demo only.
**No clinician has reviewed the selection, and it must not be used to care for patients.**

| File | What it is |
| :--- | :--- |
| `manifest.json` | The source documents: title, version, licence, link and SHA256 |
| `raw_guidelines/seed_who_chw_protocols.md` | The excerpts, each with its section, printed page and PDF page |
| `raw_guidelines/pdf/` | The full WHO PDFs. Downloaded locally, never committed |
| `processed/` | The search index. Built by the ingestion command, never committed |

## Changing the excerpts

Run these from the repository root:

```bash
uv run --project backend python -m app.services.sources download
uv run --project backend python -m app.services.sources verify
uv run --project backend python -m app.services.ingestion
```

`verify` checks that each line appears on the PDF page it cites, then records the file's hash in
the manifest. Ingestion refuses the file if the hash differs, so unchecked text cannot get in.
It does not check that a line keeps its meaning out of context, so read the page as well.

## Where the manuals disagree

The community health worker manual (2011) takes precedence over the IMCI chart booklet (2014),
which is written for health facilities. These IMCI passages are left out:

| Topic | Community manual 2011 (used) | IMCI 2014 (left out) |
| :--- | :--- | :--- |
| Zinc for diarrhoea | 10 days | 14 days |
| Amoxicillin 250 mg, age 3 up to 5 years | 2 tablets twice daily | 3 tablets twice daily |
| Chest indrawing | Danger sign: refer | Pneumonia: treat with oral amoxicillin |
| Blood in stool | Danger sign: refer | Treat with ciprofloxacin |
| Severe malnutrition (red on MUAC strap) | Danger sign: refer | Some children treated without referral |

A clinician should confirm these choices, especially amoxicillin, where the newer booklet gives
the higher dose.

## Other things left out on purpose

- **Rectal artesunate before referral:** the manual gives doses, but they need clinical review first.
- **Injections and clinic-only treatment:** community health workers do not give these.
- **Text extracted automatically from the PDFs:** extraction scrambles some tables and temperatures.
  `--include-pdfs` adds it for experiments, marked as unreviewed.

## Search threshold calibration

`MIN_RETRIEVAL_SCORE` was set on 2026-12-22 with the local `BAAI/bge-small-en-v1.5` model and the
seed excerpts. A question counts as out of scope only if its best dense score is below the
threshold **and** its best word coverage is below `MIN_LEXICAL_COVERAGE` (0.3).

| Questions | Count | Right passage in top 6 | Dense score when coverage < 0.3 |
|---|---|---|---|
| In scope (the retrieval test set plus 6 more) | 17 | 11 of 11 checked | 0.734 (the only such question) |
| Out of scope (the test set plus 6 more) | 12 | n/a | 0.419 to 0.654 |

The threshold is the midpoint, **0.69**. Two out-of-scope questions ("treatment for HIV in
adults", "a diet for weight loss") share enough words with the excerpts to pass the gate. For
those, the model's out-of-scope rule and the verifier's citation checks are the safety net.

This bge model scores even unrelated text around 0.4 to 0.6, so the threshold must be
recalibrated whenever `EMBEDDING_MODEL` changes. The offline tests use the hash embedder with its
own threshold of 0.32.

## Copyright

Three manuals are "All rights reserved" by WHO. The 2019 young infant booklet is licensed
CC BY-NC-SA 3.0 IGO. Get WHO's permission before making the excerpts public.
