# RLSearch

RLSearch standardizes heterogeneous attributes, enriches entities with text-derived information, and trains RL-based query policies to guide users through pairwise comparisons toward preferred results.

```text
Prepare Data  →  Training  →  Inference
```

1. **Prepare Data.** Each attribute is classified into one of seven semantic types: numeric, binary, ordinal, nominal, free text, datetime, or identifier. Numeric, binary, and ordinal attributes can serve as preference dimensions. Nominal attributes are used as categorical filters. Free-text attributes can provide supplementary information. An LLM proposes a transformation rule using an operator from a predefined whitelist. A validator checks the rule, and a deterministic executor applies it to the original values while preserving the raw data. The user confirms the result. Ambiguous cells are flagged for review. The user then selects a few standardized attributes as **Core** attributes and sets their preference directions. Rows with missing or invalid Core values are removed, which yields a core-cleaned pool. Existing text can be used directly. When text is unavailable, the system can generate review-like descriptions with an LLM. It extracts text-attribute scores and matches descriptions to structured records to build the enriched entity pool.
2. **Training.** Core attributes define the base preference dimensions. Users can apply nominal filters and add up to three supplementary dimensions from non-Core structured attributes or text-derived scores. The selected dimensions are normalized to construct a candidate set. **EA** and **AA** are trained separately on that set.
3. **Inference.** The user answers pairwise comparisons. The interface shows the question, entity descriptions, preference explanations, the I-Tree, and a final recommendation. EA and AA can be compared under controlled settings using the same candidate set and hidden utility vector.

| Component | Path | Role |
|-----------|------|------|
| Backend | `Code/Back/pythonProject` | Algorithms, WebSocket, and preprocessing API |
| Frontend | `Code/Front/react-app` | Browser UI for the three stages |

## Run

Start the backend first, then the frontend. See `Code/Back/readme.md` and `Code/Front/Readme.md`.

| Port | Service |
|------|---------|
| 8000 | WebSocket — training and inference |
| 8001 | HTTP — data preparation and comparison |
| 3000 | React UI |

LLM steps (schema analysis, rule suggestion, text generation, matching) need your own key. Set `DASHSCOPE_API_KEY` or `OPENAI_API_KEY` before starting the backend. Without a key, the UI and the EA/AA algorithms still start; only those LLM steps are unavailable.

A built-in example table is available at `Code/Back/pythonProject/input/newInput/audi.csv` (relative to the repository root). You can also upload your own table in Prepare Data.
