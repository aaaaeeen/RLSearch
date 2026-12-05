# RLSearch

RLSearch standardizes heterogeneous attributes, enriches entities with text-derived information, and trains RL-based query policies to guide users through pairwise comparisons toward preferred results.

```text
Prepare Data  →  Training  →  Inference
```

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
