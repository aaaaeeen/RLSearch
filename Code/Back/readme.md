# Backend

Python service for RLSearch. One process serves both the algorithms and the preprocessing API.

`python main.py` starts:

- WebSocket on **8000** — training, inference, and the dataset catalog
- Flask HTTP on **8001** — attribute transformation, the run registry, and EA/AA comparison

Do not start Flask separately. It is launched from `main.py`.

## What it runs

- **Attribute transformation.** `structure/dataset_transform.py` defines a fixed operator whitelist. The LLM can only propose an operation from this predefined set. A validator checks the rule, and a deterministic executor applies it to the original values while preserving the raw data. The user confirms the result. Cells that match review tokens are flagged instead of stored as exact numbers.
- **Core cleaning.** Selected Core attributes establish the base preference dimensions, together with their preference directions. Rows with missing or invalid Core values are removed.
- **Training input.** During training, users can apply nominal filters and select up to three supplementary dimensions from non-Core structured attributes or text-derived scores. The selected dimensions are normalized into a candidate set. EA and AA are trained separately on that set.
- **EA / AA.** `highRL.py`, `lowRL.py`, and `structure/` implement the RL-based policies and interactive querying.

## Run

The working directory must be `Code/Back/pythonProject`, so that `input/newInput/` and model paths resolve correctly.

This demo was developed in the conda environment `yolo_build`. A pinned `requirements.txt` is not in the repository yet. Use that environment, or another Python 3 environment with the same packages, then:

```bat
cd Code\Back\pythonProject
python main.py
```

Ready when the log shows:

```text
Preprocess API started at http://127.0.0.1:8001/preprocess/health
Server started at ws://localhost:8000
```

Health check: `http://127.0.0.1:8001/preprocess/health`

For LLM steps, set your own key before starting. Do not commit it.

Windows Command Prompt:

```bat
set DASHSCOPE_API_KEY=your-key
```

PowerShell:

```powershell
$env:DASHSCOPE_API_KEY="your-key"
```

macOS / Linux:

```sh
export DASHSCOPE_API_KEY="your-key"
```

`OPENAI_API_KEY` is also read. The default `OPENAI_BASE_URL` points at DashScope (`https://dashscope.aliyuncs.com/compatible-mode/v1`). If you use the OpenAI API itself, set `OPENAI_BASE_URL` to that service as well. Changing only the key does not switch the endpoint. The model is `qwen-plus`.

| Port | Protocol |
|------|----------|
| 8000 | WebSocket on localhost |
| 8001 | HTTP on 127.0.0.1 |

If a port is already taken, stop the previous `python main.py` first. Ctrl+C stops both ports.

A built-in example table is `input/newInput/audi.csv`. Uploaded datasets, cleaned pools, enriched pools, and training runs are written under `input/newInput/` at runtime. Those generated directories are ignored by git. `audi.csv` and the Python sources in that folder are part of the repository.
