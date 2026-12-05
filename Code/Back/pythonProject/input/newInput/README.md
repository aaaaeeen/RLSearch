# Dataset pipeline notes

**Current demo UI** uses housing-style attributes (`area`, `price`, `toward`, `bedroom_count`, …) through Prepare Data → Training → Inference. Launch the app from `Code/Back/readme.md` and `Code/Front/Readme.md` (conda `yolo_build`, ports 8000 / 8001 / 3000). You do **not** need to re-run the vehicle commands below to start the system.

The rest of this file is the earlier **UK Audi / BMW** reproducible pipeline (skyline / near-skyline / GLEAM-style matching). Keep it for that dataset; do not treat vehicle `config_id` names as the current homepage default.

---

# UK Audi / BMW dataset pipeline (reproducible)

## Pipeline

```text
audi.csv
  → clean 6 numeric dims (year, price, mileage, tax, mpg, engineSize)
  → ukaudi_entity_pool_raw.csv     (NO skyline yet)
  → export: select attrs → higher-better map → subspace skyline
  → [near_skyline] keep all skyline; top up to pool_target by dominated margin
  → sample n by seed from candidate pool
  → (0,1] normalize
  → algorithm_input/<config_id>/{norm.txt, org.txt, config.json, meta.json, entities.csv}
```

Why subspace skyline (not 6D first): a 6D skyline still contains pairs that dominate each other after projecting to 4D (e.g. same year/tax, one cheaper and lower mileage), which caused EA to keep asking the same dominated pair.

Why near-skyline (default): strict skyline alone is thin (~133 on 4D), so ε-regret stopping is overly sensitive. Near points simulate a realistic recommender candidate pool.

## Pool parameters

| Param | Default | Meaning |
|-------|---------|---------|
| `pool_mode` | `near_skyline` | `near_skyline` or `strict` |
| `n` | 100 | Final sample into the algorithm |
| `pool_target` | `max(int(n*2.5), n+50)` | Candidate pool size C |
| `pool_multiplier` | 2.5 | Used when `pool_target` omitted |
| `pool_min_extra` | 50 | Floor: at least n+50 candidates |

```text
near_needed = max(0, pool_target - skyline_count)
```

If skyline ≥ `pool_target`, no near points are added. If candidates < `n`, export raises.

## Files

| Path | Role |
|------|------|
| `audi.csv` | Raw listing |
| `ukaudi_entity_pool_raw.csv` | Cleaned full pool (no skyline) |
| `ukbmw_entity_pool_raw.csv` | Reserved for BMW |
| `entity_pool_audi.csv` / `entity_pool.csv` | Deprecated |
| `build_entity_pool.py` | Raw CSV → `{prefix}_entity_pool_raw.csv` |
| `export_algorithm_input.py` | Attrs skyline → near top-up → sample → norm/org |
| `generate_entity_text.py` | Synthetic unstructured descriptions (~70% coverage) |

## Synthetic text + attribute discovery (stage A)

```bash
python generate_entity_text.py --version v4 --seed 42 --coverage 0.70
python extract_and_profile_attributes.py --seed 42 --top-k 3
```

Pipeline:

```text
ukaudi_entity_pool_raw.csv
  → generate field-conditioned vehicle descriptions (~70%)
ukaudi_text_generated_v4.csv   # MAIN full-right pool
  # hard clues = banded structured fields (mileage/price/engine/…)
  # soft clues = field-constrained evaluative aspects (1–4; not pure reviews)
  → (ablation only) ukaudi_text_generated.csv  # synthetic_v3_listing_clues
  → semi-open extract (only evidenced aspects → sparse scores)
ukaudi_extracted_attributes(_long).csv
  → join + attribute_value_score ranking
ukaudi_entity_pool_enriched.csv
attribute_catalog.json   # includes recommended_top supplements
```

Rules: core `year,price,mileage,tax` fixed; supplements from structured extras (`mpg`,`engineSize`) + text scores; recommend by 含金量; UI may show sources separately but total supplements ≤ 3.

v4 is the main full-right text pool. v3 (`ukaudi_text_generated.csv`) is ablation only (weaker listing clues).
v2 backup (pre-adaptation): `ukaudi_text_generated_v2_backup.csv`.

### Official text join = Stage B (GLEAM), not Stage A entity_id

```text
Stage A (oracle only):
  raw ⋈ text ON entity_id  →  *_entity_pool_enriched_oracle.csv
  verifies supplementary attributes are extractable / trainable

Stage B (official):
  GLEAM matched_pairs_final + text_no_id_shuffled
    → build_enriched_from_gleam_matches.py
    → *_entity_pool_enriched_matched.csv  + attribute_catalog.json
```

```bash
# after pilot_n100_s42 has matched_pairs_final.csv
python build_enriched_from_gleam_matches.py --pilot gleam_pilot/pilot_n100_s42 --scope pilot
```

Training / export prefer `*_enriched_matched.csv`. Do not use entity_id join as the production enrichment path.

### Text-score missing policy (export)

Default for selected `*_score` attributes (replaces neutral 0.5 fill):

```text
prior = median(score | observed)
adjusted = c * extracted + (1 - c) * prior
unmentioned => c = 0 => adjusted = prior
```

- Full enriched pool is kept; entities are not dropped for missing text scores.
- `observed` / extraction `confidence` are recorded for meta / details, but do **not** enter AA/EA utility.
- Supplement picker shows soft remarks when coverage &lt; 40% or prior_n is small; these do not block selection.

Audit after export (meta / prior / norm dims / skyline sizes):

```bash
python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax,comfort_score --pool ukaudi_entity_pool_enriched.csv --pool-mode near_skyline --pool-target 250
python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax,comfort_score --pool ukaudi_entity_pool_enriched.csv --pool-mode strict
python audit_ukaudi_export.py --config-dir algorithm_input/ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax-comfort_score --config-dir algorithm_input/ukaudi_s42_n100_strict_attrs-year-price-mileage-tax-comfort_score
```

Does **not** modify `ukaudi_entity_pool_raw.csv`. Stage B (drop ids / GLEAM-style match) is separate.

## Prepare Data workspace（UI 设计与实现计划）

首页三入口与数据预处理截止点（增强实体池为止；偏好属性 / skyline / export 在 Training）见：

**[PREPROCESS_WORKSPACE_PLAN.md](PREPROCESS_WORKSPACE_PLAN.md)**

## Stage B — GLEAM-style matching (task adaptation, not GLEAM core change)

We adopt GLEAM-style matching and adapt **input textual representation + optional postprocess** only. GLEAM blocking/matching algorithms in `~/code/GLEAM` are unchanged.

### Roles (do not mix)

| Setting | Role |
|---------|------|
| `gleam_pilot/pilot_n50` / `pilot_n100` | **Rule-selection pilot** only (left_matching / one-to-one / second_pass) |
| **`gleam_closed/ukaudi_n1000_s42_v4/`** | **Official demo-scale closed-world batch** enhanced pool construction |
| `gleam_full/` dry-runs | **Open-retrieval stress test** / future work — not the official enrich path |

Three scales stay separate: `enhanced_pool_size=1000`, `candidate_pool_target=250`, `training_n=100`.

Official text pool: `ukaudi_text_generated_v4.csv` (field-conditioned vehicle text). Full-right Acc collapse on near-duplicates is documented under `gleam_audit/`; do not treat full-right as the training enrichment source.

### Representations

| Artifact | Role |
|----------|------|
| `structured.csv` | Raw structured fields (LLM table input; hard-constraint source) |
| `left_blocking.txt` | Field-faithful verbalization for **TF-IDF / field-aware blocking** |
| `left_matching.txt` | Human-readable summary for LLM context (does not replace table fields) |
| `text_no_id_shuffled.csv` / `right.txt` | Listing-style descriptions (no `entity_id`) |

Right text (v4): hard clues = banded structured fields; soft clues = field-constrained evaluative aspects.

### Postprocess

- Official N=1000 default: `left_matching=true`, `one_to_one_rule=top1_conf_then_rank`, `second_pass=false`
- N=50/100 pilots historically favored `top1_rank_then_conf` for Acc; runner default for new runs is `top1_conf_then_rank`
- Offline ablation (no LLM): constraints / bucket rerank via `match_postprocess_constraints.py`
- **Schema-configurable one-to-one disambiguation** (multi-match second pass):
  `match_second_pass_disambiguation.py` — optional; off by default for N=1000 official path
- Hard reject only when extractable: model / fuel / transmission conflict, year beyond ±1
- Soft only: engineSize / mileage / price

### LLM adaptation flags (`run_ukaudi_gleam_pilot.py`)

```bash
# A1: inject left_matching.txt into named-field anchors (default ON)
python run_ukaudi_gleam_pilot.py --pilot gleam_pilot/pilot_n100_s42 --left-matching

# A2: + multi-match second-pass (or run offline on existing pair_level_debug.csv)
python run_ukaudi_gleam_pilot.py --pilot gleam_pilot/pilot_n100_s42 --left-matching --second-pass
python match_second_pass_disambiguation.py --pilot-dir gleam_pilot/pilot_n100_s42

# A3: neighbor top-k truncation ablation (default: full list)
python run_ukaudi_gleam_pilot.py --pilot gleam_pilot/pilot_n100_s42 --left-matching --neighbor-topk 10
```

Report includes `gold_positive_selection_rate`: among lefts where gold is already a raw
positive, fraction whose final top1 equals gold (diagnoses near-duplicate selection errors).

### Official N=1000 closed-world batch

```bash
# 1) Prepare closed-world task (sample 1000 from raw; right = v4 texts; A3 field-aware topk)
python prepare_uk_audi_closed_batch.py --n 1000 --seed 42 --topk 20

# 2) Candidate gate is printed in run_meta.json (need gold@20 >= 0.80). If fail: --rebuild-topk-only ... --topk 50

# 3) Match in WSL (helper)
#    _run_closed_n1000_wsl.sh gleam_closed/ukaudi_n1000_s42_v4 3
python run_ukaudi_gleam_pilot.py --pilot gleam_closed/ukaudi_n1000_s42_v4 \
  --left-matching --no-second-pass --neighbor-topk 20 \
  --left-ids-file matchable_left_ids.json

# 4) Reports + final pairs
python build_matching_report.py --pilot gleam_closed/ukaudi_n1000_s42_v4
# copy matched_pairs.csv → matched_pairs_final.csv when Acc among matched gate passes

# 5) Official enriched pool (versioned + sync canonical for UI/catalog)
python build_enriched_from_gleam_matches.py \
  --pilot gleam_closed/ukaudi_n1000_s42_v4 --scope pilot \
  --text-pool ukaudi_text_generated_v4.csv \
  --out-tag n1000_v4 --sync-canonical

# 6) Export algorithm configs (near_skyline, pool_target=250, n=100)
python export_algorithm_input.py --seed 42 --n 100 \
  --attrs year,price,mileage,tax \
  --pool ukaudi_entity_pool_enriched_matched_n1000_v4.csv \
  --pool-mode near_skyline --pool-target 250
python export_algorithm_input.py --seed 42 --n 100 \
  --attrs year,price,mileage,tax,comfort_score \
  --pool ukaudi_entity_pool_enriched_matched_n1000_v4.csv \
  --pool-mode near_skyline --pool-target 250
```

Outputs: `ukaudi_entity_pool_enriched_matched_n1000_v4.csv`, `attribute_catalog_n1000_v4.json` (also synced to canonical filenames for the Demo).

### Reproduce (legacy N=100 rule pilot)

```bash
# 1) Full text regen (after generator change)
python generate_entity_text.py --seed 42 --coverage 0.70

# 2) Prepare pilot (Windows or WSL; needs sklearn)
python prepare_uk_audi_pilot.py --n 100 --seed 42

# 3) Match in WSL gleam env
#    helper: _run_gleam_wsl.sh gleam_pilot/pilot_n100_s42 4
source ~/miniconda3/etc/profile.d/conda.sh && conda activate gleam
tr -d '\r' < ~/.gleam_env > /tmp/gleam_env && source /tmp/gleam_env
export GLEAM_ROOT=${GLEAM_ROOT:-$HOME/code/GLEAM}
python run_ukaudi_gleam_pilot.py --pilot gleam_pilot/pilot_n100_s42

# 4) Offline ablation (no LLM)
python ablate_ukaudi_match_postprocess.py --pilot-dir gleam_pilot/pilot_n100_s42

# 5) Enriched pool from matches (pilot-scale; superseded by N=1000 for official Demo)
python build_enriched_from_gleam_matches.py --pilot gleam_pilot/pilot_n100_s42 --scope pilot
```

### Pilot results (seed=42, qwen-plus)

| N | gold_in_top1 | gold_in_top5 | coverage | Top1 Acc (all left) | Acc among matched | note |
|---|-------------|-------------|----------|---------------------|-------------------|------|
| 10 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | dry-run |
| 50 | 0.70 | 0.94 | 0.96 | 0.80 | 0.83 | `top1_rank_then_conf` |
| 100 | 0.46 | 0.88 | 0.96 | 0.61 | 0.635 | vs prior v2 ~0.685 among-matched |

Constraint / bucket strategies tied or slightly better precision on N=100 but did **not** beat default on both N=50 and N=100 Acc; historical pilot default was `top1_rank_then_conf`.

Outputs under `gleam_pilot/pilot_n{N}_s{seed}/`: structured/left texts, `ground_truth.csv`, `pair_level_debug.csv`, `matched_pairs_final.csv`, `ablation_report.json`, `eval_report.json`.

## Build raw pool

```bash
cd Code/Back/pythonProject/input/newInput
python build_entity_pool.py --source audi.csv --brand audi
```

## Export config

```bash
# default: near_skyline, pool_target = max(int(100*2.5), 150) = 250
python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax

# explicit target
python export_algorithm_input.py --n 200 --pool-mode near_skyline --pool-target 500

# strict skyline only
python export_algorithm_input.py --n 100 --pool-mode strict
```

`config_id` examples:

- `ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax`
- `ukaudi_s42_n100_strict_attrs-year-price-mileage-tax`

Normalization (semantic): year/mpg/engineSize ↑; price/mileage/tax ↓ → `(0,1]`.

5D example (core + mpg):

```bash
python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax,mpg --pool-mode near_skyline
python export_algorithm_input.py --seed 42 --n 100 --attrs year,price,mileage,tax,mpg --pool-mode strict
```

- `ukaudi_s42_n100_pool250_near_attrs-year-price-mileage-tax-mpg` (skyline≈206 + near → 250 → 100)
- `ukaudi_s42_n100_strict_attrs-year-price-mileage-tax-mpg`

## Inference safeguards

EA/AA inference: do not re-ask the same unordered car pair in one session; stop after `MAX_QUESTIONS_INFER` (30) if needed.

After rebuilding pools/configs, **retrain** before inference.
