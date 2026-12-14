# PPG benchmark failure analysis and correction

Follow-up to PR #52 (`idea-analyst-v15.2-evidence-claims`). Prompt version after this change: `idea-analyst-v15.3-ppg-novelty`.

Live rematch quality is **not** claimed from unit tests alone. Tests lock extraction, overlap framing, dataset records, and query hygiene; deploy + rematch still required before peak claims.

## 1. Root causes

| Failure | Root cause |
| --- | --- |
| Novelty contradiction (recommend single-channel adaptive filtering while DOI `10.1109/access.2026.3730182` already does NLMS sensor-less PPG) | Contribution text was LLM-forced (`forced_novelty_claim`); deterministic code only bucketed papers and said “candidate gaps” without blocking already-done stacks. |
| `method=unknown` on NLMS/TCN/LSTM/CNN PPG rows | Live `evidence.py` `_METHOD_NAMES` omitted wearable methods present in `academic_hooks` catalog; producer-verb pairing missed abstract phrasing. |
| MAE = 47.65 from Q-PPG | After-metric window stole energy `47.65 mJ` when “4.41 BPM of MAE” sat outside the short before-window. |
| Generic dataset portals + “quick context final-year undergrad ece advisor” search terms | Fact block always dumped portal roots; `_STOP` / seed path kept framing tokens; PPG pack lived only in the LLM prompt pack. |

## 2. Corrected literature table (abstract-only)

| Paper | DOI | Metric | Value | Unit | Method | Dataset / protocol (as stated) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q-PPG | 10.1109/tbcas.2021.3122017 | MAE | 4.41 | bpm | quantization / TCN family | PPG-DaLiA; quantized network | Do **not** attach 47.65 mJ as MAE. Also MAE 8 bpm for smallest network. |
| SMD-NLMS | 10.1109/access.2026.3730182 | MAE | 2.43 | bpm | SMD-NLMS | IEEE SPC 2015; 20-subject primary / 22 subjects | Also MAE 3.35 bpm (full 22). Transfer MAE 16.55 bpm on PPG-DaLiA stated without re-labeling as a different metric. |
| Superlet + LSTM | 10.1109/tim.2025.3606047 | MAE | 0.93 | bpm | LSTM | custom; 15 subjects; six motion conditions | Abstract-only. |
| Deep PPG | 10.1109/icaet63349.2025.10932185 | MAE | 7.1±1.3 | bpm | CNN | PPG-DaLiA | PPG + accelerometer fusion — not single-channel. |
| PULSE / KD student | 10.1109/jbhi.2025.3580474 | MAE | 4.81 | bpm | quantization (student) | PPG-DaLiA | 22.6% relative MAE reduction on WESAD is **not** a bpm error. Uses accel fusion + attention/KD. |

Fixtures: `tests/fixtures/ppg/*.json`.

## 3. Dataset verification (records, not portals)

| Dataset | Wrist PPG | Accel | ECG/ref | Walk/jog | Access |
| --- | --- | --- | --- | --- | --- |
| PhysioNet Wrist PPG During Exercise | yes | check record | chest ECG | treadmill walk/jog | https://physionet.org/content/wrist/ |
| PPG-DaLiA | yes | yes | chest ECG | daily living incl. walk/sports | https://archive.ics.uci.edu/dataset/495/ppg+dalia |
| IEEE SPC 2015 | yes | yes (classical setup) | HR reference | high-motion running | Search original SPC 2015 release — no invented DataPort path |

Generic Kaggle/Zenodo portal dumps are omitted for PPG intent when these records are available.

## 4. Novelty-overlap analysis (NLMS)

DOI `10.1109/access.2026.3730182` overlaps the previously recommended contribution on:

- **Problem:** ambulatory single-channel PPG heart-rate under motion artifacts  
- **Signals:** PPG only (sensor-less; accel optional substitute)  
- **Algorithm:** NLMS / SMD-NLMS adaptive filtering + spectral peak corridor  
- **Demonstrated:** MAE 2.43 bpm (primary SPC set), 3.35 bpm (22 subjects); transfer 16.55 bpm on PPG-DaLiA  

**Already done:** inventing single-channel NLMS as novelty.  
**Candidate gap (not verified novelty):** cheap-wrist, walk-vs-jog **separated** evaluation against a **naive peak-detector baseline** on the student’s own sensor/protocol (subject-held-out), citing NLMS/TCN/LSTM as prior art.

## 5. Corrected research question

> Can a low-cost wrist PPG pipeline, evaluated with walk-vs-jog MAE against a synchronized chest reference and a naive peak-detector baseline under subject-held-out splits, match or beat published single-channel / fused baselines **on the student’s own hardware and protocol** without claiming single-channel NLMS as a new algorithm?

## 6. Regression tests and results

```text
cd services/research-ai && python3 -m unittest tests.test_reasoning_retrieval -v
Ran 54 tests … OK
```

New coverage: framing-token hygiene; PPG dataset records; five DOI metric fixtures; NLMS `already_done` overlap + scrub/restore.

## 7. Corrected student-facing response

See [`examples/ppg-wrist-corrected.md`](examples/ppg-wrist-corrected.md).

## Changed files

| File | Change |
| --- | --- |
| `app/novelty.py` | Overlap detector + scrub |
| `app/claims.py` | Gap block includes overlap section |
| `app/evidence.py` | Wearable methods, BPM-of-MAE, energy rejection, HR targets |
| `app/datasets.py` | Wrist-PPG records; clean suggested terms |
| `app/research_intent.py` / `academic_hooks.py` | Framing stops + seed hygiene |
| `app/render.py` / `provider.py` | Novelty rules; fact block includes novelty; v15.3 |
| `tests/` + fixtures + this doc | Regressions and audit |

## Remaining limitations

- Abstract-only evidence; no PDF parser.  
- Overlap heuristics are comparison aids; they do not prove a gap.  
- Live deploy rematch still required before quality ranking claims.  
