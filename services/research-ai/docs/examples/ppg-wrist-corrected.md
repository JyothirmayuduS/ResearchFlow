# Corrected wrist-PPG Idea Analyst response (demonstration)

Prompt version target: `idea-analyst-v15.3-ppg-novelty`.  
Grounded in OpenAlex abstracts for the audited DOIs (abstract-only). This is a **hand-corrected demonstration**, not a live rematch claim.

## Student prompt

```text
hi — quick context: I'm a final-year undergrad in ECE and my advisor said "wearable fitness tracking is saturated."

I want to estimate heart rate from a cheap wrist PPG sensor while people walk and jog, and somehow beat a naive peak-detector baseline. Budget is low (no medical IRB yet), and I only have about three weeks before the proposal deadline.

In plain words: what is the actual research question I should defend? What prior papers already did something close, what error numbers they reported (keep each number with its method), which free datasets I can start with, and a concrete three-week plan. Please stay on PPG / heart-rate estimation — don't turn this into ECG hospital monitoring or a general IoT dashboard.
```

## Corrected coaching reply

### Research question to defend (differentiated)

Commercial fitness trackers are saturated as products. Your defendable question is **not** “can we invent single-channel NLMS for PPG?” — that stack is already published. Defend:

**Can a low-cost wrist PPG pipeline, with walk-vs-jog MAE reported separately against a chest reference and a naive peak-detector baseline under subject-held-out splits, reach coaching-grade errors on the student’s own hardware/protocol without claiming single-channel NLMS as a new algorithm?**

That is a **candidate gap** (evaluation / protocol / hardware differentiation), not confirmed novelty.

### Overlap check (do not re-propose as novelty)

**Synthetic Multi-Delay NLMS for Single-Channel PPG** (DOI `10.1109/access.2026.3730182`) already demonstrates:

- Overlapping problem: ambulatory single-channel PPG HR under motion artifacts  
- Overlapping signals: PPG-only / sensor-less (accel optional)  
- Overlapping algorithm: SMD-NLMS adaptive filtering + spectral peak corridor  
- Demonstrated (abstract): MAE = 2.43 bpm on the IEEE SPC 2015 20-subject primary set; MAE = 3.35 bpm on all 22 subjects; transfer MAE = 16.55 bpm on PPG-DaLiA  

Treat NLMS as **prior art**. Your contribution must name what remains untested for *you* (cheap wristband, walk-vs-jog tables, peak-detector baseline, three-week undergrad protocol).

### Prior literature (abstract-extracted; keep method with each number)

| Paper | DOI | Method | Metric | Value | Dataset / protocol | Gap vs your plan |
| --- | --- | --- | --- | --- | --- | --- |
| Q-PPG | 10.1109/tbcas.2021.3122017 | quantized TCN | MAE | 4.41 bpm | PPG-DaLiA | Deep TCN + accel fusion family; heavy for your MCU story. Smallest net MAE 8 bpm. Energy 47.65 mJ is **not** an MAE. |
| SMD-NLMS | 10.1109/access.2026.3730182 | SMD-NLMS | MAE | 2.43 bpm / 3.35 bpm | IEEE SPC 2015 (22 subjects) | Already covers single-channel adaptive filtering. |
| Superlet + LSTM | 10.1109/tim.2025.3606047 | LSTM | MAE | 0.93 bpm | 15 subjects; six motion conditions | Strong but LSTM-heavy for a three-week undergrad build. |
| Deep PPG | 10.1109/icaet63349.2025.10932185 | CNN | MAE | 7.1±1.3 bpm | PPG-DaLiA (PPG+accel) | Not single-channel; activity-aware fusion. |
| PULSE student | 10.1109/jbhi.2025.3580474 | quantized student | MAE | 4.81 bpm | PPG-DaLiA | Accel fusion + KD; 22.6% relative MAE drop on WESAD is not bpm. |

status=abstract_only for all rows above — verify full text before proposal tables.

### Free datasets (records, not portals)

| Dataset | Wrist PPG | Accel | ECG/ref | Walk/jog | Access |
| --- | --- | --- | --- | --- | --- |
| PhysioNet Wrist PPG During Exercise | yes | check record | chest ECG | treadmill walk/jog | https://physionet.org/content/wrist/ |
| PPG-DaLiA | yes | yes | chest ECG | daily living / sports | https://archive.ics.uci.edu/dataset/495/ppg+dalia |
| IEEE SPC 2015 | yes | yes (classical) | HR reference | high-motion running | Search the original SPC 2015 release (do not invent a DataPort URL) |

Collect a tiny own pilot (friends, walk + jog, chest strap) and report the two conditions separately.

### Methods and baselines

- **Naive baseline:** bandpass (≈0.7–3.0 Hz) + peak detector — expect failure when jog harmonics dominate.  
- **Stronger candidate:** bandpass + Welch PSD / bounded spectral peak tracking, optionally comparing to a **reimplementation** of published NLMS as a baseline — not as “your invention.”  
- **Coaching targets (not paper claims):** walk MAE ≤ 5 bpm; jog MAE ≤ 10 bpm; leave-one-subject-out vs chest reference.

### Three-week plan

1. **Week 1:** Download PhysioNet wrist PPG; code bandpass + peak detector; report walk/jog MAE vs ECG.  
2. **Week 2:** Add Welch/PSD (and optionally an NLMS *baseline* reimplementation); ablation table; cite SMD-NLMS / Q-PPG / LSTM as priors.  
3. **Week 3:** 3-subject hardware pilot; proposal text with overlap paragraph + abstract-only honesty.

### Search queries

- `"single-channel PPG" "heart rate" "motion artifact" NLMS`  
- `"wrist PPG" "PPG-DaLiA" MAE leave-one-subject-out`  
- `"IEEE Signal Processing Cup 2015" PPG heart rate`

Would you like a minimal Python sketch for the peak-detector baseline next?
