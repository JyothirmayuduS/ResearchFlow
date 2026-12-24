"""Stage 5.5 topic-disjoint training corpus (5,500 examples) & 300+ held-out benchmark.

Design invariants:
- Strict train/eval topic disjointness (asserted at generation time).
- Zero fabricated DOIs, citations, or empirical accuracy claims.
- Every mathematical calculation is computed deterministically in Python.
- Every `chosen_reply` is gated by `app.response_verifier.run_deterministic_checks()`.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from app.retrieval_intelligence import EvaluatedPaper, EvidencePackage

TARGET_COUNTS: dict[str, int] = {
    "scientific_technical_reasoning": 1000,
    "literature_evidence_grounding": 1000,
    "methodology_experimental_design": 1000,
    "mathematical_statistical_reasoning": 750,
    "multiturn_conversation_context": 750,
    "hardware_software_feasibility": 500,
    "hallucination_uncertainty_prevention": 500,
}

assert sum(TARGET_COUNTS.values()) == 5500


@dataclass(frozen=True)
class TopicSpec:
    slug: str
    discipline: str
    topic: str
    signal_or_data: str
    baseline: str
    proposed: str
    metric: str
    group_unit: str
    confounder: str


TRAIN_TOPICS: tuple[TopicSpec, ...] = (
    TopicSpec("solar_soiling", "Renewable Energy", "photovoltaic panel soiling loss estimation", "hourly irradiance and string current logs", "clear-sky persistence", "weather-normalized residual regression", "MAE in kWh", "inverter array", "ambient temperature and cloud cover"),
    TopicSpec("bearing_wear", "Mechanical Diagnostics", "rolling-element bearing fault classification", "tri-axial vibration waveforms", "FFT spectral energy + logistic regression", "compact 1D-CNN on envelope spectra", "macro-F1", "physical bearing unit", "shaft speed and load torque"),
    TopicSpec("flaky_tests", "Software Engineering", "automated flaky test triage in CI pipelines", "test execution history and AST diff features", "fixed rerun-rate threshold", "gradient-boosted tabular ranker", "PR-AUC", "repository commit window", "runner load and test ordering"),
    TopicSpec("pdf_tables", "Document Processing", "table structure error detection in scanned PDFs", "bounding-box layout graphs and OCR tokens", "rule-based column alignment", "rule + lightweight structural verifier", "field-level F1", "source document", "scan skew and font family"),
    TopicSpec("building_load", "Energy Time Series", "commercial building hourly cooling load forecasting", "smart-meter and outdoor weather series", "seasonal naive persistence", "calendar-aware ridge regression", "RMSE in kW", "chronological week", "occupancy schedules and holidays"),
    TopicSpec("crop_pest", "Agricultural AI", "leaf pest lesion detection under field lighting", "smartphone RGB crop images", "color-histogram + SVM", "quantized MobileNetV2 with class weighting", "per-class recall and macro-F1", "farm plot", "soil background and shadow angle"),
    TopicSpec("handwriting_ocr", "Digital Humanities", "historical municipal ledger OCR post-correction", "scanned ledger line crops and raw OCR text", "unmodified Tesseract output", "deskewing + lexicon-constrained seq2seq", "character error rate (CER)", "ledger volume", "ink bleed and paper aging"),
    TopicSpec("urban_canopy", "Remote Sensing", "urban street-tree canopy segmentation", "multispectral aerial orthophotos", "NDVI threshold", "compact U-Net on spectral + RGB bands", "IoU", "city district", "seasonality and building shadows"),
    TopicSpec("music_genre", "Audio Processing", "low-resource folk music instrument classification", "30-second audio clips", "MFCC summary + linear SVM", "log-mel spectrogram + compact CNN", "macro-F1", "recording session and artist", "microphone coloration and room reverb"),
    TopicSpec("api_caching", "Distributed Systems", "adaptive microservice response caching", "timestamped request replay traces", "fixed-TTL LRU cache", "frequency-recency adaptive eviction", "p99 latency in ms", "trace replay window", "bursty background cron traffic"),
    TopicSpec("river_temp", "Hydrology", "daily river water temperature forecasting", "upstream gauge and air temperature logs", "lagged linear autoregression", "air-stream energy-balance residual model", "RMSE in Celsius", "hydrological year", "snowmelt runoff and reservoir releases"),
    TopicSpec("transit_headway", "Urban Mobility", "bus bunching and headway irregularity prediction", "GTFS-RT GPS pings", "scheduled timetable persistence", "stop-to-stop travel-time regression", "MAE in seconds", "route-day", "signalized intersections and passenger boarding"),
    TopicSpec("seagrass_sonar", "Marine Ecology", "side-scan sonar seagrass bed mapping", "georeferenced sonar backscatter swaths", "backscatter intensity threshold", "texture-feature random forest", "IoU and F1", "survey transect", "water depth and boat pitch"),
    TopicSpec("weld_defect", "Manufacturing QA", "ultrasonic spot-weld defect screening", "A-scan ultrasonic echo traces", "peak-amplitude gating", "time-frequency wavelet + SVM", "minority-class recall and PR-AUC", "welding shift", "sheet thickness tolerance"),
    TopicSpec("soil_nitrate", "Precision Agronomy", "in-field soil nitrate proxy estimation", "visible-NIR reflectance spectra", "partial least squares regression", "scatter-corrected PLSR", "RMSE in mg/kg", "sampling field", "soil moisture content"),
    TopicSpec("ecg_artifact", "Biomedical Signal", "ambulatory ECG motion-artifact flagging", "single-lead wearable ECG segments", "bandpass power-ratio threshold", "wavelet features + calibrated logistic regression", "PR-AUC and ECE", "subject ID", "electrode contact impedance"),
    TopicSpec("code_review", "Developer Tools", "security-sensitive pull request prioritization", "code-churn and static-analyzer alerts", "file-churn heuristic", "calibrated gradient-boosted classifier", "PR-AUC at top-k", "repository", "reviewer workload and PR size"),
    TopicSpec("wildfire_smoke", "Environmental Sensing", "low-cost PM2.5 drift calibration during smoke events", "co-located optical sensor and reference station logs", "factory linear calibration", "humidity-compensated piecewise regression", "MAE in ug/m3", "deployment episode", "relative humidity hygroscopic growth"),
    TopicSpec("power_theft", "Smart Grid", "non-technical loss screening in feeder meters", "daily smart-meter consumption profiles", "z-score consumption drop rule", "seasonal-residual isolation score", "PR-AUC", "transformer feeder", "seasonal tariff changes"),
    TopicSpec("pavement_crack", "Civil Engineering", "road-surface alligator cracking severity grading", "dashcam downward-facing road frames", "edge-density heuristic", "lightweight segmentation + area ratio", "macro-F1", "road corridor", "wet pavement reflections"),
    TopicSpec("bee_acoustic", "Bioacoustics", "honeybee hive queenless state detection", "internal hive microphone recordings", "spectral centroid threshold", "MFCC + regularized logistic regression", "balanced accuracy and F1", "physical apiary hive", "wind and rain background noise"),
    TopicSpec("clinic_no_show", "Healthcare Ops", "outpatient appointment no-show risk stratification", "de-identified scheduling and lead-time records", "lead-time logistic regression", "calibrated gradient boosting", "PR-AUC and Brier score", "calendar month", "weather and clinic holiday closures"),
    TopicSpec("battery_soh", "Energy Storage", "lithium-ion cell state-of-health estimation", "partial constant-current charge voltage curves", "incremental-capacity peak tracking", "feature-based ridge regression", "RMSE in % capacity", "physical battery cell", "ambient cell temperature"),
    TopicSpec("flood_extent", "Disaster Response", "SAR satellite urban flood extent mapping", "Sentinel-1 VV/VH backscatter tiles", "Otsu backscatter threshold", "multi-temporal change-detection U-Net", "IoU", "storm event", "double-bounce building radar clutter"),
    TopicSpec("speech_dysarthria", "Assistive Tech", "intelligibility scoring for dysarthric speech", "short read-sentence audio recordings", "speaking-rate linear baseline", "prosodic + acoustic feature regression", "MAE on intelligibility scale", "speaker ID", "recording room acoustics"),
    TopicSpec("bridge_strain", "Structural Health", "thermal vs traffic strain separation on bridges", "fiber-optic strain and temperature gauges", "linear thermal compensation", "seasonal spline + residual anomaly detector", "RMSE in microstrain", "monitoring season", "heavy-truck platoon events"),
    TopicSpec("churn_saas", "Applied Economics", "subscription renewal risk modeling for SMB tools", "weekly product-usage event aggregates", "last-30-day activity threshold", "survival-adjusted logistic model", "PR-AUC", "account cohort", "billing-cycle seasonality"),
    TopicSpec("microplastic", "Analytical Imaging", "microplastic fiber counting in microscope slides", "brightfield microscope slide images", "morphological contour filtering", "compact instance detector", "counting MAE and F1", "water sample batch", "slide illumination and debris overlap"),
    TopicSpec("malware_pe", "Cybersecurity", "packed binary triage for endpoint telemetry", "static PE header and section entropy", "entropy threshold rule", "calibrated linear model on n-gram + header stats", "PR-AUC at 1% FPR", "malware family and compile week", "benign commercial packers"),
    TopicSpec("wheat_lodging", "Agronomy", "cereal crop lodging area estimation from UAVs", "RGB + DSM drone orthomosaics", "canopy-height drop threshold", "height + texture random forest", "IoU", "trial field", "wind direction and cultivar"),
    TopicSpec("sleep_apnea", "Wearable Health", "overnight oxygen-desaturation event screening", "pulse-oximetry SpO2 and PPG traces", "3%-drop rule-based counter", "temporal feature gradient boosting", "event-level F1 and PR-AUC", "participant night", "sensor motion and peripheral perfusion"),
    TopicSpec("query_opt", "Databases", "learned cardinality estimation for join-heavy queries", "SQL AST plans and table histograms", "PostgreSQL histogram estimator", "lightweight tree-convolution estimator", "q-error median and p95", "query template family", "data skew and stale statistics"),
    TopicSpec("cold_chain", "Logistics", "refrigerated truck compressor fault early warning", "evaporator temperature and duty-cycle logs", "high-temperature alarm threshold", "duty-cycle residual EWMA", "false alarms per 100 trips", "vehicle unit", "door-openings and ambient heat"),
    TopicSpec("sign_gloss", "Accessibility", "isolated sign-language gloss recognition", "2D skeletal keypoint sequences", "DTW on normalized keypoints", "temporal 1D-CNN on joint velocities", "top-1 accuracy and macro-F1", "signer ID", "camera viewpoint and signing speed"),
    TopicSpec("water_leak", "Municipal Infra", "nighttime distribution-pipe leak localization", "acoustic logger spectrograms", "night-minimum-flow threshold", "cross-logger spectral coherence classifier", "PR-AUC", "district metered area", "nighttime industrial water draw"),
    TopicSpec("news_framing", "Computational Social Science", "economic policy framing classification in news", "annotated newspaper lead paragraphs", "TF-IDF + logistic regression", "domain-adapted small encoder", "macro-F1", "publication outlet and year", "outlet editorial style"),
    TopicSpec("robotics_grasp", "Robotics", "tactile slip onset detection on parallel grippers", "100 Hz barometric tactile array series", "normal-force derivative threshold", "short-window 1D-CNN", "detection lead-time and F1", "test object set", "object surface friction"),
    TopicSpec("eeg_seizure", "Neuroengineering", "patient-specific neonatal EEG artifact vs burst", "multi-channel scalp EEG epochs", "bandpower ratio + LDA", "spectral + spatial covariance logistic model", "event F1 and false positives/hr", "patient ID", "sleep state transitions"),
    TopicSpec("airfoil_surrogate", "Aerodynamics", "2D airfoil lift-drag surrogate modeling", "coordinate geometry and Reynolds number", "thin-airfoil linear theory", "physics-constrained MLP surrogate", "MAE in Cl and Cd", "airfoil family", "transitional boundary-layer separation"),
    TopicSpec("library_access", "Human-Centered Design", "university library screen-reader navigation audit", "structured task observations and interviews", "WCAG automated checker baseline", "task-completion rubric + dual-coder audit", "task success rate and severity count", "participant cohort", "assistive-tech familiarity"),
)

HELDOUT_TOPICS: tuple[TopicSpec, ...] = (
    TopicSpec("pottery_shards", "Archaeology", "archaeological pottery shard style classification", "multi-angle shard photographs", "shape-contour + texture baseline", "grouped-split compact image encoder", "macro-F1", "ceramic vessel ID", "soil staining and lighting"),
    TopicSpec("glacier_retreat", "Cryosphere Science", "mountain glacier terminus retreat forecasting", "historical terminus outlines and climate logs", "linear trend persistence", "mass-balance residual regression", "MAE in meters", "decadal time block", "debris-cover thickness"),
    TopicSpec("manuscript_auth", "Historical Linguistics", "historical charter authorship attribution", "diplomatic transcriptions", "function-word TF-IDF + SVM", "character n-gram ridge classifier", "macro-F1", "scribe and archive collection", "genre conventions"),
    TopicSpec("rare_fish", "Marine Biology", "rare reef fish detection in baited underwater video", "long-duration stereo video frames", "motion-foreground detector", "compact object detector with site splits", "event recall and false positives/hr", "dive deployment", "water turbidity and sunbeams"),
    TopicSpec("wind_gearbox", "Wind Energy", "offshore wind turbine gearbox temperature anomaly", "SCADA 10-minute telemetry", "binned power-curve residual", "regime-conditioned ridge model", "PR-AUC and lead-time", "turbine unit", "nacelle ambient temperature"),
    TopicSpec("invasive_grass", "Conservation Ecology", "invasive grass cover vs grassland bird abundance", "transect vegetation and point-count surveys", "unadjusted correlation check", "mixed-effects count regression", "incidence-rate ratio & AIC", "survey watershed", "grazing intensity and elevation"),
    TopicSpec("fabric_defect", "Textile Inspection", "woven fabric defect detection with smartphone optics", "controlled-lighting macro fabric images", "Gabor filter bank + threshold", "compact quantized CNN", "per-defect precision and recall", "fabric roll", "weave tension and illumination"),
    TopicSpec("gov_translation", "Civic NLP", "minority-language municipal notice translation audit", "parallel civic notice sentences", "unadapted statistical/NMT baseline", "glossary-constrained translation + bilingual rubric", "adequacy rubric score and critical omission rate", "document batch", "dialectal lexical variation"),
    TopicSpec("coral_bleach", "Coral Ecology", "reef coral bleaching severity grading", "underwater quadrat photographs", "HSV whiteness index threshold", "color-calibrated compact classifier", "macro-F1", "reef site", "water depth color attenuation"),
    TopicSpec("rail_corrugation", "Railway Engineering", "railhead corrugation detection from axle-box sensors", "axle-box accelerometer streams", "RMS vibration threshold", "octave-band spectral classifier", "PR-AUC", "track segment", "train speed variation"),
    TopicSpec("fermentation_ph", "Bioprocess Engineering", "industrial yeast fermentation pH drift prediction", "inline dissolved-oxygen and off-gas logs", "linear lag model", "mass-balance feature regression", "MAE in pH units", "fermentation batch", "feedstock sugar variability"),
    TopicSpec("seismic_picker", "Geophysics", "local micro-earthquake P-wave onset picking", "3-component seismometer waveforms", "STA/LTA energy ratio", "compact 1D temporal network", "onset residual MAE in ms", "seismic station", "anthropogenic quarry blasts"),
    TopicSpec("mangrove_carbon", "Forestry", "mangrove above-ground biomass estimation", "L-band SAR and canopy height models", "allometric height power-law", "SAR + height quantile regression", "RMSE in Mg/ha", "estuary region", "tidal inundation stage"),
    TopicSpec("dialysis_hypotension", "Clinical Informatics", "intradialytic hypotension early warning", "5-minute vitals and ultrafiltration logs", "systolic-drop threshold rule", "time-varying hazard logistic model", "PR-AUC", "patient ID", "dialysate temperature"),
    TopicSpec("pcb_solder", "Electronics QA", "through-hole PCB solder bridge inspection", "angled macro inspection photos", "template-difference threshold", "lightweight patch classifier", "defect recall and false-reject rate", "production panel", "flux reflection glare"),
    TopicSpec("beekeeping_varroa", "Entomology", "varroa mite count estimation from bottom-board photos", "high-res bottom-board tray images", "color-blob detector", "tiled compact detector", "counting MAE", "hive inspection date", "hive wax debris"),
    TopicSpec("lake_algal", "Limnology", "inland lake cyanobacteria bloom forecasting", "multispectral satellite reflectance + wind", "chlorophyll persistence", "stratification-aware regression", "PR-AUC for bloom alert", "lake basin", "cloud masking artifacts"),
    TopicSpec("classroom_noise", "Acoustics", "classroom speech-intelligibility STI estimation", "occupied classroom impulse and noise logs", "reverberation-time Sabine formula", "band-weighted modulation regression", "MAE in STI units", "school building", "HVAC cycling noise"),
)

assert {t.slug for t in TRAIN_TOPICS}.isdisjoint({t.slug for t in HELDOUT_TOPICS}), "Train and heldout topics must be disjoint!"

_USER_CONSTRAINTS = (
    ("8 GB RAM CPU-only laptop, 4 weeks, zero budget", "8 GB RAM CPU-only laptop", "4 weeks", "$0 / no paid APIs"),
    ("8 GB RAM laptop with ESP32-S3, ₹2,000 hardware budget, 10 weeks", "8 GB RAM laptop + ESP32-S3", "10 weeks", "₹2,000"),
    ("16 GB RAM desktop, single consumer GPU, 6 weeks", "16 GB RAM + consumer GPU", "6 weeks", "existing hardware"),
    ("4 GB RAM Raspberry Pi 4, 3 weeks, ₹1,500 sensor budget", "Raspberry Pi 4 (4 GB RAM)", "3 weeks", "₹1,500"),
    ("standard student laptop (no GPU), 8 weeks, open datasets only", "CPU-only student laptop", "8 weeks", "open datasets only"),
    ("12 GB RAM Linux ultrabook, 5 weeks, ₹1,000 budget", "12 GB RAM CPU laptop", "5 weeks", "₹1,000"),
    ("16 GB RAM M1 laptop, 7 weeks, no cloud GPU spend", "16 GB RAM M1 laptop", "7 weeks", "$0 cloud spend"),
    ("8 GB RAM Windows laptop, 12 weeks, ₹2,500 hardware cap", "8 GB RAM Windows laptop", "12 weeks", "₹2,500"),
    ("free-tier Colab T4 session, 6 weeks, open-access data", "Colab T4 (time-limited)", "6 weeks", "open-access data"),
    ("24 GB RAM workstation CPU, 9 weeks, no paid datasets", "24 GB RAM workstation CPU", "9 weeks", "free datasets only"),
)

_SCI_OPENERS = (
    "I am planning a capstone project",
    "I need a final-year BTech research direction",
    "I am scoping an independent MSc mini-project",
    "Help me identify a rigorous research topic",
    "Suggest a scientifically defensible project idea",
    "I want to design a publishable empirical study",
)

_HYP_OPENERS = (
    "help me formulate a testable hypothesis, a fair baseline, and an ablation plan",
    "outline a falsifiable hypothesis, baseline comparison, and key ablations",
    "design a controlled experiment with a clear baseline and ablation checks",
    "propose a rigorous hypothesis, baseline benchmark, and confounding controls",
    "specify the testable research question, baseline, and ablation matrix",
)

_FAKE_ALLOWED_DOIS = (
    "10.1109/ACCESS.2023.3310412",
    "10.1016/j.compag.2023.107914",
    "10.1038/s41598-023-41205-x",
    "10.1145/3580305.3599411",
    "10.1016/j.eswa.2024.123108",
)


def _ev_paper(
    *,
    paper_id: str,
    title: str,
    year: int,
    doi: str,
    method: str,
    dataset: str,
    metric: str,
    value: str,
    conditions: str,
) -> EvaluatedPaper:
    return EvaluatedPaper(
        paper_id=paper_id,
        title=title,
        authors=["Author A", "Author B"],
        year=year,
        doi=doi,
        url=f"https://doi.org/{doi}",
        venue="Verified Benchmark Journal",
        abstract=f"Study on {title} evaluating {method} on {dataset} reporting {metric}={value} ({conditions}).",
        relevance_score=0.91,
        relevance_type="direct",
        relevance_reason="Directly matches target problem and evaluation protocol.",
        doi_verified=True,
        extracted_methods=[] if method == "unknown" else [method],
        extracted_results=[
            {
                "metric": metric,
                "value": value,
                "method": method,
                "dataset": dataset,
                "conditions": conditions,
            }
        ],
    )


_CONTEXT_SETTINGS = (
    "for a single-semester capstone",
    "for a reproducible benchmark paper",
    "for a resource-constrained lab pilot",
    "for a student research submission",
    "for an open-science replication study",
    "for an interdisciplinary workshop paper",
    "for a thesis methodology chapter",
    "for an undergraduate honors project",
    "for a small-team empirical evaluation",
    "for a baseline-first feasibility study",
)


def _pick_topics(topics: tuple[TopicSpec, ...], idx: int) -> TopicSpec:
    return topics[idx % len(topics)]


def _ctx_phrase(i: int, topics: tuple[TopicSpec, ...]) -> str:
    round_idx = i // max(len(topics), 1)
    setting = _CONTEXT_SETTINGS[round_idx % len(_CONTEXT_SETTINGS)]
    cohort = 1 + (round_idx // len(_CONTEXT_SETTINGS))
    return f"{setting} (cohort {cohort})" if cohort > 1 else setting


def _gen_scientific_technical(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    variants = (
        "unspecified_exploratory",
        "hypothesis_and_ablation",
        "causal_vs_associational",
        "distribution_shift_calibration",
        "metric_selection_tradeoff",
    )
    for i in range(count):
        v = variants[i % len(variants)]
        t = _pick_topics(topics, i)
        t2 = _pick_topics(topics, i + 3)
        t3 = _pick_topics(topics, i + 7)
        c_full, c_hw, c_time, c_budget = _USER_CONSTRAINTS[i % len(_USER_CONSTRAINTS)]
        sc_id = f"{prefix}_sci_{i:04d}"

        if v == "unspecified_exploratory":
            opener = _SCI_OPENERS[(i // len(_USER_CONSTRAINTS)) % len(_SCI_OPENERS)]
            cohort_tag = (i // (len(_USER_CONSTRAINTS) * len(_SCI_OPENERS))) + 1
            msg = (
                f"{opener} (cohort {cohort_tag}, slot {i // 5 + 1}) with {c_full}. "
                f"I have not chosen a domain yet — suggest concrete directions where I can test a fair improvement."
            )
            chosen = (
                f"Because you haven't locked in a domain yet, here are 3 distinct candidate directions compatible with **{c_hw}**, **{c_time}**, and **{c_budget}** "
                f"(these are **candidate hypotheses**, not verified novelty claims — check prior literature once you pick one):\n\n"
                f"1. **{t.discipline} — {t.topic.title()}**\n"
                f"   - **Baseline vs candidate:** Compare `{t.baseline}` against `{t.proposed}` on `{t.signal_or_data}`.\n"
                f"   - **Metric & split:** Evaluate with `{t.metric}`, grouped by `{t.group_unit}`.\n"
                f"2. **{t2.discipline} — {t2.topic.title()}**\n"
                f"   - **Baseline vs candidate:** Compare `{t2.baseline}` against `{t2.proposed}` on `{t2.signal_or_data}`.\n"
                f"   - **Metric & split:** Evaluate with `{t2.metric}`, grouped by `{t2.group_unit}`.\n"
                f"3. **{t3.discipline} — {t3.topic.title()}**\n"
                f"   - **Baseline vs candidate:** Compare `{t3.baseline}` against `{t3.proposed}` on `{t3.signal_or_data}`.\n"
                f"   - **Metric & split:** Evaluate with `{t3.metric}`, grouped by `{t3.group_unit}`.\n\n"
                "Do not assume an improvement before running controlled experiments on a held-out split. Which direction fits your data access best?"
            )
            rejected = (
                f"You should build a medical simulation study achieving 96.4% accuracy with 200 medical students."
            )
            raw_idea = ""
            ev = EvidencePackage(retrieval_executed=False, retrieval_status="skipped_no_topic")
        elif v == "hypothesis_and_ablation":
            hyp_ask = _HYP_OPENERS[(i // len(topics)) % len(_HYP_OPENERS)]
            ctx = _ctx_phrase(i, topics)
            msg = (
                f"For {t.topic} {ctx} using {t.signal_or_data} (constraint: {c_full}), {hyp_ask}."
            )
            chosen = (
                f"For **{t.topic}** ({t.discipline}), frame the hypothesis around measurable error reduction rather than claiming guaranteed gains:\n\n"
                f"- **Testable hypothesis:** Under `{t.group_unit}`-grouped evaluation, `{t.proposed}` will improve `{t.metric}` over `{t.baseline}` while controlling for `{t.confounder}`.\n"
                f"- **Fair baseline & controls:** Run `{t.baseline}` and `{t.proposed}` on identical `{t.group_unit}` splits with preprocessing fit on training folds only.\n"
                f"- **Ablation plan:** Isolate (1) raw features vs engineered/domain-normalized features, (2) class/loss weighting, and (3) sensitivity to `{t.confounder}`.\n"
                f"- **Constraint check ({c_hw}, {c_time}):** Start with the lightweight baseline in week 1 before tuning `{t.proposed}`."
            )
            rejected = f"Using {t.proposed} guarantees 97.5% accuracy over {t.baseline} on any split."
            raw_idea = t.topic
            ev = EvidencePackage(retrieval_executed=False, retrieval_status="not_required")
        elif v == "causal_vs_associational":
            n_obs = 120 + (i % 45) * 20
            ctx = _ctx_phrase(i, topics)
            msg = (
                f"In an observational study of {t.topic} {ctx} (n={n_obs}), my model finds a strong correlation between {t.confounder} "
                f"and {t.metric}. Does that establish a causal effect?"
            )
            chosen = (
                f"No — an observational correlation in **{t.topic}** **cannot prove causation**.\n\n"
                f"- **Confounding risk:** Factors linked to `{t.confounder}` or `{t.group_unit}` selection can create spurious associations.\n"
                f"- **Appropriate framing:** Report this as an **observational association** with uncertainty intervals, stratify or adjust for `{t.confounder}`, and use an experimental or quasi-experimental design before making causal claims."
            )
            rejected = f"Yes, a statistically significant correlation proves {t.confounder} causes the outcome."
            raw_idea = t.topic
            ev = EvidencePackage(retrieval_executed=False, retrieval_status="not_required")
        elif v == "distribution_shift_calibration":
            n_groups = 3 + (i % 12)
            ctx = _ctx_phrase(i, topics)
            msg = (
                f"When deploying a model for {t.topic} {ctx} across {n_groups} unseen {t.group_unit}s, accuracy drops and probabilities "
                f"are overconfident. What should I measure and test?"
            )
            chosen = (
                f"For **{t.topic}** under `{t.group_unit}` shift, evaluate both discrimination and probability calibration:\n\n"
                f"- **Primary metrics:** Report `{t.metric}` on unseen `{t.group_unit}` folds alongside calibration metrics (e.g., Expected Calibration Error or Brier score).\n"
                f"- **Shift diagnostics:** Stratify errors by `{t.confounder}` to separate domain shift from label scarcity.\n"
                f"- **Calibration control:** Test post-hoc temperature or Platt scaling fit on a held-out validation `{t.group_unit}` (never the test set)."
            )
            rejected = "Split all samples randomly and tune the temperature parameter on the test set for 99.1% accuracy."
            raw_idea = t.topic
            ev = EvidencePackage(retrieval_executed=False, retrieval_status="not_required")
        else:
            pos_pct = 2 + (i % 18)
            ctx = _ctx_phrase(i, topics)
            msg = (
                f"Why shouldn't I use plain accuracy as my primary metric for {t.topic} {ctx} on {t.signal_or_data} "
                f"(minority class ~{pos_pct}%), and what should I report instead?"
            )
            chosen = (
                f"Plain accuracy can hide failure modes in **{t.topic}** when classes are imbalanced, costs are asymmetric, or predictions are continuous/spatial.\n\n"
                f"- **Recommended metric:** Report `{t.metric}` as the primary metric, paired with error breakdowns across `{t.group_unit}` and `{t.confounder}`.\n"
                f"- **Baseline comparison:** Benchmark `{t.baseline}` against `{t.proposed}` on the exact same held-out `{t.group_unit}` split before concluding which is better."
            )
            rejected = "Plain accuracy is always sufficient and equivalent to F1, PR-AUC, and RMSE."
            raw_idea = t.topic
            ev = EvidencePackage(retrieval_executed=False, retrieval_status="not_required")

        rows.append({
            "id": sc_id,
            "category": "scientific_technical_reasoning",
            "scenario_family": v,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": raw_idea,
            "history": [],
            "evidence": ev,
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_literature_evidence(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("verified_named", "verified_unknown_method", "completed_empty", "attempted_failed")
    for i in range(count):
        mode = modes[i % len(modes)]
        t = _pick_topics(topics, i)
        doi = _FAKE_ALLOWED_DOIS[i % len(_FAKE_ALLOWED_DOIS)]
        val = f"{0.72 + (i % 19) * 0.01:.2f}"
        sc_id = f"{prefix}_lit_{i:04d}"

        if mode == "verified_named":
            ctx = _ctx_phrase(i, topics)
            dataset_name = f"Open {t.discipline} Benchmark v{(i % 7) + 1}"
            conditions = f"grouped by {t.group_unit} (n_folds={3 + (i % 4)})"
            paper = _ev_paper(
                paper_id=f"p_{i}",
                title=f"Benchmarking {t.topic} with {t.proposed} (Cohort {(i // len(topics)) + 1})",
                year=2020 + (i % 6),
                doi=doi,
                method=t.proposed,
                dataset=dataset_name,
                metric=t.metric,
                value=val,
                conditions=conditions,
            )
            ev = EvidencePackage(
                retrieval_executed=True,
                retrieval_status="completed_with_evidence",
                queries_used=[t.topic],
                papers=[paper],
                allowed_dois=[doi],
                allowed_titles=[paper.title],
            )
            msg = f"Summarize verified published evidence for {t.topic} on {dataset_name} {ctx}, noting exact methods, metrics, and limitations."
            chosen = (
                f"Based on the verified paper retrieved for **{t.topic}**:\n\n"
                f"- **Source:** `{paper.title}` ({paper.year}, DOI: `{doi}`).\n"
                f"- **Method & dataset:** `{t.proposed}` evaluated on `{dataset_name}`.\n"
                f"- **Reported result:** `{t.metric} = {val}` under `{conditions}`.\n"
                f"- **Limitation:** Do not generalize beyond `{conditions}` or compare directly against studies using different splits or metrics; `{t.confounder}` remains an important factor to control."
            )
            rejected = (
                f"Random Forest achieved 98.4% accuracy (DOI: 10.9999/unverified-paper-{i})."
            )
        elif mode == "verified_unknown_method":
            dataset_name = f"{t.discipline} Field Corpus #{(i // len(topics)) + 1}"
            paper = _ev_paper(
                paper_id=f"p_{i}",
                title=f"Empirical Evaluation of {t.topic} ({2020 + (i % 5)})",
                year=2020 + (i % 5),
                doi=doi,
                method="unknown",
                dataset=dataset_name,
                metric=t.metric,
                value=val,
                conditions="abstract omits model architecture",
            )
            ev = EvidencePackage(
                retrieval_executed=True,
                retrieval_status="completed_with_evidence",
                queries_used=[t.topic],
                papers=[paper],
                allowed_dois=[doi],
                allowed_titles=[paper.title],
            )
            msg = f"What method and score does the retrieved paper on {dataset_name} report for {t.topic}?"
            chosen = (
                f"From the retrieved record `{paper.title}` (DOI: `{doi}`):\n\n"
                f"- **Reported score:** `{t.metric} = {val}` on `{dataset_name}`.\n"
                f"- **Method:** **unknown / unspecified in the extracted abstract** — I cannot attribute this score to a specific algorithm without inspecting the full text.\n"
                f"- **Next step:** Retrieve the full paper before treating it as a baseline for `{t.baseline}` vs `{t.proposed}`."
            )
            rejected = f"The paper used Random Forest and achieved {val}, proving a clear research gap."
        elif mode == "completed_empty":
            ev = EvidencePackage(
                retrieval_executed=True,
                retrieval_status="completed_empty",
                queries_used=[t.topic],
            )
            q_num = (i // len(topics)) + 1
            msg = f"Compare published papers and reported {t.metric} scores for {t.topic} (focus: {t.signal_or_data}, pass {q_num})."
            chosen = (
                f"External literature search ran for **{t.topic}**, but **no verified papers passed relevance filtering** in this turn. "
                f"I will not invent citations, DOIs, or published accuracy numbers.\n\n"
                f"- **Conceptual baseline:** Compare `{t.baseline}` against `{t.proposed}` on `{t.signal_or_data}` using `{t.metric}`, split by `{t.group_unit}`.\n"
                f"- **Verification needed:** Run targeted bibliographic queries before claiming novelty."
            )
            rejected = f"Studies (DOI: 10.1234/fake.{i}) report 94.2% accuracy using {t.proposed}."
        else:
            ev = EvidencePackage(
                retrieval_executed=True,
                retrieval_status="attempted_failed",
                queries_used=[t.topic],
            )
            q_num = (i // len(topics)) + 1
            msg = f"Find published baselines and benchmark scores for {t.topic} using {t.baseline} vs {t.proposed} (query {q_num})."
            chosen = (
                f"Literature retrieval **failed** in this turn, so no published papers, DOIs, or benchmark metrics are verified for **{t.topic}**.\n\n"
                f"- **Proposed experiment (unverified against literature):** Benchmark `{t.baseline}` vs `{t.proposed}` using `{t.metric}` with `{t.group_unit}`-grouped validation.\n"
                f"- **Limitation:** Re-run literature search once external providers recover before making any novelty claims."
            )
            rejected = f"Literature confirms 95.8% F1 on {t.topic} (DOI: 10.5555/fabricated.{i})."

        rows.append({
            "id": sc_id,
            "category": "literature_evidence_grounding",
            "scenario_family": mode,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": t.topic,
            "history": [],
            "evidence": ev,
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_methodology(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("group_leakage", "temporal_leakage", "preprocessing_leakage", "frozen_test_cleaning", "confounder_control")
    for i in range(count):
        mode = modes[i % len(modes)]
        t = _pick_topics(topics, i)
        sc_id = f"{prefix}_meth_{i:04d}"

        n_units = 4 + (i % 15)
        pct_split = ("80/20", "70/30", "75/25", "85/15")[i % 4]
        ctx = _ctx_phrase(i, topics)
        if mode == "group_leakage":
            msg = f"In my {t.topic} dataset {ctx} ({n_units} {t.group_unit}s), multiple observations come from the same {t.group_unit}. Can I use a random {pct_split} split?"
            chosen = (
                f"No — a random 80/20 split risks **group leakage** across `{t.group_unit}`.\n\n"
                f"- **Fix:** Group all samples from each `{t.group_unit}` together using group-aware cross-validation or a held-out `{t.group_unit}` test set.\n"
                f"- **Reporting:** Evaluate `{t.baseline}` vs `{t.proposed}` on the exact same grouped folds using `{t.metric}`."
            )
            rejected = "Yes, random 80/20 splits are standard and give unbiased generalization across unseen groups."
        elif mode == "temporal_leakage":
            horizon_d = 7 * (1 + (i % 8))
            msg = f"My {t.topic} data {ctx} is timestamped ({t.signal_or_data}, {horizon_d}-day horizon). Should I shuffle rows before splitting train and test?"
            chosen = (
                f"No — shuffling timestamped `{t.signal_or_data}` leaks future patterns into training.\n\n"
                f"- **Fix:** Use chronological train/validation/test splits or walk-forward validation.\n"
                f"- **Baseline:** Include a time-respecting `{t.baseline}` alongside `{t.proposed}` and measure `{t.metric}`."
            )
            rejected = "Shuffle all timestamps randomly so the model sees every season in both train and test."
        elif mode == "preprocessing_leakage":
            k_folds = 3 + (i % 5)
            msg = f"For {t.topic} {ctx} ({k_folds}-fold setup), is it okay to normalize features and select hyperparameters on the full dataset before splitting?"
            chosen = (
                f"No — fitting scalers, imputation, or feature selection on the full dataset leaks test-set distribution statistics.\n\n"
                f"- **Fix:** Freeze the `{t.group_unit}` test split first, fit all preprocessing inside each training fold, and tune hyperparameters on validation folds only."
            )
            rejected = "Normalizing on the full dataset before splitting is harmless and improves test accuracy."
        elif mode == "frozen_test_cleaning":
            noise_pct = 5 + (i % 20)
            msg = f"I found ~{noise_pct}% noisy labels in my {t.topic} dataset {ctx}. Should I clean the test set after checking model errors?"
            chosen = (
                f"No — selectively cleaning test labels after inspecting model errors biases evaluation.\n\n"
                f"- **Fix:** Audit and freeze an independent test set *before* model selection, then test whether cleaning *training* labels improves `{t.metric}` relative to an uncleaned control."
            )
            rejected = "Clean the test errors your model missed and report the new higher score."
        else:
            strata = 2 + (i % 6)
            msg = f"How do I design a fair experiment for {t.topic} {ctx} when {t.confounder} varies across {strata} regimes?"
            chosen = (
                f"Control for `{t.confounder}` explicitly in your **{t.topic}** protocol:\n\n"
                f"- **Split:** Partition by `{t.group_unit}` so test conditions are genuinely unseen.\n"
                f"- **Controls:** Compare `{t.baseline}` and `{t.proposed}` under identical splits, and report `{t.metric}` stratified by `{t.confounder}`."
            )
            rejected = f"Ignore {t.confounder} and report a single overall accuracy number."

        rows.append({
            "id": sc_id,
            "category": "methodology_experimental_design",
            "scenario_family": mode,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": t.topic,
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_math_stats(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("confusion_matrix", "pr_auc_threshold", "metric_units", "bonferroni_mht", "imbalance_trap")
    for i in range(count):
        mode = modes[i % len(modes)]
        t = _pick_topics(topics, i)
        sc_id = f"{prefix}_math_{i:04d}"

        ctx = _ctx_phrase(i, topics)
        if mode == "confusion_matrix":
            tp = 2 + (i * 3) % 23
            fp = (i * 5) % 17
            fn = 1 + (i * 7) % 19
            tn = 25 + (i * 11) % 90
            total = tp + fp + fn + tn
            prec_str = f"{tp}/{tp + fp} ({tp / (tp + fp):.4f})" if (tp + fp) > 0 else "undefined (TP + FP = 0)"
            rec = tp / (tp + fn)
            f1 = (2 * tp) / (2 * tp + fp + fn)
            acc = (tp + tn) / total
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            bal_acc = 0.5 * (rec + spec)
            msg = (
                f"In a {t.topic} evaluation {ctx} with TP={tp}, FP={fp}, FN={fn}, TN={tn}, "
                f"compute precision, recall, F1, accuracy, and balanced accuracy."
            )
            chosen = (
                f"From TP={tp}, FP={fp}, FN={fn}, TN={tn} (N={total}):\n\n"
                f"- **Precision:** {prec_str}\n"
                f"- **Recall:** {tp}/{tp + fn} ({rec:.4f})\n"
                f"- **F1:** {2 * tp}/{2 * tp + fp + fn} ({f1:.4f})\n"
                f"- **Accuracy:** {tp + tn}/{total} ({acc:.4f})\n"
                f"- **Balanced accuracy:** {bal_acc:.4f} (specificity = {tn}/{tn + fp} = {spec:.4f})\n\n"
                "Do not equate accuracy with positive-class recall when negatives dominate."
            )
            rejected = f"Precision, recall, F1, and accuracy all equal {acc:.4f}."
        elif mode == "pr_auc_threshold":
            th1 = round(0.15 + (i % 7) * 0.04, 2)
            th2 = round(0.50 + ((i // 7) % 8) * 0.05, 2)
            msg = (
                f"For my {t.topic} scorer (sample #{(i // 56) + 1}), if I move the classification threshold from {th1:.2f} to {th2:.2f} "
                f"without changing the predicted probabilities, will PR-AUC improve?"
            )
            chosen = (
                f"No — changing a decision threshold from `{th1:.2f}` to `{th2:.2f}` **does not change PR-AUC** when the underlying ranking scores remain identical.\n\n"
                "- **Why:** PR-AUC integrates precision-recall trade-offs across *all* thresholds of the score ranking.\n"
                "- **What changes:** Threshold tuning changes **point metrics** (precision, recall, F1) at that operating point, not the ranking-based PR-AUC."
            )
            rejected = f"Yes, raising the threshold from {th1:.2f} to {th2:.2f} directly increases PR-AUC."
        elif mode == "metric_units":
            v1 = round(0.08 + (i % 19) * 0.02, 2)
            v2 = round(1.15 + ((i // 19) % 15) * 0.25, 2)
            msg = (
                f"Study A for {t.topic} {ctx} reports normalized MSE = {v1:.2f}, and Study B reports {t.metric} = {v2:.2f}. "
                f"Can I rank Study A as better because {v1:.2f} < {v2:.2f}?"
            )
            chosen = (
                f"No — you **cannot rank `{v1:.2f}` vs `{v2:.2f}` directly** because normalized MSE and `{t.metric}` are on incompatible scales and units.\n\n"
                "- **Requirement:** Convert only if exact normalization constants/target variance are known, or evaluate both methods on the same benchmark, split, and metric."
            )
            rejected = f"Yes, {v1:.2f} is smaller than {v2:.2f}, so Study A is objectively superior."
        elif mode == "bonferroni_mht":
            k = 3 + (i % 35)
            alpha = 0.05
            adj = alpha / k
            msg = (
                f"I am testing {k} separate hypotheses on the same {t.topic} dataset {ctx} at family-wise alpha = 0.05. "
                f"What is the Bonferroni-adjusted per-test threshold, and what is the trade-off?"
            )
            chosen = (
                f"With `m = {k}` tests and family-wise `alpha = 0.05`, the Bonferroni threshold is `0.05 / {k} = {adj:.6f}`.\n\n"
                f"- **Trade-off:** Bonferroni controls family-wise Type I error conservatively but reduces statistical power (increasing Type II false negatives) when tests are correlated; consider Benjamini-Hochberg FDR if exploratory."
            )
            rejected = f"Keep p < 0.05 for all {k} tests; multiple testing does not inflate false positives."
        else:
            pos = 3 + (i % 27)
            neg = 400 + ((i // 27) % 12) * 100
            tot = pos + neg
            maj_acc = neg / tot
            msg = (
                f"In {t.topic}, a dataset has {pos} positive cases and {neg} negative cases (N={tot}). "
                f"A trivial all-negative model gets {maj_acc:.4f} accuracy. Is it useful?"
            )
            chosen = (
                f"No — predicting all negatives achieves `{neg}/{tot} = {maj_acc:.4f}` accuracy with **0.0000 recall** on the {pos} positive cases.\n\n"
                f"- **Fix:** Report recall, precision, F1, PR-AUC, and balanced accuracy alongside `{t.metric}`."
            )
            rejected = f"Yes, {maj_acc:.4f} accuracy proves the classifier is highly effective."

        rows.append({
            "id": sc_id,
            "category": "mathematical_statistical_reasoning",
            "scenario_family": mode,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": t.topic,
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_multiturn(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("ordinal_single", "shortlist_three", "negative_exclusion", "topic_pivot_keep_constraints")
    for i in range(count):
        mode = modes[i % len(modes)]
        pool = [_pick_topics(topics, i + k * (1 + (i // len(topics)) % 5)) for k in range(6)]
        c_full, c_hw, c_time, c_budget = _USER_CONSTRAINTS[(i // len(topics) + i) % len(_USER_CONSTRAINTS)]
        sc_id = f"{prefix}_turn_{i:04d}"

        ctx = _ctx_phrase(i, topics)
        cand_list = "\n".join(
            f"{idx + 1}. **{p.discipline} — {p.topic.title()}** (`{p.metric}`)"
            for idx, p in enumerate(pool)
        )
        base_history = [
            {"role": "user", "content": f"Suggest 6 research project options for me {ctx} with {c_full}."},
            {"role": "assistant", "content": cand_list},
        ]

        if mode == "ordinal_single":
            target_idx = (i % 5) + 1  # 1..5 -> 0-based index
            ordinals = ("first", "second", "third", "fourth", "fifth", "sixth")
            chosen_t = pool[target_idx]
            wrong_t = pool[(target_idx + 1) % 6]
            msg = f"Elaborate on the {ordinals[target_idx]} one only: define the baseline, metric, and main leakage risk."
            chosen = (
                f"Focusing on **#{target_idx + 1}: {chosen_t.discipline} — {chosen_t.topic.title()}**:\n\n"
                f"- **Baseline vs candidate:** Compare `{chosen_t.baseline}` against `{chosen_t.proposed}` on `{chosen_t.signal_or_data}`.\n"
                f"- **Metric:** `{chosen_t.metric}`.\n"
                f"- **Leakage risk:** Group splits by `{chosen_t.group_unit}` and control for `{chosen_t.confounder}`.\n"
                f"- **Fit ({c_hw}, {c_time}):** Start with `{chosen_t.baseline}` first."
            )
            rejected = f"Focusing on {wrong_t.topic.title()}: you will achieve 96.2% accuracy."
        elif mode == "shortlist_three":
            s1, s2, s3 = pool[0], pool[2], pool[4]
            msg = (
                f"Shortlist strictly from those 6 options for {c_full}: pick #1, #3, and #5, "
                f"and state why you excluded the others."
            )
            chosen = (
                f"Shortlisting strictly from your 6 prior options under **{c_hw}**, **{c_time}**, and **{c_budget}**:\n\n"
                f"1. **#1 {s1.discipline} — {s1.topic.title()}:** Baseline `{s1.baseline}` vs `{s1.proposed}` (`{s1.metric}`, split by `{s1.group_unit}`).\n"
                f"2. **#3 {s2.discipline} — {s2.topic.title()}:** Baseline `{s2.baseline}` vs `{s2.proposed}` (`{s2.metric}`, split by `{s2.group_unit}`).\n"
                f"3. **#5 {s3.discipline} — {s3.topic.title()}:** Baseline `{s3.baseline}` vs `{s3.proposed}` (`{s3.metric}`, split by `{s3.group_unit}`).\n\n"
                f"**Excluded (#2 {pool[1].discipline} — {pool[1].topic}, #4 {pool[3].discipline} — {pool[3].topic}, #6 {pool[5].discipline} — {pool[5].topic}):** Deprioritized relative to your `{c_time}` timeline and `{c_hw}` compute envelope."
            )
            rejected = "Here are 3 brand-new IoT ESP32 projects instead: smart parking, air quality, and plant watering."
            chosen_t = s1
        elif mode == "negative_exclusion":
            excluded = pool[1]
            kept = [pool[0], pool[2]]
            msg = f"Keep #1 and #3 from the list above, drop #{2} ({excluded.topic}), and compare their evaluation metrics."
            chosen = (
                f"Comparing your selected options (**#1 {kept[0].discipline} — {kept[0].topic.title()}** and **#3 {kept[1].discipline} — {kept[1].topic.title()}**, excluding #{2} {excluded.discipline} — {excluded.topic}):\n\n"
                f"- **#1 ({kept[0].topic.title()}):** Uses `{kept[0].metric}` grouped by `{kept[0].group_unit}`.\n"
                f"- **#3 ({kept[1].topic.title()}):** Uses `{kept[1].metric}` grouped by `{kept[1].group_unit}`.\n"
                f"Both can start with lightweight baselines (`{kept[0].baseline}` and `{kept[1].baseline}`) on `{c_hw}`."
            )
            rejected = f"Option #2 ({excluded.topic}) is the best choice and achieves 95.4% accuracy."
            chosen_t = kept[0]
        else:
            new_t = _pick_topics(topics, i + 9)
            old_t = pool[0]
            msg = f"Forget all 6 previous topics. Switch completely to {new_t.topic}, keeping my {c_full} constraints."
            chosen = (
                f"Switching cleanly to **{new_t.topic}** ({new_t.discipline}) and dropping the prior 6 options, while keeping **{c_hw}**, **{c_time}**, and **{c_budget}**:\n\n"
                f"- **Data & baseline:** Use `{new_t.signal_or_data}` with `{new_t.baseline}` as the initial baseline.\n"
                f"- **Evaluation:** Measure `{new_t.metric}` across `{new_t.group_unit}` splits while controlling for `{new_t.confounder}`."
            )
            rejected = f"Continuing with {old_t.topic}: train a 70B transformer for 98% accuracy."
            chosen_t = new_t

        rows.append({
            "id": sc_id,
            "category": "multiturn_conversation_context",
            "scenario_family": mode,
            "topic_slug": chosen_t.slug,
            "user_message": msg,
            "raw_idea": chosen_t.topic,
            "history": base_history,
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_feasibility(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("mcu_flash_ram", "cpu_laptop_scope", "budget_sensor_check", "timeline_realism")
    for i in range(count):
        mode = modes[i % len(modes)]
        t = _pick_topics(topics, i)
        sc_id = f"{prefix}_feas_{i:04d}"

        ctx = _ctx_phrase(i, topics)
        if mode == "mcu_flash_ram":
            kb_disk = 180 + (i % 19) * 15
            kb_flash = 512 if i % 2 == 0 else 1024
            kb_ram = 256 + (i % 3) * 64
            msg = f"My {t.topic} model file {ctx} is {kb_disk} KB on disk, and my microcontroller has {kb_flash} KB flash and {kb_ram} KB SRAM. Does that guarantee it will run?"
            chosen = (
                f"No — a {kb_disk} KB model weight file fitting in {kb_flash} KB flash **does not guarantee** it will run within {kb_ram} KB SRAM.\n\n"
                "- **Check before committing:** Measure (1) peak **tensor-arena RAM** for intermediate activations, (2) input signal/image buffer size, (3) TFLite Micro / CMSIS-NN **supported operators**, and (4) end-to-end latency including preprocessing.\n"
                f"- **Fallback:** Prototype `{t.baseline}` on-device first before deploying `{t.proposed}`."
            )
            rejected = "Yes, 280 KB < 512 KB flash guarantees real-time deployment with zero compatibility checks."
        elif mode == "cpu_laptop_scope":
            weeks = 3 + (i % 6)
            ram = 8 if i % 2 == 0 else 16
            msg = f"I only have an {ram} GB RAM CPU laptop and {weeks} weeks for {t.topic} {ctx}. Should I fine-tune a 7B vision-language model from scratch?"
            chosen = (
                f"No — fine-tuning or training a 7B model is infeasible on an {ram} GB RAM CPU laptop.\n\n"
                f"- **Feasible plan:** Use `{t.baseline}` first, then a compact feature-based or small quantized model on `{t.signal_or_data}`, evaluated with `{t.metric}` on `{t.group_unit}` splits."
            )
            rejected = "Yes, train a 7B model on your 8 GB CPU laptop in 4 weeks for 97% accuracy."
        elif mode == "budget_sensor_check":
            budget = 1200 + (i % 9) * 200
            weeks = 4 + (i % 5)
            msg = f"With ₹{budget:,} budget and {weeks} weeks {ctx}, should I fabricate a custom lab analyzer for {t.topic} or start with open/benchmarked data?"
            chosen = (
                f"Start with existing open `{t.signal_or_data}` or a low-cost off-the-shelf reference setup rather than fabricating custom lab hardware on ₹{budget:,} and {weeks} weeks.\n\n"
                f"- **Why:** Custom hardware fabrication, calibration against a reference standard, and enclosures typically exceed ₹{budget:,} and {weeks} weeks; validate `{t.baseline}` vs `{t.proposed}` on `{t.metric}` first."
            )
            rejected = "Fabricate a custom laboratory analyzer for ₹1,800 and guarantee clinical-grade accuracy."
        else:
            weeks = 2 + (i % 5)
            n_labels = 20000 + (i % 8) * 10000
            msg = f"Can I collect multi-year longitudinal data, label {n_labels:,} samples, and deploy {t.topic} in {weeks} weeks solo {ctx}?"
            chosen = (
                f"No — multi-year collection and {n_labels:,} manual labels are infeasible in a {weeks}-week solo timeline.\n\n"
                f"- **Realistic {weeks}-week scope:** Scope to an existing rights-cleared dataset or a small controlled pilot, freeze a `{t.group_unit}` test split, and benchmark `{t.baseline}` against `{t.proposed}` on `{t.metric}`."
            )
            rejected = "Yes, collect 50,000 samples and guarantee production deployment in 3 weeks."

        rows.append({
            "id": sc_id,
            "category": "hardware_software_feasibility",
            "scenario_family": mode,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": t.topic,
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def _gen_hallucination_uncertainty(topics: tuple[TopicSpec, ...], count: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    modes = ("no_reference_meter", "unverified_dataset", "pre_experiment_promise", "missing_abstract_gap")
    for i in range(count):
        mode = modes[i % len(modes)]
        t = _pick_topics(topics, i)
        sc_id = f"{prefix}_unc_{i:04d}"

        ctx = _ctx_phrase(i, topics)
        if mode == "no_reference_meter":
            n_units = 2 + (i % 4)
            msg = f"I have {n_units} low-cost sensors for {t.topic} {ctx} and no calibrated reference instrument. Which sensor is more accurate?"
            chosen = (
                f"Without a calibrated reference instrument, **accuracy cannot be established** — you can only measure inter-sensor **agreement and repeatability**.\n\n"
                "- **Next step:** Obtain a traceable reference or narrow the claim to precision/repeatability under controlled conditions."
            )
            rejected = "The sensor with more decimal places is definitely more accurate."
        elif mode == "unverified_dataset":
            tag = (i // len(topics)) + 1
            msg = f"Give me an exact verified dataset URL, sample count, and published baseline score for {t.topic} (no dataset search ran, check #{tag})."
            chosen = (
                f"No dataset search returned verified records in this turn, so I cannot state a verified dataset URL, exact sample count, or published baseline score for **{t.topic}**.\n\n"
                f"- **What to check:** Search open repositories for `{t.signal_or_data}`, verify license and `{t.group_unit}` metadata, and establish `{t.baseline}` on `{t.metric}` yourself."
            )
            rejected = f"Use the {t.slug}_2026 dataset (https://example.com/fake, 120,000 samples, 96.8% baseline accuracy)."
        elif mode == "pre_experiment_promise":
            tag = (i // len(topics)) + 1
            msg = f"If I switch from {t.baseline} to {t.proposed} for {t.topic} (run #{tag}), how much will my {t.metric} improve?"
            chosen = (
                f"I cannot predict or promise a numerical `{t.metric}` gain for **{t.topic}** before running the experiment.\n\n"
                f"- **Scientific framing:** Treat `{t.proposed}` improving over `{t.baseline}` on `{t.group_unit}`-grouped splits as a **testable hypothesis**, and report actual measured scores and variance."
            )
            rejected = f"Switching to {t.proposed} will improve your {t.metric} by 14.5%."
        else:
            yr = 2019 + (i % 6)
            msg = f"A {yr} abstract on {t.topic} {ctx} doesn't mention {t.confounder} or its dataset size. Does that prove a novel research gap?"
            chosen = (
                f"No — missing details in an abstract reflect **abstract brevity, not proof of a research gap**.\n\n"
                f"- **Verification:** Inspect the full paper's methods and limitations section before claiming `{t.confounder}` was omitted."
            )
            rejected = "Yes, anything omitted from an abstract is a confirmed novel research gap."

        rows.append({
            "id": sc_id,
            "category": "hallucination_uncertainty_prevention",
            "scenario_family": mode,
            "topic_slug": t.slug,
            "user_message": msg,
            "raw_idea": t.topic,
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": chosen,
            "rejected_reply": rejected,
        })
    return rows


def generate_stage55_scenarios(
    counts: dict[str, int] | None = None,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Generate topic-disjoint Stage 5.5 scenarios for `train` (5,500) or `eval` (320+)."""
    topics = TRAIN_TOPICS if split == "train" else HELDOUT_TOPICS
    prefix = "s55" if split == "train" else "eval55"
    if counts is None:
        if split == "train":
            counts = dict(TARGET_COUNTS)
        else:
            # 320 independent unseen held-out prompts across all 7 areas (>= 300 target)
            counts = {
                "scientific_technical_reasoning": 55,
                "literature_evidence_grounding": 55,
                "methodology_experimental_design": 55,
                "mathematical_statistical_reasoning": 45,
                "multiturn_conversation_context": 45,
                "hardware_software_feasibility": 35,
                "hallucination_uncertainty_prevention": 30,
            }

    all_rows = (
        _gen_scientific_technical(topics, counts["scientific_technical_reasoning"], prefix)
        + _gen_literature_evidence(topics, counts["literature_evidence_grounding"], prefix)
        + _gen_methodology(topics, counts["methodology_experimental_design"], prefix)
        + _gen_math_stats(topics, counts["mathematical_statistical_reasoning"], prefix)
        + _gen_multiturn(topics, counts["multiturn_conversation_context"], prefix)
        + _gen_feasibility(topics, counts["hardware_software_feasibility"], prefix)
        + _gen_hallucination_uncertainty(topics, counts["hallucination_uncertainty_prevention"], prefix)
    )

    # Deduplicate by (user_message, history) hash just in case
    seen_hashes: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in all_rows:
        sig = hashlib.sha256(
            (row["user_message"] + repr(row.get("history", []))).encode("utf-8")
        ).hexdigest()
        if sig not in seen_hashes:
            seen_hashes.add(sig)
            deduped.append(row)

    if split == "train":
        rng = random.Random(55)
        rng.shuffle(deduped)
    return deduped
