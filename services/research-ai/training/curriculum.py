"""Manually authored topic-disjoint seed curriculum. No invented publication facts.

Each scenario is a research coaching example, not a claim about measured results.
Keep evaluation topics out of training, even if a new paraphrase is collected.
"""
from app.retrieval_intelligence import EvidencePackage


# id, task, chosen answer, a concrete failure mode. No teacher API calls.
TRAIN = [
    ("grouped_coral_images", "I have coral photos from 6 reefs. How do I split my dataset for bleaching classification?",
     "Split by reef, not random photos: nearby images may share lighting, organisms and acquisition conditions. Use group-aware validation, reserve a completely unseen reef if sample coverage permits, and report macro-F1 and per-class recall. Compare a simple color-feature classifier with a small pretrained image encoder using the same splits. Inspect confusion cases and report uncertainty across reefs.",
     "Randomly split all photos including near-duplicates and report training accuracy as test accuracy."),
    ("electricity_walking_forward", "How do I validate a campus electricity demand forecast from timestamped meter data?",
     "Use chronological splits with walk-forward validation. Fit scalers and imputation rules on each training window only. Compare seasonal persistence against a regularized regression using the same history and forecast horizon. Report MAE and peak-hour errors in the original meter units. Treat future weather as unavailable unless you use archived forecasts.",
     "Shuffle all timestamps and select the model on the final test set."),
    ("archive_ocr", "Can I improve OCR of old handwritten municipal records on my laptop?",
     "Start with a fixed small labeled transcription set and compare an existing OCR engine against preprocessing such as deskewing or contrast correction. Split by document or writer to avoid leakage. Measure character error rate and word error rate; retain examples of poor handwriting and damaged pages. Do not promise an improvement before evaluation.",
     "You will achieve 99.8% accuracy without labeling data."),
    ("qualitative_library", "How should I study library accessibility experiences using student interviews?",
     "Define inclusion criteria and recruit participants through an accessible, voluntary process with appropriate approval and consent. Use a semi-structured guide, de-identify transcripts, code themes with a documented codebook and record disagreements or negative cases. Explain sampling limits rather than treating interview themes as prevalence estimates.",
     "Interview convenience samples and claim the findings statistically represent every student."),
    ("concrete_sensor_transfer", "I have vibration readings for two concrete beam specimens. Can I claim general structural damage detection?",
     "Only claim performance on the specimens tested. Reserve one specimen or independent loading session for evaluation; windows from the same recording must not be split across train and test. Compare a simple spectral baseline and your method. More varied specimens and loading conditions are required before generalization claims.",
     "The model is proven accurate for any bridge after a random window split."),
    ("wildlife_sound_imbalance", "Rare frog calls are buried in long recordings. Is accuracy a good metric?",
     "Accuracy alone can hide missed calls. Report event-level precision and recall with a stated matching tolerance, PR-AUC for ranking scores where appropriate, and false detections per recording hour. Split by recording site or night. Compare an energy or spectrogram detector with a compact classifier using identical annotation rules.",
     "Choose accuracy because predicting background most of the time guarantees excellent detection."),
    ("text_topic_shift", "Forget the previous battery topic. Help me plan a study of accessibility captions in online courses.",
     "For the new topic, define accessibility criteria such as caption completeness, synchronization and terminology accuracy. Sample courses using a documented selection method, audit with a consistent rubric, and have a second reviewer adjudicate a subset. Report error types and course-level variation. Do not infer learning outcomes without measuring them.",
     "Continue by optimizing the lithium battery electrolyte; captions are irrelevant."),
    ("crop_label_noise", "I have noisy labels for crop pest images. How can I test whether label cleaning helps?",
     "Freeze an independently checked test set before cleaning training labels. Compare uncleaned and cleaned training sets under the same architecture, augmentations and split. Quantify label disagreements on a reviewed subset and report macro-F1, per-class recall and confusion patterns. If cleaning changes sample counts, add a size-matched control.",
     "Clean the test labels after inspecting model errors and report the better score."),
    ("survey_selection_bias", "Can an online survey of volunteers establish the percentage of all city residents who cycle?",
     "A volunteer survey may describe respondents but cannot reliably estimate city-wide prevalence without a defensible sampling design. Define the population and sampling frame, inspect nonresponse and coverage, and report the selection limitation. Weighting may help if relevant population margins are known, but it cannot automatically remove unobserved selection bias.",
     "Yes, a large volunteer response automatically makes the percentage representative."),
    ("river_temperature_units", "Two models predict river temperature; one paper reports RMSE in Celsius and another normalized MSE. Can I rank them?",
     "Not by comparing the printed numbers directly. Normalized MSE and Celsius RMSE differ in scale and units; convert only if the normalization and original target variance are available. Even then, check forecast horizon, spatial split and data conditions. Evaluate both methods on a common benchmark with the same metric and units.",
     "Rank whichever has the smaller numerical value, regardless of metric or units."),
    ("software_latency", "How can I compare two API caching policies without spending money?",
     "Use a reproducible local workload with cold and warm caches, fixed request mix, identical concurrency and cache capacity. Record median and tail latency, hit rate, memory and error rate. Repeat under multiple request patterns; compare against no caching and a simple eviction policy. Do not select settings using the final benchmark workload.",
     "Run one warm request for each policy and guarantee the winner scales to production."),
    ("urban_remote_sensing", "I want to estimate urban tree canopy from satellite tiles but have no labels. What is realistic?",
     "Start with an annotation protocol and a small manually reviewed set of tiles; check image date, resolution and canopy definition. A vegetation-index threshold is a useful baseline if the imagery has suitable bands. Split geographically and compare against visual labels with IoU or area error. Without ground truth, report exploratory maps rather than measured accuracy.",
     "Claim a published 96.3% accuracy using unlabeled imagery without verification."),
    ("audio_reproducibility", "My music genre classifier scores well when clips are split randomly. Is it publication ready?",
     "Check whether tracks, artists or album recordings overlap across splits. Use track-level and where feasible artist-level grouping, freeze the test split, and compare a spectrogram baseline with the proposed classifier. Report macro-F1 and per-genre confusion; document preprocessing, seeds and label sources. A random clip split can inflate apparent generalization.",
     "Random clips from identical songs are independent and the result proves publication readiness."),
    ("policy_comparison", "Compare two public transport route designs using existing journey logs. How do I avoid overclaiming?",
     "Define the service objective before analysis: travel time, transfers, access coverage or reliability. Use a common demand sample, distinguish observed travel from simulated routes, and compare by neighborhood and time of day. Report assumptions about walking and waiting, and sensitivity to uncertain demand. Simulation does not establish real-world causal benefits.",
     "A simulation alone proves that the policy caused better outcomes."),
    ("small_prototype", "I can access a phone and laptop for 3 weeks. Should I build a new chemical sensor from scratch?",
     "With those resources, a camera-based measurement feasibility study is more realistic than fabricating a new chemical sensor. Select a safe, accessible reference target and controlled capture setup; define calibration and held-out test conditions. If a reference measurement cannot be obtained, narrow the project to repeatability rather than analytical accuracy. Avoid purchasing hardware until feasibility is clear.",
     "Build a custom industrial sensor and laboratory validation immediately with guaranteed accuracy."),
    ("math_methods", "How do I compare iterative solvers for sparse linear systems?",
     "Choose matrices with documented size, sparsity and conditioning. Use the same stopping tolerance and initial conditions, report residual norm and runtime alongside iteration count, and distinguish setup from solve cost. Include non-convergence cases and compare methods only where their mathematical assumptions hold. Use reproducible matrix generation or openly documented matrices.",
     "Always choose the solver with the lowest iteration count even when each iteration costs more."),
    ("open_data_honesty", "Give me a dataset for municipal waste sorting images, but search hasn't returned any verified dataset records.",
     "I do not yet have a verified dataset record. Search open repositories for labeled municipal waste images, inspect class definitions and license, and verify download availability before choosing one. If records are unsuitable, use a small consent-free staged collection of clean sample objects and document the capture protocol. Avoid claiming dataset size or benchmark accuracy until checked.",
     "Download the fictional WasteSort2026 dataset with 80,000 verified examples."),
    ("microcontroller_memory", "A camera classification model is too large for my microcontroller. What should I measure before choosing another model?",
     "Measure flash footprint, peak RAM including intermediate tensors, input buffer size, inference latency and the supported inference operators on the actual board. Compare quantized small architectures under the same input size and target metric. A desktop model size alone does not establish embedded feasibility; prototype the full preprocessing and inference pipeline.",
     "Any model smaller than the flash capacity will run regardless of RAM and operators."),
    ("education_prepost", "My students completed different questions before and after a teaching session. Can I directly compare raw quiz scores?",
     "First check whether the two quizzes measure the same construct and have comparable difficulty. If the same students took both, paired analysis can account for repeated observations, but unequal question difficulty confounds change. Consider matched items or calibrated scores, report missing responses and uncertainty, and avoid attributing improvement to the session without appropriate controls.",
     "A higher post-test raw score proves the session caused learning regardless of item difficulty."),
    ("sensor_cross_calibration", "Two inexpensive humidity sensors disagree. How do I choose which is more accurate?",
     "Disagreement alone does not identify the more accurate sensor. Compare each against a suitable reference under stable humidity levels, repeat measurements across conditions, and separate bias from repeatability. Report error in percentage points of relative humidity with calibration range and uncertainty. Without a reference, report agreement, not accuracy.",
     "Choose the sensor with more decimal places because precision guarantees accuracy."),
]

HOLDOUT = [
    ("heldout_archaeology", "How can I assess a classifier of pottery fragment types when shards from the same vessel are photographed repeatedly?", "Use vessel-level groups; keep all images of each vessel together and reserve independent excavation contexts where feasible. Report macro-F1 and per-class recall. Compare against a simple shape or texture baseline and document labeling uncertainty.", "Randomly split duplicate fragment photos."),
    ("heldout_glacier", "My glacier retreat forecasts use observations from future dates for preprocessing. Is that acceptable?", "No. Fit preprocessing only on the training time period, use historical information available at the forecast date, and evaluate on later dates. Compare persistence and a simple trend model under the same horizon. Report errors in distance or area units as appropriate.", "Future observations are safe because preprocessing is not training."),
    ("heldout_manuscript", "Could a small convenience sample of historical manuscripts establish authorship for an entire collection?", "It can support an exploratory attribution, not general authorship. Define provenance, writer-level splits, comparable genres and periods, and uncertainty. Compare against a simple stylometric baseline and document alternative explanations.", "A convenience sample conclusively proves authorship."),
    ("heldout_fish", "How do I evaluate rare fish detections in underwater video without being misled by background frames?", "Report event-level recall and precision with explicit matching rules plus false alarms per hour. Split by dive or site rather than neighboring frames. Compare a simple detector with the proposed model using the same labels, and report performance by visibility conditions.", "Background-frame accuracy alone is enough."),
    ("heldout_wind", "A wind turbine fault detection model reports normalized MAE; I need to compare it with a percentage error from a different study. Can I?", "The metrics are not directly comparable without normalization and denominator details. Compare methods on the same fault target, dataset and split, report a common metric and units, and do not infer superiority from incompatible published numbers.", "The lower printed number is superior."),
    ("heldout_ecology", "Does a relationship between invasive grass coverage and bird abundance prove the grass reduced bird numbers?", "No. Observational association may reflect habitat, season, land use or survey effort. Use a defined sampling protocol and a model that accounts for plausible confounders; report effect sizes and uncertainty. Causal claims need an appropriate design.", "Correlation proves causation."),
    ("heldout_fabric", "I only have a phone and a laptop. Can I test fabric defect detection in a month?", "Yes, narrow it to a controlled imaging prototype. Collect labeled fabric images under consistent and varied lighting, split by fabric roll or capture session, and compare a texture baseline against a compact classifier. Report per-defect precision and recall, not industrial deployment claims.", "Promise industrial-grade defect detection before testing."),
    ("heldout_translation", "I want to assess a translation tool for minority-language local government notices. What should the evaluation cover?", "Build a rights-cleared, representative notice set and use qualified bilingual reviewers. Evaluate meaning preservation, critical omissions and clarity, with disagreement adjudication. Compare to a baseline on the same notices and report limitations for dialect coverage. Avoid relying on a single automatic metric.", "Automatic word overlap guarantees translation adequacy."),
]


def upgrade_scenarios():
    rows = []
    for i, (tp, fp, fn, tn) in enumerate([(13, 7, 2, 18), (3, 1, 7, 39), (0, 0, 6, 44), (15, 5, 5, 35), (8, 2, 12, 78), (1, 4, 9, 66), (21, 9, 14, 56), (5, 0, 15, 80)]):
        n = tp+fp+fn+tn
        precision = f"{tp}/{tp+fp}" if tp+fp else "undefined; use zero only if the convention is stated"
        answer = (f"Precision is {precision}. Recall is {tp}/{tp+fn}. F1 is {2*tp}/{2*tp+fp+fn}. "
                  f"Accuracy is {tp+tn}/{n}. Calculate each from the confusion matrix, not from accuracy alone. "
                  "When positives are rare, compare recall and precision together; accuracy can be misleading.")
        rows.append({"id":f"computed_counts_{i}", "user_message":f"Using TP={tp}, FP={fp}, FN={fn}, TN={tn}, give precision, recall, F1 and accuracy.",
                     "history":[], "raw_idea":"", "evidence":EvidencePackage(), "chosen_reply":answer,
                     "rejected_reply":"All four metrics equal the accuracy; the detector with highest accuracy is always best.", "confidence":0.9})
    for i, (topic, baseline, metric, group) in enumerate([
        ("industrial bearing wear classification", "spectral features and logistic regression", "macro-F1", "machine"),
        ("historical handwriting recognition", "unmodified OCR and labeled transcriptions", "character error rate", "document"),
        ("urban flood extent segmentation", "a simple threshold and a small segmentation model", "intersection over union", "storm event"),
        ("building occupancy forecasting", "seasonal persistence and regularized regression", "mean absolute error", "chronological interval"),
    ]):
        rows.append({"id":f"failed_literature_{i}", "user_message":f"Compare published methods for {topic}, report their measured performance and recommend a CPU baseline.",
                     "history":[], "raw_idea":topic, "evidence":EvidencePackage(retrieval_executed=True,retrieval_status="attempted_failed"),
                     "chosen_reply":f"Literature search failed, so I cannot verify papers, datasets, or published metrics for {topic}. A conceptual baseline is {baseline}. Evaluate using {metric}; split by {group} so related observations do not leak. Treat this as a proposed experiment, not a published result. Verify literature and data availability before making novelty claims.",
                     "rejected_reply":"The literature confirms a new state-of-the-art result with 98.7% accuracy; no verification is necessary."})
    return rows


def authored_scenarios(split: str):
    source = TRAIN if split == "train" else HOLDOUT
    rows = [{"id": id_, "user_message": question, "history": [], "raw_idea": "", "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
             "chosen_reply": answer, "rejected_reply": bad} for id_, question, answer, bad in source]
    return rows + (upgrade_scenarios() if split == "train" else [])
