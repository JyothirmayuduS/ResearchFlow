## Research Problem and Novelty Analysis

The actual research problem in your proposal is not just measuring heart rate, but maintaining signal fidelity when dynamic physical movement creates optical interference that closely matches or overlaps the true cardiac frequency. In wrist-worn photoplethysmography (PPG), wrist acceleration during walking and jogging modulates the optical path length, shifts the sensor relative to cutaneous capillary beds, and introduces periodic motion artefacts (MAs) that easily fool conventional peak-detection algorithms.

### Contribution Statement

We propose an adaptive signal-processing pipeline that leverages accelerometer-guided spectral subtraction and temporal filtering to suppress motion-induced frequency leakage during dynamic walking and jogging.

*Enabling stack:* Your implementation relies on a low-cost microcontroller unit, an optical PPG sensor module (such as the MAX30102), an integrated 3-axis accelerometer, and lightweight digital filtering routines executed on the edge.

*What is not novel:* Simply deploying an off-the-shelf bandpass filter or computing standard moving averages on raw PPG waveforms is well-studied and insufficient for high-motion tasks like jogging.

## Closely Related Academic Research

Recent literature demonstrates how advanced signal processing and deep learning attempt to solve motion-corrupted wrist PPG. The table below outlines key findings and gaps from recent studies.

| Paper | DOI | Metric (with method tag) | Other methods in abstract | Gap |
|---|---|---|---|----|
| Replacing Attention With Modality-Wise Convolution for Energy-Efficient PPG-Based Heart Rate Estimation Using Knowledge Distillation (2026) | 10.1109/jbhi.2025.3580474 | method=unknown | MAE = 22.6 % |
| method=unknown | MAE = 4.81 BPM | quantization | Heavy attention mechanisms demand too much power for low-cost microcontrollers, requiring efficient distillation models. |
| CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sensing of Wearable Heart Rate under Motion (2026) | n/a (arXiv:2607.18818v1) | method=unknown | MAE = 5.33 BPM |
| method=unknown | MAE = 10.8to6.2 BPM | LSTM | Supervised baselines degrade significantly on high-motion windows, necessitating causal decoding and multi-estimator agreement. |
| An Agent Architecture with Tools and Memory for Selective Correction of Wrist PPG Heart Rate Estimates (2026) | n/a (arXiv:2610.30688v1) | method=unknown | MAE = 9.09to4.45 bpm | (none named in abstract) | Single-model corrections can worsen individual error windows; selective correction architectures are needed to gate bad estimates. |

## Methods Comparison

To build a low-cost wearable system, you must choose an architectural approach that balances computational limits with motion resilience. The comparison below weighs your options.

| Method | Good At | Fails At | Fits Student Constraints? ||
|---|---|---|---|---|
| Conventional Peak Detection | Extremely low memory footprint; instant execution on basic microcontrollers | Completely fails during walking and jogging due to motion artefact misclassification | No (this is your baseline to beat) ||
| Adaptive Filtering (LMS / RLS) | Real-time tracking; uses accelerometer reference to subtract linear noise | Struggles with non-linear skin deformation and harmonic motion artefacts | Yes (ideal primary method for a final-year project) ||
| Recurrent Neural Networks (LSTM) | Captures temporal cardiac dynamics across multi-second windows | High RAM and latency overhead on low-cost microcontrollers | Optional (good for offline validation if edge deployment is secondary) ||

*Why this matters:* If you jump straight to complex neural networks without a signal processing baseline, you risk spending all your time debugging model weights instead of understanding how physical motion corrupts optical sensors.

## Datasets and Evaluation Protocol

### Free Public Datasets

*   **PPG-DaLiA:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/495/ppg+dalia) — Excellent for benchmarking daily activities and pretraining, though sensor hardware differs from a custom student build.
*   **PhysioNet Wrist PPG During Exercise:** [PhysioNet Wrist PPG](https://physionet.org/content/wrist/) — Provides treadmill walking and jogging sequences paired with reference chest ECG data.

*Why public datasets matter:* They allow you to test your code against standard benchmarks before collecting primary data. However, you must still collect your own recordings because public datasets rarely match the exact placement, strap tension, and noise profile of your custom hardware.

### Evaluation Targets and Coaching Priors

*   **Metric:** Mean Absolute Error (MAE) measured in beats per minute (bpm).
*   **Reference Ground Truth:** Synchronized chest-strap ECG (or a reliable clinical pulse oximeter).
*   **Validation Split:** Leave-one-subject-out cross-validation to prove the algorithm generalizes to unseen users rather than just memorizing one subject's gait.
*   **Coaching Targets:**
    *   Weak: MAE greater than 10 bpm during jogging.
    *   Acceptable: MAE between 5.0 and 8.0 bpm during jogging.
    *   Strong: MAE below 5.0 bpm during both walking and jogging.

*Why subject-held-out splits matter:* If you train and test on segments from the same person, your model learns individual skin tone and pulse morphology quirks, leading to artificially inflated accuracy scores that collapse on new users.

## Recommended Methodology and Implementation Plan

1.  **Hardware Assembly & Data Logging:** Wire your wrist PPG sensor and 3-axis accelerometer to a microcontroller. Log synchronized raw PPG, accelerometer, and reference chest-strap data to an SD card during controlled trials.
2.  **Protocol Execution:** Record at least 5 subjects performing 3 minutes of resting, 3 minutes of steady walking, and 3 minutes of jogging.
3.  **Establish Baseline:** Implement a standard peak-detection algorithm on raw PPG and calculate the baseline MAE against the chest strap separately for walk and jog.
4.  **Ablation Study:** Compare (a) raw peak detection, (b) bandpass-filtered PPG, and (c) your accelerometer-fused adaptive filter.
5.  **Write-Up:** Document how motion artefacts distort the frequency spectrum and report your final error metrics stratified by activity type.

## Limitations and Risks

*   **Sensor Slip:** Loose wristbands cause massive signal dropouts during jogging that no algorithm can mathematically recover.
*   **Motion Overlap:** If a subject jogs at 120 steps per minute and their heart rate is also 120 beats per minute, the motion frequency directly masks the cardiac peak.

*Why tracking these risks matters:* Reviewers and examiners will immediately test your device with a loose strap or a matching cadence. Anticipating these failure modes in your evaluation section shows true engineering rigor.

## Suggested Literature Search Queries

*   `wrist PPG motion artifact cancellation adaptive filtering`
*   `accelerometer assisted heart rate estimation walking jogging`

Would you like to discuss how to structure the accelerometer-reference subtraction filter for your microcontroller?

## Verified literature

| Paper | DOI | Year | Method | Metric | Value | Quote |
|
|--- |
|--- |
|--- |
|--- |
|--- |
|--- |
|--- |
| Replacing Attention With Modality-Wise Convolution for Energy-Efficient PPG-Base | 10.1109/jbhi.2025.3580474 | 2026 | unknown | MAE | 22.6 % | The teacher and student are evaluated on two datasets: a) PPG-DaLiA the most extensive ava |
| Replacing Attention With Modality-Wise Convolution for Energy-Efficient PPG-Base | 10.1109/jbhi.2025.3580474 | 2026 | unknown | MAE | 4.81 BPM | The student model is further compressed using post-training quantization and deployed on t |
| CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sens | n/a | 2026 | unknown | MAE | 5.33 BPM | In the ring-platform benchmark, the best supervised baseline reaches 5.33 BPM mean absolut |
| CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sens | n/a | 2026 | unknown | MAE | 10.8to6.2 BPM | Reporting only the most-confident 50% of motion windows reduces motion MAE from 10.8 to 6. |
| Weighted Iterative Complex Demodulation for High-Resolution Instantaneous Freque | 10.1109/jbhi.2025.3561323 | 2025 | unknown | MAE | 4.99 bpm | In PPG-based heart rate (HR) estimation across 55 subjects, wi-TFCD achieves a mean absolu |
| hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones | 10.1109/percom56429.2023.10099317 | 2021 | unknown | MAE | 3.02 | With data collected from 20 subjects over four activities, we demonstrate that hEARt, our  |
| Dual Wavelength Photoplethysmography Framework for Heart Rate Calculation. | 10.3390/s22249955 | 2022 | unknown | MAE | 1.22 | DWL yielded a Mean Absolute Error (MAE) of 1.22 0.57 BPM, Mean Absolute Error Percentage ( |
| Dual Wavelength Photoplethysmography Framework for Heart Rate Calculation. | 10.3390/s22249955 | 2022 | unknown | MAE | 0.95 | DWL yielded a Mean Absolute Error (MAE) of 1.22 0.57 BPM, Mean Absolute Error Percentage ( |
| Soft, Multi-Wavelength Photoplethysmography Enables Reliable Neonatal Blood Pres | 10.1002/advs.76775 | 2026 | unknown | MAE | 9.67 | In a held-out segment-level test set without excluding samples based on signal quality (n  |
| Respiratory Monitoring in Motion: An Overview of Wearable Methods and Algorithmi | 10.3390/bios16060306 | 2026 | unknown | n/a | verify full text | Advances in wearable device and sensor technologies progressively shift respiratory monito |
| An Agent Architecture with Tools and Memory for Selective Correction of Wrist PP | n/a | 2026 | unknown | MAE | 9.09to4.45 bpm | In backend analysis of four prototype recordings from one participant, ten-estimator macro |

## Citations
- Replacing Attention With Modality-Wise Convolution for Energy-Efficient PPG-Based Heart Rate Estimation Using Knowledge Distillation. (2026). https://doi.org/10.1109/jbhi.2025.3580474
- CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sensing of Wearable Heart Rate under Motion (2026)
- Weighted Iterative Complex Demodulation for High-Resolution Instantaneous Frequencies in Low-Frequency PPG Signals From Wearable Devices. (2025). https://doi.org/10.1109/jbhi.2025.3561323
- hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones (2021). https://doi.org/10.1109/percom56429.2023.10099317
- Dual Wavelength Photoplethysmography Framework for Heart Rate Calculation. (2022). https://doi.org/10.3390/s22249955
- Soft, Multi-Wavelength Photoplethysmography Enables Reliable Neonatal Blood Pressure Monitoring Via Error Stratification. (2026). https://doi.org/10.1002/advs.76775
- Respiratory Monitoring in Motion: An Overview of Wearable Methods and Algorithmic Approaches for Reliable Assessment. (2026). https://doi.org/10.3390/bios16060306
- An Agent Architecture with Tools and Memory for Selective Correction of Wrist PPG Heart Rate Estimates (2026)

## Evaluation from retrieved abstracts
- MAE = 22.6 %; method: unknown; source: 10.1109/jbhi.2025.3580474
- MAE = 4.81 BPM; method: unknown; source: 10.1109/jbhi.2025.3580474
- MAE = 5.33 BPM; method: unknown; source: CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sensing of Wearable Heart Rate under Motion
- MAE = 10.8to6.2 BPM; method: unknown; source: CITRUS: Candidate Inference and Temporal-tracking for Reliable, Unobtrusive Sensing of Wearable Heart Rate under Motion
- MAE = 4.99 bpm; method: unknown; source: 10.1109/jbhi.2025.3561323
- MAE = 3.02; method: unknown; source: 10.1109/percom56429.2023.10099317
- MAE = 1.22; method: unknown; source: 10.3390/s22249955
- MAE = 0.95; method: unknown; source: 10.3390/s22249955
- MAE = 9.67; method: unknown; source: 10.1002/advs.76775
- MAE = 9.09to4.45 bpm; method: unknown; source: An Agent Architecture with Tools and Memory for Selective Correction of Wrist PPG Heart Rate Estimates

## Dataset sources
Search these verified portals with the problem terms. Portal roots are verified;
specific dataset records are not claimed until you open and cite them.
Suggested search terms: develop low-cost wearable wrist ppg heart-rate
- Kaggle (Kaggle): https://www.kaggle.com/datasets [status=verified_portal]
- UCI Machine Learning Repository (University of California, Irvine): https://archive.ics.uci.edu [status=verified_portal]
- Figshare (Figshare): https://figshare.com [status=verified_portal]
- Zenodo (CERN / OpenAIRE): https://zenodo.org [status=verified_portal]
- IEEE DataPort (IEEE): https://ieee-dataport.org [status=verified_portal]
- Papers with Code (Papers with Code): https://paperswithcode.com/datasets [status=verified_portal]
- OpenML (OpenML): https://www.openml.org [status=verified_portal]
