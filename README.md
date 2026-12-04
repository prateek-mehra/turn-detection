# Turn Detection

## Summary

## Objective

Build a model to predict whether a speaker has completed their turn (`endpoint`) or is likely to continue speaking (`continue`) using only audio signals.

---

# Experiment 1: Handcrafted Acoustic Features + XGBoost

### Features

- Energy statistics
  - mean_energy
  - std_energy
  - max_energy
  - final_energy
  - energy_slope
- Pitch statistics
  - mean_pitch
  - std_pitch
  - pitch_slope
- Silence statistics
  - mean_silence
  - max_silence
  - num_silences
- Duration

### Results

| Metric | Score |
|----------|----------|
| F1 | 0.690 |
| ROC-AUC | 0.753 |

### Ablation Study

| Feature Group | ROC-AUC |
|---------------|----------|
| Duration | 0.482 |
| Pitch | 0.518 |
| Silence | 0.528 |
| Energy | 0.749 |
| Energy + Pitch | 0.750 |
| Full Model | 0.753 |

### Key Findings

- Energy-related features contain almost all predictive signal.
- Duration is effectively non-informative.
- Silence statistics contribute very little.
- Handcrafted features plateau around **0.75 ROC-AUC**.

---

# Experiment 2: Whisper Tiny Embeddings + XGBoost

### Approach

Used a pretrained **Whisper Tiny encoder** as a frozen feature extractor.

Pipeline:

```text
Audio
-> Whisper Tiny Encoder
-> Mean-Pooled Embedding
-> XGBoost
```

No Whisper parameters were updated during training.

### Results

| Training Samples | F1 | ROC-AUC |
|-----------------|------|----------|
| 2,000 | 0.718 | 0.805 |
| 5,000 | 0.777 | 0.842 |
| 10,000 | 0.761 | 0.848 |

### Key Findings

- Learned speech representations significantly outperform handcrafted features.
- Performance improves consistently with additional training data.
- Whisper embeddings capture conversational cues beyond simple energy, pitch, and silence statistics.

---

# Threshold Optimization

The default classification threshold (0.50) was optimized on validation predictions.

| Threshold | F1 |
|------------|------|
| 0.50 | 0.761 |
| 0.36 | 0.787 |

### Final Model Performance

| Metric | Score |
|----------|----------|
| F1 | **0.787** |
| ROC-AUC | **0.848** |

---

# Final Comparison

| Model | F1 | ROC-AUC |
|---------|---------|---------|
| Handcrafted Features + XGBoost | 0.690 | 0.753 |
| Whisper Embeddings + XGBoost | 0.761 | 0.848 |
| Whisper Embeddings + XGBoost (Optimized Threshold) | **0.787** | **0.848** |

---

# Conclusion

A lightweight handcrafted-feature baseline achieved **0.690 F1** and **0.753 ROC-AUC**, with energy dynamics emerging as the dominant acoustic cue for endpoint detection.

Replacing handcrafted features with frozen **Whisper Tiny embeddings** improved performance substantially, reaching **0.848 ROC-AUC** and **0.787 F1**, demonstrating that pretrained speech representations capture richer turn-taking information than manually engineered acoustic statistics.

The experiments show that **representation learning provides significantly greater gains than additional feature engineering**, making pretrained speech encoders a strong foundation for endpoint detection systems.

## Experiment Reports

## Experiment 1: Handcrafted Acoustic Features + XGBoost | Report

### Objective

Establish a lightweight baseline for turn endpoint detection using handcrafted acoustic features before exploring neural approaches.

---

### Dataset Observations

- Analyzed ~20k streamed samples.
- Labels are balanced (~50% endpoint, ~50% continue).
- Dataset is highly multilingual (English, Hindi, Spanish, Russian, etc.).
- `spoken_text` is missing for all inspected samples, making this an audio-only task.

#### Key EDA Findings

| Observation | Finding |
|------------|----------|
| Utterance duration | Nearly identical across classes (7.67s vs 7.59s) |
| End fillers | Strongly associated with continuation |
| Final energy | Lower for completed turns |
| Final pause duration | Weak signal |

---

### Features

#### Energy
- mean_energy
- std_energy
- max_energy
- final_energy
- energy_slope

#### Pitch
- mean_pitch
- std_pitch
- pitch_slope

#### Silence
- mean_silence
- max_silence
- num_silences

#### Duration
- duration

Total Features: **12**

---

### Model

**Algorithm:** XGBoost Classifier

**Train/Test Split:** 80/20 (stratified)

---

### Results

| Metric | Score |
|----------|----------|
| Accuracy | 0.688 |
| Precision | 0.680 |
| Recall | 0.699 |
| F1 | 0.690 |
| ROC-AUC | 0.753 |

---

### Feature Importance

Top contributing features:

1. final_energy
2. mean_energy
3. mean_pitch
4. std_pitch
5. energy_slope

Lowest contributing features:

- num_silences
- max_silence
- mean_silence

---

### Ablation Study

| Feature Group | ROC-AUC |
|---------------|----------|
| Duration | 0.482 |
| Pitch | 0.518 |
| Silence | 0.528 |
| Energy | 0.749 |
| Energy + Pitch | 0.750 |
| Full Model | 0.753 |

---

### Key Takeaways

- Energy-based features account for almost all predictive performance.
- Pitch provides only marginal additional value.
- Silence statistics are surprisingly weak predictors.
- Duration is effectively non-informative.
- A simple acoustic-feature baseline achieves **69% F1** and **75% ROC-AUC**.

---

### Conclusion

Turn completion appears to be primarily encoded through **energy dynamics and prosodic cues** rather than utterance length or simple silence statistics. While handcrafted features provide a strong lightweight baseline, performance appears to plateau around **0.75 ROC-AUC**, motivating the use of learned audio representations in the next experiment.

#### Next Experiment

```text
Whisper Tiny Encoder
        |
Audio Embeddings
        |
Classification Head
```

## Experiment 2: Whisper Embeddings + XGBoost | Report

### Motivation

Experiment 1 showed that handcrafted acoustic features achieved a strong baseline (ROC-AUC 0.753) but appeared to plateau. To capture richer speech representations, pretrained Whisper Tiny embeddings were used instead of manually engineered features.

### Approach

Audio was passed through the Whisper Tiny encoder and mean pooled across the temporal dimension to obtain a fixed-length embedding.

Pipeline:

```text
Audio
-> Whisper Tiny Encoder
-> Mean Pooling
-> XGBoost Classifier
```

### Results

| Metric | Score |
|----------|----------|
| Accuracy | 0.700 |
| Precision | 0.689 |
| Recall | 0.750 |
| F1 | 0.718 |
| ROC-AUC | 0.805 |

### Comparison with Baseline

| Model | F1 | ROC-AUC |
|----------|----------|----------|
| Handcrafted Features + XGBoost | 0.690 | 0.753 |
| Whisper Embeddings + XGBoost | 0.718 | 0.805 |

### Key Insight

Whisper embeddings improved ROC-AUC by approximately 5 percentage points, indicating that pretrained speech representations capture conversational cues that are not fully represented by handcrafted energy, pitch, and silence statistics.

### Conclusion

Learned audio representations outperform manually engineered acoustic features for endpoint detection, making Whisper-based approaches a promising direction for further experimentation.

## Inference Guide

Install dependencies:

```bash
pip install -r requirements.txt
```

Load Whisper Tiny and the trained XGBoost classifier:

```python
from transformers import WhisperProcessor, WhisperModel
from xgboost import XGBClassifier
import torch

processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
whisper_model = WhisperModel.from_pretrained("openai/whisper-tiny")
whisper_model.eval()

classifier = XGBClassifier()
classifier.load_model("xgb_turn_detector.json")
```

Extract a Whisper embedding:

```python
def extract_embedding(waveform, sample_rate=16000):
    inputs = processor(
        waveform,
        sampling_rate=sample_rate,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = whisper_model.encoder(inputs.input_features)

    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embedding
```

Run inference on an audio file:

```python
import librosa

waveform, sr = librosa.load("input.wav", sr=16000)
embedding = extract_embedding(waveform, sr)

proba = classifier.predict_proba(embedding.reshape(1, -1))[0, 1]

prediction = "endpoint" if proba >= 0.36 else "continue"

{
    "prediction": prediction,
    "endpoint_probability": float(proba),
}
```

The notebook uses an optimized endpoint threshold of `0.36`.

## Future prospects

The results above are offline scores on clips. In a live voice agent, end-of-turn detection trades response latency against cutting the speaker off. Next steps:

1. **The baseline that ships in practice.** Add Silero VAD with a silence timeout (300, 500 and 800 ms). The model has to beat this, not only the handcrafted features.
2. **A streaming metric.** For each turn end, measure the time to decision and the false cut-in rate, and plot the model and the VAD timeouts on the same curve.
3. **Streaming inference.** Run on a sliding 1–2 s window. Measure Whisper Tiny encoder latency on CPU, then try a quantized ONNX export or a smaller encoder, with a p95 target of about 50 ms.
4. **Per-language results and text fusion.** The data is multilingual, so report results per language (Hindi included). Then test adding the partial ASR transcript as an input, as an ablation.
5. **Code, not only a notebook.** Move the pipeline into `src/` with tests and a small inference API.
6. **Use it in a live agent.** Plug it into [Guru](https://github.com/prateek-mehra/guru) so a learner can interrupt hands-free instead of pressing `M`.
