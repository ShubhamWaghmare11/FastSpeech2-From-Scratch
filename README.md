# TTS From Scratch

End-to-end text-to-speech system built from scratch in PyTorch. Implements FastSpeech 2 (acoustic model) and HiFi-GAN (vocoder), both trained on LJSpeech from the ground up — no pretrained components.

## Audio Samples

| Version | Description |
|---------|-------------|
| [v3_output.wav](samples/v3_output.wav) | FastSpeech 2 V3 + HiFi-GAN |
| [v4_output.wav](samples/v4_output.wav) | FastSpeech 2 V4 (punctuation tokens + BiLSTM pitch) + HiFi-GAN |

## Pipeline

```
Text → G2P → Phoneme sequence → FastSpeech 2 → Mel spectrogram → HiFi-GAN → Audio
```

FastSpeech 2 is non-autoregressive — it predicts the full mel spectrogram in one forward pass using a variance adaptor (duration, pitch, energy predictors). HiFi-GAN uses a generator + multi-period + multi-scale discriminator setup to convert mel spectrograms to waveforms.

## What's implemented from scratch

**FastSpeech 2**
- FFT blocks (multi-head attention + conv feed-forward)
- Variance adaptor with duration, pitch (BiLSTM), and energy predictors
- Length regulator for non-autoregressive mel generation
- Contour-aware pitch loss (MSE + delta term)
- Punctuation-aware phoneme tokenization

**HiFi-GAN**
- Generator with multi-receptive field fusion (MRF) blocks
- Multi-Period Discriminator (MPD) — 5 sub-discriminators, periods [2,3,5,7,11]
- Multi-Scale Discriminator (MSD) — 3 scales with average pooling
- Feature matching loss + mel reconstruction loss (librosa filterbank via torch.stft)

**Preprocessing pipeline**
- Montreal Forced Aligner (MFA) for phoneme-level alignment
- Librosa mel/pitch/energy extraction
- Punctuation-aware TextGrid parsing

## Training

**Dataset:** LJSpeech (13,100 single-speaker English samples)

**FastSpeech 2 V4**
- 200 epochs, A100 GPU, batch 64 (32 × 2 accum)
- Transformer warmup schedule (4000 steps)
- BiLSTM pitch predictor with separate lower LR (10x reduction)

**HiFi-GAN**
- Phase 1: 300 epochs on ground-truth mels (LJSpeech)
- Phase 2: 50-epoch fine-tune on FastSpeech 2 predicted mels
- Both phases: batch 32, AdamW, LR 2e-4, ExponentialLR decay

## Bugs found and fixed

**1. Silence token omission**

MFA TextGrids use empty-string labels for silence intervals. The original parsing code skipped them entirely with `if p == '': continue`. This caused duration sums to be ~3x too short, making generated audio far shorter than the actual utterance. Fix: map empty labels to `sil` token.

```python
#before
if p == '': continue

#after
if p == '': p = 'sil'
```

**2. Pitch normalization**

Raw YIN pitch values (80–400 Hz range) fed directly into the loss caused explosions (~300k). Fix: zero out unvoiced frames below 80Hz or above 400Hz, apply log scale, then per-utterance normalization on voiced frames only.

**3. HiFi-GAN training data mismatch (the hard one)**

HiFi-GAN was initially trained pairing FastSpeech 2 *predicted* mels with real LJSpeech audio. This is fundamentally unlearnable — predicted mels have no sample-level correspondence to any real waveform, so the generator can only learn volume modulation from this signal. 180 epochs produced nothing but buzz regardless of hyperparameter tuning.

Fix: train on ground-truth mels extracted directly from the same wavs used as targets, using identical librosa parameters. Then fine-tune on FastSpeech 2 predicted mels in a second shorter pass.

**4. mel_loss representation mismatch**

The mel reconstruction loss inside HiFi-GAN training was using `torchaudio.transforms.MelSpectrogram` with default parameters (`n_fft=400`, `n_mels=128`, `power=2.0`), completely different from the librosa config used for data extraction (`n_fft=1024`, `n_mels=80`, `power=1.0`). Generator was optimizing for the wrong mel representation. Fix: reimplement mel_loss using librosa's filterbank directly via `torch.stft`.

## Ablation: V3 vs V4

| Change | Effect |
|--------|--------|
| V3 baseline (conv pitch, no punctuation) | flat, monotonous output |
| + punctuation tokens | audibly more natural pacing and pauses ✅ |
| + BiLSTM pitch predictor | pitch contour tracking improved, oversmoothing partially reduced |
| + contour-aware pitch loss | pitch delta matching added alongside MSE |

The single most audible improvement was punctuation-aware tokenization — inserting `,` `.` `!` `?` as explicit tokens so the model learns pause and intonation patterns at sentence boundaries.

## Project structure

```
fastspeech2/
  model.py      — architecture (encoder, variance adaptor, decoder)
  dataset.py    — LJSpeechDataset with punctuation-aware TextGrid parsing
  train.py      — training loop
  inference.py  — text → mel spectrogram

hifigan/
  model.py      — generator + MPD + MSD
  dataset.py    — HiFiGANDataset (GT log-mels paired with wavs)
  loss.py       — GAN losses + librosa-based mel reconstruction loss
  inference.py  — mel → audio

samples/        — audio samples
```

## Usage

```python
import torch
from fastspeech2.inference import load_model, synthesize
from hifigan.inference import load_generator, mel_to_audio

device = torch.device('cuda')

fs2, token2id, mel_mean, mel_std = load_model(
    ckpt_path='checkpoints/fs2_best.pt',
    vocab_json='vocab.json',
    mel_stats_path='mel_stats.npy',
    device=device)

gen = load_generator('checkpoints/hifigan_best.pt', device)

audio, mel = synthesize("Hello, this is a test.", fs2, token2id, mel_mean, mel_std, device)
audio      = mel_to_audio(mel, gen, device)
```

Speaking rate control (FastSpeech 2 advantage over autoregressive models):

```python
#speed=0.8 faster, speed=1.3 slower
audio, mel = synthesize("Hello world.", fs2, token2id, mel_mean, mel_std, device, speed=1.3)
```

## References

- Ren et al., [FastSpeech 2: Fast and High-Quality End-to-End Text to Speech](https://arxiv.org/abs/2006.04558)
- Kong et al., [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646)
- Dataset: [LJSpeech](https://keithito.com/LJ-Speech-Dataset/)
