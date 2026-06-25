import torch
import torch.nn.functional as F
import librosa
import numpy as np

SAMPLE_RATE = 22050
N_FFT       = 1024
HOP_LENGTH  = 256
WIN_LENGTH  = 1024
N_MELS      = 80
FMIN        = 0
FMAX        = 8000

#build these once and reuse — same librosa params as training data extraction
_mel_fb = torch.tensor(
    librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX),
    dtype=torch.float32)
_hann   = torch.hann_window(WIN_LENGTH)


def _logmel(wav, device):
    mel_fb = _mel_fb.to(device)
    hann   = _hann.to(device)
    wav    = wav.squeeze(1)
    spec   = torch.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                        window=hann, return_complex=True).abs()
    mel = torch.matmul(mel_fb, spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def discriminator_loss(real_outputs, gen_outputs):
    loss = 0
    for dr, dg in zip(real_outputs, gen_outputs):
        loss += torch.mean((1 - dr)**2) + torch.mean(dg**2)
    return loss


def generator_loss(disc_outputs):
    loss = 0
    for dg in disc_outputs:
        loss += torch.mean((1 - dg)**2)
    return loss


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl - gl))
    return loss * 2


def mel_loss(audio_real, audio_fake):
    device = audio_real.device
    return F.l1_loss(_logmel(audio_fake, device), _logmel(audio_real, device)) * 45
