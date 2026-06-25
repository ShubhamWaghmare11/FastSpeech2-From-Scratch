import re
import json
import numpy as np
import torch
import librosa
import soundfile as sf

from model import FastSpeech2

SAMPLE_RATE = 22050
N_FFT       = 1024
HOP_LENGTH  = 256
WIN_LENGTH  = 1024


def load_model(ckpt_path, vocab_json, mel_stats_path, device):
    with open(vocab_json) as f:
        token2id = json.load(f)
    mel_mean, mel_std = np.load(mel_stats_path)

    model = FastSpeech2(vocab_size=len(token2id)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"loaded — vocab: {len(token2id)} | params: {sum(p.numel() for p in model.parameters()):,}")
    return model, token2id, mel_mean, mel_std


def text_to_phonemes(text, token2id):
    from g2p_en import G2p
    g2p = G2p()

    text   = re.sub(r"[^\w\s,.!?']", '', str(text))
    text   = re.sub(r'\s+', ' ', text).strip()
    chunks = re.split(r'([,.!?])', text)

    phonemes = []
    for chunk in chunks:
        chunk = chunk.strip()
        if chunk in [',', '.', '!', '?']:
            phonemes.append(chunk)
        elif chunk:
            phonemes.extend([p for p in g2p(chunk) if p != ' '])
    return phonemes


def synthesize(text, model, token2id, mel_mean, mel_std, device, speed=1.0):
    phonemes    = text_to_phonemes(text, token2id)
    phoneme_ids = [token2id.get(p, token2id['<unk>']) for p in phonemes]
    ids_tensor  = torch.tensor(phoneme_ids, dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        mel_pred, _, _, _ = model(ids_tensor)

    if speed != 1.0:
        new_T    = int(mel_pred.shape[2] / speed)
        mel_pred = torch.nn.functional.interpolate(
            mel_pred, size=new_T, mode='linear', align_corners=False)

    mel_db    = mel_pred.squeeze(0).cpu().numpy() * mel_std + mel_mean
    mel_power = librosa.db_to_power(mel_db)

    #griffin-lim for quick testing — swap for HiFi-GAN in production
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power, sr=SAMPLE_RATE, n_fft=N_FFT,
        hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.9
    return audio, mel_db


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, token2id, mel_mean, mel_std = load_model(
        ckpt_path='checkpoints/best_model.pt',
        vocab_json='LJSpeech-1.1/vocab.json',
        mel_stats_path='LJSpeech-1.1/mel_stats.npy',
        device=device)

    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Is this text to speech system working correctly?",
        "Hello, my name is an AI. I was built from scratch.",
    ]

    for i, text in enumerate(sentences):
        audio, _ = synthesize(text, model, token2id, mel_mean, mel_std, device)
        sf.write(f'output_{i+1}.wav', audio, SAMPLE_RATE)
        print(f"[{i+1}] {text} ({len(audio)/SAMPLE_RATE:.2f}s)")
