import torch
import numpy as np
import librosa
import soundfile as sf

from model import Generator


SAMPLE_RATE = 22050


def load_generator(ckpt_path, device):
    gen = Generator().to(device)
    gen.load_state_dict(torch.load(ckpt_path, map_location=device))
    gen.eval()
    gen.remove_weight_norm()
    print(f"generator loaded — {sum(p.numel() for p in gen.parameters()):,} params")
    return gen


def mel_to_audio(mel_db, generator, device):
    #expects dB mel from FastSpeech2 — converts to log before generator
    mel_power  = librosa.db_to_power(mel_db)
    mel_log    = np.log(np.clip(mel_power, 1e-5, None))
    mel_tensor = torch.tensor(mel_log, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        audio = generator(mel_tensor)
        audio = audio.squeeze().cpu().numpy()

    audio = audio / (np.max(np.abs(audio)) + 1e-8) * 0.9
    return audio


if __name__ == '__main__':
    import sys
    sys.path.append('../fastspeech2')
    from inference import load_model, synthesize

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    fs2, token2id, mel_mean, mel_std = load_model(
        ckpt_path='../fastspeech2/checkpoints/best_model.pt',
        vocab_json='../fastspeech2/LJSpeech-1.1/vocab.json',
        mel_stats_path='../fastspeech2/LJSpeech-1.1/mel_stats.npy',
        device=device)

    gen = load_generator('checkpoints/best_generator.pt', device)

    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Is this text to speech system working correctly?",
        "Hello, my name is an AI. I was built from scratch.",
    ]

    for i, text in enumerate(sentences):
        _, mel_db = synthesize(text, fs2, token2id, mel_mean, mel_std, device)
        audio     = mel_to_audio(mel_db, gen, device)
        sf.write(f'output_{i+1}.wav', audio, SAMPLE_RATE)
        print(f"[{i+1}] {text} ({len(audio)/SAMPLE_RATE:.2f}s)")
