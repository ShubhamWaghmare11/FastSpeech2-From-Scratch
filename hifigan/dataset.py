import os
import numpy as np
import torch
import torch.nn.functional as F
import librosa
from torch.utils.data import Dataset, DataLoader

SAMPLE_RATE  = 22050
HOP_LENGTH   = 256
SEGMENT_SIZE = 8192


class HiFiGANDataset(Dataset):
    #mel_dir should contain ground-truth log-mels extracted from wavs
    #wav_dir should contain the corresponding wav files
    def __init__(self, mel_dir, wav_dir, segment_size=SEGMENT_SIZE, split='train'):
        self.mel_dir      = mel_dir
        self.wav_dir      = wav_dir
        self.segment_size = segment_size

        all_ids = [f[:-4] for f in os.listdir(mel_dir) if f.endswith('.npy')]
        self.file_ids = sorted([s for s in all_ids
                                 if os.path.exists(f"{wav_dir}/{s}.wav")])
        self.file_ids = self.file_ids[:-500] if split == 'train' else self.file_ids[-500:]
        print(f"hifigan dataset [{split}]: {len(self.file_ids)} samples")

    def __len__(self): return len(self.file_ids)

    def __getitem__(self, idx):
        sid     = self.file_ids[idx]
        mel_log = np.load(f"{self.mel_dir}/{sid}.npy")
        audio, _ = librosa.load(f"{self.wav_dir}/{sid}.wav", sr=SAMPLE_RATE)

        audio_len = mel_log.shape[1] * HOP_LENGTH
        if len(audio) < audio_len:
            audio = np.pad(audio, (0, audio_len - len(audio)))
        else:
            audio = audio[:audio_len]

        mel_tensor   = torch.tensor(mel_log, dtype=torch.float32)
        audio_tensor = torch.tensor(audio,   dtype=torch.float32)

        frames = self.segment_size // HOP_LENGTH
        if audio_tensor.shape[0] >= self.segment_size:
            max_start    = audio_tensor.shape[0] - self.segment_size
            start_sample = torch.randint(0, max_start + 1, (1,)).item()
            start_frame  = start_sample // HOP_LENGTH
            audio_tensor = audio_tensor[start_sample:start_sample + self.segment_size]
            mel_tensor   = mel_tensor[:, start_frame:start_frame + frames]
        else:
            audio_tensor = F.pad(audio_tensor, (0, self.segment_size - audio_tensor.shape[0]))
            mel_tensor   = F.pad(mel_tensor,   (0, frames - mel_tensor.shape[1]))

        return mel_tensor, audio_tensor


def get_dataloaders(mel_dir, wav_dir, batch_size=32, num_workers=4):
    train_dataset = HiFiGANDataset(mel_dir, wav_dir, split='train')
    val_dataset   = HiFiGANDataset(mel_dir, wav_dir, split='val')

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                               shuffle=True,  num_workers=num_workers,
                               pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_dataset,   batch_size=1,
                               shuffle=False, num_workers=2)
    return train_loader, val_loader
