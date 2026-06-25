import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split
import textgrid

SAMPLE_RATE = 22050
HOP_LENGTH  = 256


def extract_punctuation_after_words(text):
    raw_tokens = text.strip().split()
    result = []
    for tok in raw_tokens:
        m = re.search(r'([,.!?]+)$', tok)
        punct = None
        if m:
            p = m.group(1)
            if '?' in p:   punct = '?'
            elif '!' in p: punct = '!'
            elif '.' in p: punct = '.'
            elif ',' in p: punct = ','
        word = re.sub(r'[,.!?;:]+$', '', tok)
        result.append((word, punct))
    return result


def parse_textgrid(tg_path, normalized_text=None):
    tg         = textgrid.TextGrid.fromFile(tg_path)
    phone_tier = tg[1]

    punct_at_time = {}
    if normalized_text is not None:
        word_tier      = tg[0]
        word_punct_seq = extract_punctuation_after_words(normalized_text)
        word_ends = [(i.mark.strip(), i.maxTime)
                     for i in word_tier if i.mark.strip() != '']
        for idx, (label, end_time) in enumerate(word_ends):
            if idx < len(word_punct_seq):
                _, punct = word_punct_seq[idx]
                if punct is not None:
                    punct_at_time[round(end_time, 2)] = punct

    durations, phonemes = [], []
    for interval in phone_tier:
        p  = interval.mark.strip()
        sf = int(interval.minTime * SAMPLE_RATE / HOP_LENGTH)
        ef = int(interval.maxTime * SAMPLE_RATE / HOP_LENGTH)
        d  = ef - sf
        if p == '':
            matched = None
            for t, punct in punct_at_time.items():
                if abs(interval.minTime - t) < 0.05:
                    matched = punct
                    break
            p = matched if matched else 'sil'
        if d > 0:
            durations.append(d)
            phonemes.append(p)
    return phonemes, durations


class LJSpeechDataset(Dataset):
    def __init__(self, df, tg_dir, token2id, mel_mean, mel_std):
        self.tg_dir   = tg_dir
        self.token2id = token2id
        self.mel_mean = mel_mean
        self.mel_std  = mel_std
        self.text_map = dict(zip(df['id'], df['normalized']))

        self.samples = []
        for _, row in df.iterrows():
            sid = row['id']
            has_npy = all(os.path.exists(f"LJSpeech-1.1/{d}/{sid}.npy")
                          for d in ['mels', 'pitch', 'energy', 'durations'])
            has_tg  = os.path.exists(f"{tg_dir}/{sid}.TextGrid")
            if has_npy and has_tg:
                self.samples.append(sid)
        print(f"valid samples: {len(self.samples)}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sid  = self.samples[idx]
        text = self.text_map[sid]
        phonemes, durations = parse_textgrid(f"{self.tg_dir}/{sid}.TextGrid", text)
        phoneme_ids = [self.token2id.get(p, self.token2id['<unk>']) for p in phonemes]

        mel    = np.load(f"LJSpeech-1.1/mels/{sid}.npy")
        pitch  = np.load(f"LJSpeech-1.1/pitch/{sid}.npy")
        energy = np.load(f"LJSpeech-1.1/energy/{sid}.npy")
        dur    = np.array(durations)

        T      = int(dur.sum())
        mel    = mel[:, :T]
        pitch  = pitch[:T]
        energy = energy[:T]

        pitch = np.log(pitch + 1)
        voiced = pitch[pitch > 0]
        if len(voiced) > 0:
            pitch = np.where(pitch > 0,
                             (pitch - voiced.mean()) / (voiced.std() + 1e-8),
                             0.0)

        mel = (mel - self.mel_mean) / (self.mel_std + 1e-8)

        return {
            'phoneme_ids': torch.tensor(phoneme_ids, dtype=torch.long),
            'mel':         torch.tensor(mel,         dtype=torch.float32),
            'pitch':       torch.tensor(pitch,       dtype=torch.float32),
            'energy':      torch.tensor(energy,      dtype=torch.float32),
            'durations':   torch.tensor(dur,         dtype=torch.long)
        }


def collate_fn(batch):
    phoneme_ids = pad_sequence([b['phoneme_ids'] for b in batch],
                                batch_first=True, padding_value=0)
    durations   = pad_sequence([b['durations']   for b in batch],
                                batch_first=True, padding_value=0)
    pitch       = pad_sequence([b['pitch']       for b in batch],
                                batch_first=True, padding_value=0)
    energy      = pad_sequence([b['energy']      for b in batch],
                                batch_first=True, padding_value=0)
    N_MELS      = batch[0]['mel'].shape[0]
    max_mel_len = max(b['mel'].shape[1] for b in batch)
    mel_padded  = torch.zeros(len(batch), N_MELS, max_mel_len)
    for i, b in enumerate(batch):
        mel_padded[i, :, :b['mel'].shape[1]] = b['mel']
    return dict(phoneme_ids=phoneme_ids, mel=mel_padded,
                pitch=pitch, energy=energy, durations=durations)


def get_dataloaders(df_clean, tg_dir, token2id, mel_mean, mel_std,
                    batch_size=32, num_workers=2):
    df_train, df_val = train_test_split(df_clean, test_size=0.1, random_state=42)
    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)

    args = dict(tg_dir=tg_dir, token2id=token2id,
                mel_mean=mel_mean, mel_std=mel_std)

    train_dataset = LJSpeechDataset(df_train, **args)
    val_dataset   = LJSpeechDataset(df_val,   **args)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                               shuffle=True,  collate_fn=collate_fn,
                               num_workers=num_workers)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                               shuffle=False, collate_fn=collate_fn,
                               num_workers=num_workers)
    return train_loader, val_loader
