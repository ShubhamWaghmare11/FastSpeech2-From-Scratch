import os
import json
import shutil
import numpy as np
import torch
import torch.optim as optim
import pandas as pd
from tqdm import tqdm

from model import FastSpeech2, FastSpeech2Loss
from dataset import get_dataloaders, parse_textgrid

SAMPLE_RATE      = 22050
N_FFT            = 1024
HOP_LENGTH       = 256
WIN_LENGTH       = 1024
N_MELS           = 80
EPOCHS           = 200
BATCH_SIZE       = 32
ACCUM_STEPS      = 2
WARMUP_STEPS     = 4000
D_MODEL          = 256
CHECKPOINT_EVERY = 10
LR_SCALE         = 0.5
LSTM_LR_SCALE    = 0.1
DRIVE_DIR        = '/content/drive/MyDrive/fastspeech2_v4'
CKPT_DIR         = f'{DRIVE_DIR}/checkpoints'


def build_vocab(df_clean, tg_dir):
    all_phonemes = set()
    for _, row in df_clean.iterrows():
        tg_path = f"{tg_dir}/{row['id']}.TextGrid"
        if os.path.exists(tg_path):
            phonemes, _ = parse_textgrid(tg_path, row['normalized'])
            all_phonemes.update(phonemes)

    special_tokens = ['<pad>', '<unk>', 'sil', 'spn']
    punct_tokens   = [p for p in [',', '.', '!', '?'] if p in all_phonemes]
    phoneme_list   = sorted(all_phonemes - {'spn', 'sil'} - set(punct_tokens))
    vocab          = special_tokens + phoneme_list + punct_tokens
    token2id       = {t: i for i, t in enumerate(vocab)}
    return token2id


def compute_mel_stats(df_clean):
    import librosa
    all_mel = []
    for _, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='mel stats'):
        m = f"LJSpeech-1.1/mels/{row['id']}.npy"
        if os.path.exists(m):
            all_mel.append(np.load(m))
    all_mel  = np.concatenate(all_mel, axis=1)
    return all_mel.mean(), all_mel.std()


def run_epoch(model, loader, criterion, optimizer, scheduler,
              device, accum_steps, train=True):
    model.train() if train else model.eval()
    totals = {'loss': 0, 'mel': 0, 'dur': 0, 'pitch': 0, 'energy': 0}
    optimizer.zero_grad()

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for step, batch in enumerate(loader):
            phoneme_ids   = batch['phoneme_ids'].to(device)
            mel_target    = batch['mel'].to(device)
            pitch_target  = batch['pitch'].to(device)
            energy_target = batch['energy'].to(device)
            durations     = batch['durations'].to(device)

            mel_pred, dur_pred, pitch_pred, energy_pred = model(
                phoneme_ids, durations, pitch_target, energy_target)
            loss, ml, dl, pl, el = criterion(
                mel_pred, dur_pred, pitch_pred, energy_pred,
                mel_target, durations.float(), pitch_target, energy_target)

            if train:
                (loss / accum_steps).backward()
                if (step + 1) % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            totals['loss']   += loss.item()
            totals['mel']    += ml.item()
            totals['dur']    += dl.item()
            totals['pitch']  += pl.item()
            totals['energy'] += el.item()

    n = len(loader)
    return {k: v/n for k, v in totals.items()}


def save_checkpoint(epoch, model, optimizer, scheduler, train_loss, val_loss, vocab_size):
    os.makedirs('checkpoints', exist_ok=True)
    local_path = f"checkpoints/epoch_{epoch:03d}.pt"
    torch.save({
        'epoch':           epoch,
        'model_state':     model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'train_loss':      train_loss,
        'val_loss':        val_loss,
        'vocab_size':      vocab_size,
    }, local_path)
    shutil.copy(local_path, f"{CKPT_DIR}/epoch_{epoch:03d}.pt")


def main():
    from google.colab import drive
    drive.mount('/content/drive')
    os.makedirs(CKPT_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device} | gpu: {torch.cuda.get_device_name(0)}")

    df_full  = pd.read_csv('LJSpeech-1.1/metadata.csv', sep='|', header=None,
                            names=['id', 'raw', 'normalized'])
    df_clean = df_full.dropna(subset=['normalized']).reset_index(drop=True)
    df_clean = df_clean[df_clean['id'].apply(
        lambda x: os.path.exists(f"LJSpeech-1.1/wavs/{x}.wav"))].reset_index(drop=True)

    token2id = build_vocab(df_clean, 'mfa_output')
    with open('LJSpeech-1.1/vocab.json', 'w') as f:
        json.dump(token2id, f)
    with open(f'{DRIVE_DIR}/vocab.json', 'w') as f:
        json.dump(token2id, f)
    print(f"vocab size: {len(token2id)}")

    mel_mean, mel_std = compute_mel_stats(df_clean)
    np.save('LJSpeech-1.1/mel_stats.npy', np.array([mel_mean, mel_std]))
    np.save(f'{DRIVE_DIR}/mel_stats.npy', np.array([mel_mean, mel_std]))

    train_loader, val_loader = get_dataloaders(
        df_clean, 'mfa_output', token2id, mel_mean, mel_std,
        batch_size=BATCH_SIZE)

    vocab_size = len(token2id)
    model      = FastSpeech2(vocab_size=vocab_size).to(device)
    criterion  = FastSpeech2Loss(pitch_contour_weight=3.0)

    lstm_params  = [p for n, p in model.named_parameters()
                    if n.startswith('variance_adaptor.pitch_predictor')]
    other_params = [p for n, p in model.named_parameters()
                    if not n.startswith('variance_adaptor.pitch_predictor')]

    optimizer = optim.Adam([
        {'params': other_params, 'lr': 1.0},
        {'params': lstm_params,  'lr': 1.0},
    ], betas=(0.9, 0.98), eps=1e-9)

    def lr_lambda_other(step):
        step = max(step, 1)
        return LR_SCALE * (D_MODEL ** -0.5) * min(step ** -0.5, step * WARMUP_STEPS ** -1.5)

    def lr_lambda_lstm(step):
        step = max(step, 1)
        return LSTM_LR_SCALE * LR_SCALE * (D_MODEL ** -0.5) * min(step ** -0.5, step * WARMUP_STEPS ** -1.5)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda_other, lr_lambda_lstm])

    start_epoch   = 1
    best_val_loss = float('inf')

    os.makedirs('checkpoints', exist_ok=True)
    ckpts = sorted([f for f in os.listdir('checkpoints') if f.startswith('epoch_')])
    if ckpts:
        ckpt = torch.load(f"checkpoints/{ckpts[-1]}", map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        print(f"resumed from epoch {ckpt['epoch']}")

    print(f"\ntraining {EPOCHS} epochs | params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'epoch':>6} | {'train':>8} | {'val':>8} | {'mel':>8} | {'dur':>8} | {'pitch':>8} | lr")
    print("-" * 80)

    for epoch in range(start_epoch, EPOCHS + 1):
        train_m = run_epoch(model, train_loader, criterion, optimizer,
                             scheduler, device, ACCUM_STEPS, train=True)
        val_m   = run_epoch(model, val_loader, criterion, optimizer,
                             scheduler, device, ACCUM_STEPS, train=False)
        lr = scheduler.get_last_lr()[0]

        print(f"{epoch:>6} | {train_m['loss']:>8.4f} | {val_m['loss']:>8.4f} | "
              f"{val_m['mel']:>8.4f} | {val_m['dur']:>8.4f} | {val_m['pitch']:>8.4f} | {lr:.2e}")

        if val_m['loss'] < best_val_loss:
            best_val_loss = val_m['loss']
            torch.save(model.state_dict(), f"{CKPT_DIR}/best_model.pt")
            with open(f"{CKPT_DIR}/model_config.json", 'w') as f:
                json.dump({'vocab_size': vocab_size, 'best_epoch': epoch,
                           'best_val_loss': best_val_loss}, f)

        if epoch % CHECKPOINT_EVERY == 0:
            save_checkpoint(epoch, model, optimizer, scheduler,
                            train_m['loss'], val_m['loss'], vocab_size)

    print(f"\nbest val loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
