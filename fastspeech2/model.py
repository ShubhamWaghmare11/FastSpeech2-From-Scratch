import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class FFTBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, kernel_size=9, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True)
        self.norm1   = nn.LayerNorm(d_model)
        self.conv1   = nn.Conv1d(d_model, d_ff, kernel_size, padding=kernel_size//2)
        self.conv2   = nn.Conv1d(d_ff, d_model, kernel_size, padding=kernel_size//2)
        self.norm2   = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        attn, _ = self.attention(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn))
        c = F.relu(self.conv1(x.transpose(1, 2)))
        c = self.conv2(c).transpose(1, 2)
        return self.norm2(x + self.dropout(c))


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=2, d_ff=1024,
                 n_layers=4, kernel_size=9, dropout=0.1):
        super().__init__()
        self.embedding    = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model)
        self.fft_blocks   = nn.ModuleList(
            [FFTBlock(d_model, n_heads, d_ff, kernel_size, dropout)
             for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, phoneme_ids):
        mask = (phoneme_ids == 0)
        x    = self.dropout(self.pos_encoding(self.embedding(phoneme_ids)))
        for fft in self.fft_blocks:
            x = fft(x, key_padding_mask=mask)
        return x, mask


class VariancePredictor(nn.Module):
    def __init__(self, d_model=256, d_inner=256, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv1   = nn.Conv1d(d_model, d_inner, kernel_size, padding=kernel_size//2)
        self.norm1   = nn.LayerNorm(d_inner)
        self.conv2   = nn.Conv1d(d_inner, d_inner, kernel_size, padding=kernel_size//2)
        self.norm2   = nn.LayerNorm(d_inner)
        self.linear  = nn.Linear(d_inner, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        o = F.relu(self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2)))
        o = self.dropout(o)
        o = F.relu(self.norm2(self.conv2(o.transpose(1, 2)).transpose(1, 2)))
        o = self.dropout(o)
        return self.linear(o).squeeze(-1)


class BiLSTMPitchPredictor(nn.Module):
    #bidirectional LSTM for pitch — sees full sequence in both directions
    #duration and energy still use conv VariancePredictor (clean ablation)
    def __init__(self, d_model=256, hidden_size=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_model, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.norm    = nn.LayerNorm(hidden_size * 2)
        self.linear  = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out)
        out = self.dropout(out)
        return self.linear(out).squeeze(-1)


class LengthRegulator(nn.Module):
    def forward(self, x, durations):
        output = [torch.repeat_interleave(x[i], durations[i], dim=0)
                  for i in range(x.size(0))]
        return pad_sequence(output, batch_first=True, padding_value=0)


class VarianceAdaptor(nn.Module):
    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        self.duration_predictor = VariancePredictor(d_model)
        self.length_regulator   = LengthRegulator()
        self.pitch_predictor    = BiLSTMPitchPredictor(d_model)
        self.energy_predictor   = VariancePredictor(d_model)
        self.pitch_embedding    = nn.Linear(1, d_model)
        self.energy_embedding   = nn.Linear(1, d_model)

    def forward(self, x, durations=None, pitch=None, energy=None):
        duration_pred = self.duration_predictor(x)

        if durations is not None:
            x = self.length_regulator(x, durations)
        else:
            pred_dur = torch.clamp(
                torch.round(torch.exp(duration_pred) - 1), min=1).long()
            x = self.length_regulator(x, pred_dur)

        pitch_pred = self.pitch_predictor(x)
        if pitch is not None:
            min_len = min(x.shape[1], pitch.shape[1])
            x, pitch = x[:, :min_len], pitch[:, :min_len]
            x = x + self.pitch_embedding(pitch.unsqueeze(-1))
        else:
            x = x + self.pitch_embedding(pitch_pred.unsqueeze(-1))

        energy_pred = self.energy_predictor(x)
        if energy is not None:
            min_len = min(x.shape[1], energy.shape[1])
            x, energy = x[:, :min_len], energy[:, :min_len]
            x = x + self.energy_embedding(energy.unsqueeze(-1))
        else:
            x = x + self.energy_embedding(energy_pred.unsqueeze(-1))

        return x, duration_pred, pitch_pred, energy_pred


class Decoder(nn.Module):
    def __init__(self, d_model=256, n_heads=2, d_ff=1024,
                 n_layers=4, kernel_size=9, dropout=0.1):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model)
        self.fft_blocks   = nn.ModuleList(
            [FFTBlock(d_model, n_heads, d_ff, kernel_size, dropout)
             for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(self.pos_encoding(x))
        for fft in self.fft_blocks:
            x = fft(x)
        return x


class FastSpeech2(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=2, d_ff=1024,
                 n_layers=4, kernel_size=9, dropout=0.1, n_mels=80):
        super().__init__()
        self.encoder          = Encoder(vocab_size, d_model, n_heads, d_ff,
                                        n_layers, kernel_size, dropout)
        self.variance_adaptor = VarianceAdaptor(d_model, dropout)
        self.decoder          = Decoder(d_model, n_heads, d_ff,
                                        n_layers, kernel_size, dropout)
        self.mel_linear       = nn.Linear(d_model, n_mels)

    def forward(self, phoneme_ids, durations=None, pitch=None, energy=None):
        x, _          = self.encoder(phoneme_ids)
        x, dp, pp, ep = self.variance_adaptor(x, durations, pitch, energy)
        x             = self.decoder(x)
        mel           = self.mel_linear(x).transpose(1, 2)
        return mel, dp, pp, ep


class FastSpeech2Loss(nn.Module):
    def __init__(self, pitch_contour_weight=3.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        self.pitch_contour_weight = pitch_contour_weight

    def forward(self, mel_pred, duration_pred, pitch_pred, energy_pred,
                mel_target, duration_target, pitch_target, energy_target):
        t = min(mel_pred.shape[2], mel_target.shape[2])
        mel_loss = self.mse(mel_pred[:, :, :t], mel_target[:, :, :t])

        d = min(duration_pred.shape[1], duration_target.shape[1])
        duration_loss = self.mae(duration_pred[:, :d],
                                 torch.log(duration_target[:, :d].float() + 1))

        p = min(pitch_pred.shape[1], pitch_target.shape[1])
        pp, pt = pitch_pred[:, :p], pitch_target[:, :p]
        pitch_mse = self.mse(pp, pt)

        if p > 1:
            pitch_contour_loss = self.mse(pp[:, 1:] - pp[:, :-1],
                                          pt[:, 1:] - pt[:, :-1])
        else:
            pitch_contour_loss = torch.tensor(0.0, device=pp.device)

        pitch_loss = pitch_mse + self.pitch_contour_weight * pitch_contour_loss

        e = min(energy_pred.shape[1], energy_target.shape[1])
        energy_loss = self.mse(energy_pred[:, :e], energy_target[:, :e])

        total = mel_loss + duration_loss + pitch_loss + energy_loss
        return total, mel_loss, duration_loss, pitch_loss, energy_loss


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = FastSpeech2(vocab_size=77).to(device)
    x      = torch.randint(1, 77, (2, 50)).to(device)
    mel, dp, pp, ep = model(x)
    print(f"mel: {mel.shape} | dur: {dp.shape} | pitch: {pp.shape} | energy: {ep.shape}")
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
