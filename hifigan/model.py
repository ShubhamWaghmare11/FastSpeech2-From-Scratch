import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d, Conv2d, AvgPool1d
from torch.nn.utils import weight_norm, remove_weight_norm, spectral_norm

LRELU_SLOPE = 0.1


def init_weights(m, mean=0.0, std=0.01):
    if m.__class__.__name__.find('Conv') != -1:
        m.weight.data.normal_(mean, std)


def get_padding(k, d=1):
    return int((k*d - d)/2)


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1,
                               dilation=d, padding=get_padding(kernel_size, d)))
            for d in dilation])
        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1,
                               dilation=1, padding=get_padding(kernel_size, 1)))
            for _ in dilation])
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c2(F.leaky_relu(c1(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE))
            x  = xt + x
        return x

    def remove_weight_norm(self):
        for c in self.convs1: remove_weight_norm(c)
        for c in self.convs2: remove_weight_norm(c)


class Generator(nn.Module):
    #upsample_rates product must equal hop_length (256 = 8*8*2*2)
    def __init__(self, in_channels=80, upsample_rates=(8, 8, 2, 2),
                 upsample_kernel_sizes=(16, 16, 4, 4),
                 upsample_initial_channel=512,
                 resblock_kernel_sizes=(3, 7, 11),
                 resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.num_kernels   = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.conv_pre = weight_norm(Conv1d(in_channels, upsample_initial_channel, 7, 1, padding=3))

        self.ups = nn.ModuleList()
        ch = upsample_initial_channel
        for u, k in zip(upsample_rates, upsample_kernel_sizes):
            self.ups.append(weight_norm(
                ConvTranspose1d(ch, ch//2, k, stride=u, padding=(k-u)//2)))
            ch //= 2

        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for _ in range(len(self.ups)):
            ch //= 2
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, x):
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x  = self.ups[i](F.leaky_relu(x, LRELU_SLOPE))
            xs = None
            for j in range(self.num_kernels):
                b  = i * self.num_kernels + j
                xs = self.resblocks[b](x) if xs is None else xs + self.resblocks[b](x)
            x = xs / self.num_kernels
        x = self.conv_post(F.leaky_relu(x))
        return torch.tanh(x)

    def remove_weight_norm(self):
        remove_weight_norm(self.conv_pre)
        for up in self.ups: remove_weight_norm(up)
        for b in self.resblocks: b.remove_weight_norm()
        remove_weight_norm(self.conv_post)


class DiscriminatorP(nn.Module):
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False):
        super().__init__()
        self.period = period
        nf = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList([
            nf(Conv2d(1,    32,   (kernel_size, 1), (stride, 1), (get_padding(kernel_size, 1), 0))),
            nf(Conv2d(32,   128,  (kernel_size, 1), (stride, 1), (get_padding(kernel_size, 1), 0))),
            nf(Conv2d(128,  512,  (kernel_size, 1), (stride, 1), (get_padding(kernel_size, 1), 0))),
            nf(Conv2d(512,  1024, (kernel_size, 1), (stride, 1), (get_padding(kernel_size, 1), 0))),
            nf(Conv2d(1024, 1024, (kernel_size, 1), 1,           (get_padding(kernel_size, 1), 0))),
        ])
        self.conv_post = nf(Conv2d(1024, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - (t % self.period)), 'reflect')
            t = x.shape[-1]
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorP(p) for p in (2, 3, 5, 7, 11)])

    def forward(self, y, y_hat):
        rs, gs, frs, fgs = [], [], [], []
        for d in self.discriminators:
            r, fr = d(y)
            g, fg = d(y_hat)
            rs.append(r); gs.append(g)
            frs.append(fr); fgs.append(fg)
        return rs, gs, frs, fgs


class DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        nf = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList([
            nf(Conv1d(1,    128,  15, 1,  padding=7)),
            nf(Conv1d(128,  128,  41, 2,  groups=4,  padding=20)),
            nf(Conv1d(128,  256,  41, 2,  groups=16, padding=20)),
            nf(Conv1d(256,  512,  41, 4,  groups=16, padding=20)),
            nf(Conv1d(512,  1024, 41, 4,  groups=16, padding=20)),
            nf(Conv1d(1024, 1024, 41, 1,  groups=16, padding=20)),
            nf(Conv1d(1024, 1024, 5,  1,  padding=2)),
        ])
        self.conv_post = nf(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(use_spectral_norm=True),
            DiscriminatorS(),
            DiscriminatorS(),
        ])
        self.meanpools = nn.ModuleList([
            AvgPool1d(4, 2, padding=2),
            AvgPool1d(4, 2, padding=2),
        ])

    def forward(self, y, y_hat):
        rs, gs, frs, fgs = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i:
                y     = self.meanpools[i-1](y)
                y_hat = self.meanpools[i-1](y_hat)
            r, fr = d(y)
            g, fg = d(y_hat)
            rs.append(r); gs.append(g)
            frs.append(fr); fgs.append(fg)
        return rs, gs, frs, fgs


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    gen = Generator().to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    mel  = torch.randn(2, 80, 32).to(device)
    fake = gen(mel)
    real = torch.randn(2, 1, 8192).to(device)

    print(f"generator: {sum(p.numel() for p in gen.parameters()):,}")
    print(f"mpd:       {sum(p.numel() for p in mpd.parameters()):,}")
    print(f"msd:       {sum(p.numel() for p in msd.parameters()):,}")
    print(f"output:    {fake.shape}")
