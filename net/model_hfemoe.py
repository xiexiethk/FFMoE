## Crack-aware hybrid AdaIR backbone for BIHUA

import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, layer_norm_type):
        super().__init__()
        if layer_norm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=32, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class CrackPriorExtractor(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=12):
        super().__init__()
        directional_kernels = torch.tensor([
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],
            [[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -2.0]],
        ], dtype=torch.float32).unsqueeze(1)
        self.register_buffer('directional_kernels', directional_kernels, persistent=False)

        self.image_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, groups=hidden_dim, bias=False),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim + 4, hidden_dim * 2, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim * 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, inp_img, size):
        x = F.interpolate(inp_img, size=size, mode='bilinear', align_corners=False)
        gray = x.mean(dim=1, keepdim=True)
        directional = F.conv2d(gray, self.directional_kernels, padding=1).abs()
        feat = self.image_proj(x)
        return self.fuse(torch.cat([feat, directional], dim=1))


class CrackAwareFusion(nn.Module):
    def __init__(self, dec_dim, skip_dim, out_dim):
        super().__init__()
        self.dec_proj = nn.Conv2d(dec_dim, out_dim, kernel_size=1, bias=False)
        self.skip_proj = nn.Conv2d(skip_dim, out_dim, kernel_size=1, bias=False)
        self.gate_proj = nn.Conv2d(1, out_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(out_dim * 2, out_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, groups=out_dim, bias=False),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, dec_feat, skip_feat, crack_prior=None):
        if crack_prior is None:
            gate = skip_feat.new_zeros((skip_feat.shape[0], self.skip_proj.out_channels, *skip_feat.shape[-2:]))
        else:
            crack_prior = F.interpolate(crack_prior, size=skip_feat.shape[-2:], mode='bilinear', align_corners=False)
            gate = torch.sigmoid(self.gate_proj(crack_prior))
        dec_feat = self.dec_proj(dec_feat) * (1.0 + 0.25 * gate)
        skip_feat = self.skip_proj(skip_feat) * (1.0 + 0.50 * gate)
        fused = self.mix(torch.cat([dec_feat, skip_feat], dim=1))
        return dec_feat + skip_feat + self.res_scale * fused


class Chanel_Cross_Attention(nn.Module):
    def __init__(self, dim, num_head, bias):
        super().__init__()
        self.num_head = num_head
        self.temperature = nn.Parameter(torch.ones(num_head, 1, 1), requires_grad=True)

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        assert x.shape == y.shape, 'The shape of feature maps from image and features are not equal!'

        b, _, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_head)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_head, h=h, w=w)
        return self.project_out(out)


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        max_feat = torch.max(x, dim=1, keepdim=True)[0]
        mean_feat = torch.mean(x, dim=1, keepdim=True)
        return torch.sigmoid(self.spatial(torch.cat((max_feat, mean_feat), dim=1)))


class ChannelGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = max(dim // 16, 8)
        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.max = nn.AdaptiveMaxPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, dim, 1, bias=False),
        )

    def forward(self, x):
        scale = self.mlp(self.avg(x)) + self.mlp(self.max(x))
        return torch.sigmoid(scale)


class FreRefine(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.spatial_gate = SpatialGate()
        self.channel_gate = ChannelGate(dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, low, high):
        spatial_weight = self.spatial_gate(high)
        channel_weight = self.channel_gate(low)
        high = high * channel_weight
        low = low * spatial_weight
        return self.proj(low + high)


class NAFLayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class NAFSimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, channels, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        self.norm1 = NAFLayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.sg = NAFSimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1, bias=True)

        self.norm2 = NAFLayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class MixedCrackExpert(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode

        if mode == 'directional':
            self.horizontal = nn.Conv2d(
                channels, channels, kernel_size=(1, 7), stride=1, padding=(0, 3), groups=channels, bias=False
            )
            self.vertical = nn.Conv2d(
                channels, channels, kernel_size=(7, 1), stride=1, padding=(3, 0), groups=channels, bias=False
            )
        elif mode == 'dilated':
            self.body = nn.Conv2d(
                channels, channels, kernel_size=3, stride=1, padding=2, dilation=2, groups=channels, bias=False
            )
        elif mode == 'texture':
            self.body = nn.Conv2d(
                channels, channels, kernel_size=5, stride=1, padding=2, groups=channels, bias=False
            )
            gate_hidden = max(channels // 4, 8)
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, gate_hidden, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(gate_hidden, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.body = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False),
                nn.GELU(),
                nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False),
            )

    def forward(self, x):
        if self.mode == 'directional':
            return F.gelu(self.horizontal(x)) + F.gelu(self.vertical(x))
        if self.mode == 'texture':
            feat = F.gelu(self.body(x))
            return feat * self.gate(feat)
        return F.gelu(self.body(x))


class CrackDegradationAdapter(nn.Module):
    def __init__(self, dim, num_experts=4, topk=2, bottleneck_ratio=0.25):
        super().__init__()
        self.num_experts = num_experts
        self.topk = max(1, min(topk, num_experts))
        bottleneck = max(int(dim * bottleneck_ratio), 32)
        router_hidden = max(dim // 8, 16)

        self.base_proj = nn.Conv2d(dim, bottleneck, kernel_size=1, bias=False)
        self.band_proj = nn.Conv2d(dim * 2, bottleneck, kernel_size=1, bias=False)
        self.crack_proj = nn.Conv2d(1, bottleneck, kernel_size=3, stride=1, padding=1, bias=False)

        self.router = nn.Sequential(
            nn.Linear(dim + 5, router_hidden, bias=False),
            nn.GELU(),
            nn.Linear(router_hidden, num_experts, bias=True),
        )
        self.experts = nn.ModuleList([
            MixedCrackExpert(bottleneck, 'local'),
            MixedCrackExpert(bottleneck, 'directional'),
            MixedCrackExpert(bottleneck, 'dilated'),
            MixedCrackExpert(bottleneck, 'texture'),
        ][:num_experts])
        self.out_proj = nn.Conv2d(bottleneck, dim, kernel_size=1, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.10))

    def _dispatch(self, fused, topk_idx, topk_gates):
        mixed = torch.zeros_like(fused)
        for expert_id, expert in enumerate(self.experts):
            batch_ids, slot_ids = torch.where(topk_idx == expert_id)
            if batch_ids.numel() == 0:
                continue

            unique_batch, inverse = torch.unique(batch_ids, sorted=True, return_inverse=True)
            expert_out = expert(fused[unique_batch])
            expert_gates = fused.new_zeros((unique_batch.numel(), 1, 1, 1))
            gate_values = topk_gates[batch_ids, slot_ids].view(-1, 1, 1, 1)
            expert_gates.index_add_(0, inverse, gate_values)
            mixed.index_add_(0, unique_batch, expert_out * expert_gates)

        return mixed

    def forward(self, base_feat, high_feat, low_feat, crack_prior=None):
        if crack_prior is None:
            crack_prior = base_feat.new_zeros((base_feat.shape[0], 1, *base_feat.shape[-2:]))
        else:
            crack_prior = F.interpolate(crack_prior, size=base_feat.shape[-2:], mode='bilinear', align_corners=False)
        fused = self.base_proj(base_feat)
        fused = fused + self.band_proj(torch.cat([high_feat, low_feat], dim=1))
        fused = fused + self.crack_proj(crack_prior)

        pooled = F.adaptive_avg_pool2d(base_feat, 1).flatten(1)
        stats = torch.cat([
            high_feat.abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
            low_feat.abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
            (high_feat - low_feat).abs().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
            crack_prior.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
            crack_prior.amax(dim=(1, 2, 3), keepdim=False).unsqueeze(1),
        ], dim=1)

        logits = self.router(torch.cat([pooled, stats], dim=1))
        topk_logits, topk_idx = torch.topk(logits, k=self.topk, dim=1)
        topk_gates = F.softmax(topk_logits, dim=1)

        delta = self.out_proj(self._dispatch(fused, topk_idx, topk_gates))
        return base_feat + self.res_scale * delta


class CrackAwareFreModule(nn.Module):
    def __init__(self, dim, num_heads, bias, in_dim=3, use_adapter=True):
        super().__init__()
        self.use_adapter = use_adapter

        self.conv1 = nn.Conv2d(in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False)

        self.para1 = nn.Parameter(torch.zeros(dim, 1, 1))
        self.para2 = nn.Parameter(torch.ones(dim, 1, 1))

        self.channel_cross_l = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_h = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_agg = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.frequency_refine = FreRefine(dim)

        self.rate_conv = nn.Sequential(
            nn.Conv2d(dim, max(dim // 8, 8), 1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(dim // 8, 8), 2, 1, bias=False),
        )

        if self.use_adapter:
            self.adapter = CrackDegradationAdapter(dim=dim, num_experts=4, topk=2, bottleneck_ratio=0.25)
        else:
            self.adapter = None

    @staticmethod
    def shift(x):
        _, _, h, w = x.shape
        return torch.roll(x, shifts=(h // 2, w // 2), dims=(2, 3))

    @staticmethod
    def unshift(x):
        _, _, h, w = x.shape
        return torch.roll(x, shifts=(-h // 2, -w // 2), dims=(2, 3))

    def fft(self, x, n=128):
        x = self.conv1(x)
        mask = torch.zeros_like(x)
        h, w = x.shape[-2:]
        threshold = self.rate_conv(F.adaptive_avg_pool2d(x, 1)).sigmoid()

        for i in range(mask.shape[0]):
            h_ = (h // n * threshold[i, 0, :, :]).int()
            w_ = (w // n * threshold[i, 1, :, :]).int()
            mask[i, :, h // 2 - h_:h // 2 + h_, w // 2 - w_:w // 2 + w_] = 1

        fft = torch.fft.fft2(x, norm='forward', dim=(-2, -1))
        fft = self.shift(fft)

        high = torch.abs(torch.fft.ifft2(self.unshift(fft * (1 - mask)), norm='forward', dim=(-2, -1)))
        low = torch.abs(torch.fft.ifft2(self.unshift(fft * mask), norm='forward', dim=(-2, -1)))
        return high, low

    def forward(self, x, y, crack_prior=None):
        _, _, h, w = y.size()
        x = F.interpolate(x, (h, w), mode='bilinear', align_corners=False)

        high_feature, low_feature = self.fft(x)
        high_feature = self.channel_cross_l(high_feature, y)
        low_feature = self.channel_cross_h(low_feature, y)

        agg = self.frequency_refine(low_feature, high_feature)
        out = self.channel_cross_agg(y, agg)
        out = out * self.para1 + y * self.para2

        if self.adapter is not None:
            out = self.adapter(out, high_feature, low_feature, crack_prior)
        return out


class AdaIR(nn.Module):
    """Crack-aware AdaIR backbone with stronger transformer reconstruction."""

    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=(4, 6, 6, 8),
        num_refinement_blocks=6,
        heads=(1, 2, 4, 8),
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='WithBias',
        decoder=True,
        use_crack_prior=True,
        use_expert_adapter=True,
        **kwargs,
    ):
        super().__init__()
        del kwargs

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.decoder = decoder
        self.use_crack_prior = use_crack_prior
        self.crack_prior = CrackPriorExtractor(inp_channels, hidden_dim=max(dim // 4, 12)) if use_crack_prior else None

        if self.decoder:
            self.fre1 = CrackAwareFreModule(dim * 2 ** 3, num_heads=heads[2], bias=bias, in_dim=inp_channels, use_adapter=use_expert_adapter)
            self.fre2 = CrackAwareFreModule(dim * 2 ** 2, num_heads=heads[2], bias=bias, in_dim=inp_channels, use_adapter=use_expert_adapter)
            self.fre3 = CrackAwareFreModule(dim * 2 ** 1, num_heads=heads[2], bias=bias, in_dim=inp_channels, use_adapter=use_expert_adapter)

        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[0])
        ])
        self.down1_2 = Downsample(dim)

        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[1])
        ])
        self.down2_3 = Downsample(int(dim * 2 ** 1))

        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[2])
        ])
        self.down3_4 = Downsample(int(dim * 2 ** 2))

        self.latent = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[3])
        ])

        self.up4_3 = Upsample(int(dim * 2 ** 3))
        self.fuse_level3 = CrackAwareFusion(
            dec_dim=int(dim * 2 ** 2),
            skip_dim=int(dim * 2 ** 2),
            out_dim=int(dim * 2 ** 2),
        )
        self.decoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[2])
        ])

        self.up3_2 = Upsample(int(dim * 2 ** 2))
        self.fuse_level2 = CrackAwareFusion(
            dec_dim=int(dim * 2 ** 1),
            skip_dim=int(dim * 2 ** 1),
            out_dim=int(dim * 2 ** 1),
        )
        self.decoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[1])
        ])

        self.up2_1 = Upsample(int(dim * 2 ** 1))
        self.fuse_level1 = CrackAwareFusion(
            dec_dim=dim,
            skip_dim=dim,
            out_dim=int(dim * 2 ** 1),
        )
        self.decoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_blocks[0])
        ])

        self.refinement = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, layer_norm_type=LayerNorm_type)
            for _ in range(num_refinement_blocks)
        ])
        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img, noise_emb=None):
        del noise_emb

        def crack_prior_at(size):
            if self.crack_prior is None:
                return None
            return self.crack_prior(inp_img, size)

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        if self.decoder:
            crack_prior_l4 = crack_prior_at(latent.shape[-2:])
            latent = self.fre1(inp_img, latent, crack_prior_l4)

        crack_prior_l3 = crack_prior_at(out_enc_level3.shape[-2:])
        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = self.fuse_level3(inp_dec_level3, out_enc_level3, crack_prior_l3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        if self.decoder:
            out_dec_level3 = self.fre2(inp_img, out_dec_level3, crack_prior_l3)

        crack_prior_l2 = crack_prior_at(out_enc_level2.shape[-2:])
        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = self.fuse_level2(inp_dec_level2, out_enc_level2, crack_prior_l2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        if self.decoder:
            out_dec_level2 = self.fre3(inp_img, out_dec_level2, crack_prior_l2)

        crack_prior_l1 = crack_prior_at(out_enc_level1.shape[-2:])
        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = self.fuse_level1(inp_dec_level1, out_enc_level1, crack_prior_l1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)

        return self.output(out_dec_level1) + inp_img
