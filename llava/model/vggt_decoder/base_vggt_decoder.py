import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import PretrainedConfig, PreTrainedModel


class VGGTDecoderConfig(PretrainedConfig):
    model_type = "vggt_decoder"

    def __init__(self, vggt_decoder_type: str = None, **kwargs):
        super().__init__()
        self.vggt_decoder_type = vggt_decoder_type


class Unflat3x3BlockFix(nn.Module):
    def forward(self, x):
        vit_embeds = x
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = unflat_square_3x3(vit_embeds, original_hw=(32, 32))
        return vit_embeds


def unflat_square_3x3(x, original_hw=None):
    n, w_out, h_out, c9 = x.size()
    assert c9 % 9 == 0, "Last dimension must be divisible by 9"
    c = c9 // 9

    # Step 1: reshape channel dimension from 9*C to (3, 3, C)
    x = x.view(n, w_out, h_out, 3, 3, c)

    # Step 2: permute to arrange spatially
    x = x.permute(0, 1, 3, 2, 4, 5)  # [N, W_out, 3, H_out, 3, C]

    # Step 3: merge spatial dimensions
    x = x.reshape(n, w_out * 3, h_out * 3, c)  # [N, W, H, C]

    # Step 4: crop to original size if provided
    if original_hw is not None:
        W, H = original_hw
        x = x[:, :W, :H, :]
    return x


# FFN
def FeedForward(dim, mult=4):
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


def reshape_tensor(x, heads):
    bs, length, width = x.shape
    #(bs, length, width) --> (bs, length, n_heads, dim_per_head)
    x = x.view(bs, length, heads, -1)
    # (bs, length, n_heads, dim_per_head) --> (bs, n_heads, length, dim_per_head)
    x = x.transpose(1, 2)
    # (bs, n_heads, length, dim_per_head) --> (bs*n_heads, length, dim_per_head)
    x = x.reshape(bs, heads, length, -1)
    return x


class PerceiverAttention(nn.Module):

    def __init__(self, *, dim, dim_head=64, heads=8):
        super().__init__()
        self.scale = dim_head**-0.5
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents):
        """
        Args:
            x (torch.Tensor): image features
                shape (b, n1, D)
            latent (torch.Tensor): latent features
                shape (b, n2, D)
        """
        x = self.norm1(x)
        latents = self.norm2(latents)

        b, l, _ = latents.shape

        q = self.to_q(latents)
        kv_input = torch.cat((x, latents), dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)

        q = reshape_tensor(q, self.heads)
        k = reshape_tensor(k, self.heads)
        v = reshape_tensor(v, self.heads)

        # attention
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (q * scale) @ (k * scale).transpose(-2, -1)  # More stable with f16 than dividing afterwards
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = weight @ v

        out = out.permute(0, 2, 1, 3).reshape(b, l, -1)

        return self.to_out(out)


class VGGTP(nn.Module):
    def __init__(self, llm_hidden_dim: int):
        super().__init__()
        
        self.layers = nn.Sequential(
            nn.LayerNorm(llm_hidden_dim),
            nn.Linear(llm_hidden_dim, 2048 * 3),
            nn.GELU(),
            nn.LayerNorm(2048 * 3),
            nn.Linear(2048 * 3, 2048 * 9),
            Unflat3x3BlockFix(),
        )

    def forward(self, x):
        # (B, 11*11, 3584)
        return self.layers(x)


class PerceiverDecoder(nn.Module):
    def __init__(self, llm_hidden_dim: int, depth: int = 1, dim: int = 1024, heads: int = 4, ff_mult: int = 1, dim_head: int = 32, num_queries: int = 14*14, output_dim: int = 2048):
        super().__init__()

        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim**0.5)
        self.proj_in = nn.Linear(llm_hidden_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)

        self.in_dim = dim
        self.out_dim = output_dim

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList([
                    PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                    FeedForward(dim=dim, mult=ff_mult),
                ]))

    def forward(self, x):

        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)

        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents

        latents = self.proj_out(latents)
        output_embeds = self.norm_out(latents)
        return output_embeds


class PixelShuffleCropUp(nn.Module):
    def __init__(self, in_channels, out_channels=None, upscale=3, crop_hw=(32, 32), final_kernel=5):
        super().__init__()
        assert in_channels % (upscale**2) == 0, "in_channels must be divisible by r^2"
        c_after = in_channels // (upscale**2)
        if out_channels is None:
            out_channels = c_after

        self.ps = nn.PixelShuffle(upscale)
        self.crop_h, self.crop_w = crop_hw
        self.convT = nn.ConvTranspose2d(
            in_channels=c_after, out_channels=out_channels,
            kernel_size=final_kernel, stride=1, padding=0
        )
        # 32 -> 32 + (k-1) = 36 when k=5

    def forward(self, x):
        B, hw, D = x.shape
        h = w = int(hw ** 0.5)
        x = x.view(B, h, w, D).permute(0, 3, 1, 2)
        # x: (B, in_channels, 11, 11) -> ps -> (B, C, 33, 33)
        # h = w = int(x.shape[1] ** 0.5)
        # x = x.view(B, -1, h, w)
        y = self.ps(x)
        # crop from right/bottom: keep top-left 32x32
        y = y[:, :, :self.crop_h, :self.crop_w]  # (B, C, 32, 32)
        y = self.convT(y)                        # (B, out_channels, 36, 36)
        return y.view(B, -1, 37*37).contiguous().permute(0, 2, 1).contiguous()


class LinearPixelShuffle(nn.Module):
    def __init__(self, llm_hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(llm_hidden_dim, output_dim*9),
            nn.GELU(approximate="tanh"),
            nn.Linear(output_dim*9, output_dim*9),
            nn.LayerNorm(output_dim*9),
            PixelShuffleCropUp(in_channels=output_dim*9, out_channels=output_dim, upscale=3, crop_hw=(32, 32), final_kernel=5),
        )
    def forward(self, x):
        return self.layers(x)


class PixelMerger(nn.Module):
    def __init__(self):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        b, hw, c = x.shape
        patch_h = patch_w = int(hw ** 0.5)
        feat = self.avgpool(x.permute(0, 2, 1).reshape(b, -1, patch_h, patch_w).contiguous()) 
        return feat.reshape(b, -1)


class CameraHead(nn.Module):
    def __init__(self, llm_hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(llm_hidden_dim),
            nn.Linear(llm_hidden_dim, output_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(output_dim, output_dim),
            PixelMerger(),
            nn.Linear(output_dim, output_dim),
        )
    def forward(self, x):
        return self.layers(x)


class LinearPixelShuffle37x37(nn.Module):
    def __init__(self, llm_hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(llm_hidden_dim),
            nn.Linear(llm_hidden_dim, llm_hidden_dim*9),
            PixelShuffleCropUp(in_channels=llm_hidden_dim*9, out_channels=llm_hidden_dim, upscale=3, crop_hw=(32, 32), final_kernel=6),
            nn.LayerNorm(llm_hidden_dim),
            nn.Linear(llm_hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(output_dim, output_dim),
        )
    def forward(self, x):
        return self.layers(x)


class LinearDecoder(nn.Module):
    def __init__(self, llm_hidden_dim: int, output_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(llm_hidden_dim, llm_hidden_dim*2),
            nn.GELU(),
            nn.Linear(llm_hidden_dim*2, output_dim),
            # nn.LayerNorm(output_dim)
        )
    def forward(self, x):
        return self.layers(x)


class VGGTDecoder(PreTrainedModel):
    config_class = VGGTDecoderConfig

    def __init__(self, vggt_decoder_cfg: VGGTDecoderConfig, config: PretrainedConfig):
        super().__init__(vggt_decoder_cfg)
        vggt_decoder_type = vggt_decoder_cfg.vggt_decoder_type
        self.vggt_decoder_type = vggt_decoder_type
        
        if vggt_decoder_type == "vggt":
            self.layers = VGGTP(config.hidden_size)
        elif vggt_decoder_type == "perceiver":
            self.layers = PerceiverDecoder(config.hidden_size)
        elif vggt_decoder_type == "perceiver2":
            print("Using Perceiver2 decoder")
            self.layers = PerceiverDecoder(config.hidden_size, depth=4, dim=2048, heads=8, ff_mult=2, dim_head=32)
        elif vggt_decoder_type == "perceiver3":
            print("Using Perceiver3 decoder")
            self.layers = PerceiverDecoder(config.hidden_size, depth=2, dim=2048, heads=8, ff_mult=2, dim_head=32, num_queries=(36*36)+5, output_dim=2048)
        elif vggt_decoder_type == "linear4":
            print("Using Linear4 decoder")
            self.point_decoder = LinearPixelShuffle(config.hidden_size, output_dim=1024)
            self.camera_decoder = LinearPixelShuffle(config.hidden_size, output_dim=512)
        elif vggt_decoder_type == "linear5":
            print("Using Linear5 decoder")
            self.point_decoder = LinearPixelShuffle37x37(config.hidden_size, output_dim=8192)
            self.camera_decoder = CameraHead(config.hidden_size, output_dim=2048)
        elif vggt_decoder_type == "linear6":
            print("Using Linear6 decoder")
            self.layers = LinearDecoder(config.hidden_size, output_dim=1024)
        elif vggt_decoder_type == "simple_linear":
            self.layers = LinearDecoder(config.hidden_size, output_dim=2048)
        else:
            raise ValueError(f"Unknown VGG-T decoder type: {vggt_decoder_type}")

    def forward(self, *args, **kwargs):
        if self.vggt_decoder_type == "linear4" or self.vggt_decoder_type == "linear5":
            return self.point_decoder(*args, **kwargs), self.camera_decoder(*args, **kwargs)
        else:
            return self.layers(*args, **kwargs)
