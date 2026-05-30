import clip
import math

import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from einops.layers.torch import Rearrange
from einops import rearrange

class TimestepEmbedder(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(TimestepEmbedder, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[x]

class Downsample1d(nn.Module):  
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    def __init__(self, dim_in, dim_out=None):
        super().__init__()
        dim_out = dim_out or dim_in
        self.conv = nn.ConvTranspose1d(dim_in, dim_out, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Conv1dBlock(nn.Module):
    def __init__(self,
                 inp_channels,
                 out_channels,
                 kernel_size,
                 n_groups=4,
                 zero=False):
        super().__init__()
        self.out_channels = out_channels
        self.block =nn.Conv1d(inp_channels,
                      out_channels,
                      kernel_size,
                      padding=kernel_size // 2)
        self.norm = nn.GroupNorm(n_groups, out_channels)
        self.activation =  nn.Mish()

        if zero:
            # zero init the convolution
            nn.init.zeros_(self.block.weight)
            nn.init.zeros_(self.block.bias)

    def forward(self, x):
        x = self.block(x)

        batch_size, channels, horizon = x.size()
        x = rearrange(x,'batch channels horizon -> (batch horizon) channels') 
        x = self.norm(x)
        x = rearrange(x.reshape(batch_size,horizon,channels),'batch horizon channels -> batch channels horizon')

        return self.activation(x)

class Conv1dAdaGNBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=4):
        super().__init__()
        self.out_channels = out_channels
        self.block = nn.Conv1d(inp_channels,
                      out_channels,
                      kernel_size,
                      padding=kernel_size // 2)
        self.group_norm = nn.GroupNorm(n_groups, out_channels)
        self.avtication = nn.Mish()

    def forward(self, x, scale, shift):

        x = self.block(x)

        batch_size, channels, horizon = x.size()
        x = rearrange(x,'batch channels horizon -> (batch horizon) channels') # [bs*seq, nfeats]
        x = self.group_norm(x)
        x = rearrange(x.reshape(batch_size,horizon,channels),'batch horizon channels -> batch channels horizon')

        x = ada_shift_scale(x, shift, scale)

        return self.avtication(x)

def ada_shift_scale(x, shift, scale):
    return x * (1 + scale) + shift

class ResidualTemporalBlock(nn.Module):
    def __init__(self,
                 inp_channels,
                 out_channels,
                 embed_dim,
                 kernel_size=5,
                 zero=True,
                 n_groups=8,
                 dropout: float = 0.1,
                 adagn=True):
        super().__init__()
        self.adagn = adagn
        
        self.blocks = nn.ModuleList([
            (Conv1dAdaGNBlock(inp_channels, out_channels, kernel_size, n_groups) if adagn
            else Conv1dBlock(inp_channels, out_channels, kernel_size)),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups, zero=zero),
        ])

        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels * 2 if adagn else out_channels),
            Rearrange('batch t -> batch t 1'),
        )
        self.dropout = nn.Dropout(dropout)    
        if zero:
            nn.init.zeros_(self.time_mlp[1].weight)
            nn.init.zeros_(self.time_mlp[1].bias)

        self.residual_conv = nn.Conv1d(inp_channels, out_channels, 1) \
            if inp_channels != out_channels else nn.Identity()

    def forward(self, x, time_embeds=None):

        if self.adagn:
            scale, shift = self.time_mlp(time_embeds).chunk(2, dim=1)
            out = self.blocks[0](x, scale, shift)
        else:
            out = self.blocks[0](x) + self.time_mlp(time_embeds)
        out = self.blocks[1](out)
        out = self.dropout(out)
        return out + self.residual_conv(x)

class CrossAttention(nn.Module):

    def __init__(
        self, 
        latent_dim, 
        text_latent_dim, 
        num_heads:int = 8,
        dropout: float = 0.0
        ):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, xf):
        """
        x: B, T, D
        xf: B, N, L
        """
        B, T, D = x.shape
        N = xf.shape[1]
        H = self.num_head
        # B, T, 1, D
        query = self.query(self.norm(x)).unsqueeze(2)
        # B, 1, N, D
        key = self.key(self.text_norm(xf)).unsqueeze(1)
        query = query.view(B, T, H, -1)
        key = key.view(B, N, H, -1)
        # B, T, N, H
        attention = torch.einsum('bnhd,bmhd->bnmh', query, key) / math.sqrt(D // H)
        weight = self.dropout(F.softmax(attention, dim=2))
        value = self.value(self.text_norm(xf)).view(B, N, H, -1)
        y = torch.einsum('bnmh,bmhd->bnhd', weight, value).reshape(B, T, D)
        return y

class LinearCrossAttention(nn.Module):
    def __init__(
        self, 
        latent_dim, 
        text_latent_dim, 
        num_heads:int = 8,
        dropout: float = 0.0
        ):
        super().__init__()
        self.num_head = num_heads
        self.norm = nn.LayerNorm(latent_dim)
        self.text_norm = nn.LayerNorm(text_latent_dim)
        self.query = nn.Linear(latent_dim, latent_dim)
        self.key = nn.Linear(text_latent_dim, latent_dim)
        self.value = nn.Linear(text_latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input_tensor, condition_tensor):
        B, T, D = input_tensor.shape
        N = condition_tensor.shape[1]    
        H = self.num_head
        # B, T, D
        query = self.query(self.norm(input_tensor))
        # B, N, D
        key = self.key(self.text_norm(condition_tensor))
        query = F.softmax(query.view(B, T, H, -1), dim=-1)
        key = F.softmax(key.view(B, N, H, -1), dim=1)
        # B, N, H, HD
        value = self.value(self.text_norm(condition_tensor)).view(B, N, H, -1)
        # B, H, HD, HD
        attention = self.dropout(torch.einsum('bnhd,bnhl->bhdl', key, value))
        y = torch.einsum('bnhd,bhdl->bnhl', query, attention).reshape(B, T, D)
        return y

class ResidualCrossAttentionLayer(nn.Module):
    def __init__(
        self, 
        dim1, 
        dim2, 
        num_heads:int = 8,
        dropout: float = 0.1,
        no_eff: bool = False
    ):
        super(ResidualCrossAttentionLayer, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.num_heads = num_heads
        
        # Multi-Head Attention Layer
        if no_eff:
            self.cross_attention = CrossAttention(
                latent_dim=dim1, 
                text_latent_dim = dim2,
                num_heads=num_heads,
                dropout=dropout
            )  
        else:
             self.cross_attention = LinearCrossAttention(
                latent_dim=dim1, 
                text_latent_dim = dim2,
                num_heads=num_heads,
                dropout=dropout
            )  
        
    def forward(self, input_tensor, condition_tensor, cond_indices):
        '''
        input_tensor :B, D, L
        condition_tensor: B, L, D
        '''
        if cond_indices.numel() == 0:
            return input_tensor
        
        x = input_tensor

        # Ensure that the dimensions match for the MultiheadAttention
        x = x[cond_indices].permute(0, 2, 1)  
        x = self.cross_attention(x, condition_tensor[cond_indices])
        x = x.permute(0, 2, 1)  
        
        input_tensor[cond_indices] = input_tensor[cond_indices] + x
        return  input_tensor

class CondConv1DBlock(nn.Module):
    def __init__(self,
                 dim_in, 
                 dim_out, 
                 cond_dim, 
                 time_dim, 
                 adagn=True, 
                 zero=True,
                 no_eff=False,
                 dropout: float = 0.1,) -> None:
        super().__init__()
        self.conv1d = ResidualTemporalBlock(dim_in,
                                          dim_out,
                                          embed_dim=time_dim,
                                          adagn=adagn,
                                          zero=zero,
                                          dropout=dropout)
        self.cross_attn = ResidualCrossAttentionLayer(dim1=dim_out,
                                        dim2=cond_dim,
                                        no_eff=no_eff,
                                        dropout=dropout)
    def forward(self, x, t, cond, cond_indices=None):
        x = self.conv1d(x, t)
        x = self.cross_attn(x, cond, cond_indices)
        return x

class CondUnet1D(nn.Module):
    def __init__(
            self,
            input_dim,
            cond_dim,
            dim=128,
            dim_mults=(1, 2, 4, 8),
            dims = None,
            time_dim=512,
            adagn=True,
            zero=True,
            dropout=0.1,
            no_eff=False,
            
    ):
        super().__init__()
        if not dims:
            dims = [input_dim, *map(lambda m: int(dim * m), dim_mults)] 
        print('dims: ', dims, 'mults: ', dim_mults)
        in_out = list(zip(dims[:-1], dims[1:]))

        self.time_mlp = nn.Sequential(
            TimestepEmbedder(time_dim),
            nn.Linear(time_dim , time_dim  * 4),
            nn.Mish(),
            nn.Linear(time_dim  * 4, time_dim ),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(in_out):
            self.downs.append(
                nn.ModuleList([
                    CondConv1DBlock(dim_in,
                                 dim_out,
                                 cond_dim,
                                 time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout),
                    CondConv1DBlock(dim_out,
                                 dim_out,
                                 cond_dim,
                                 time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout), 
                    Downsample1d(dim_out) 
                ]))

        mid_dim = dims[-1]
        self.mid_block1 = CondConv1DBlock(dim_in=mid_dim,
                                 dim_out=mid_dim,
                                 cond_dim=cond_dim,
                                 time_dim=time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout)
        self.mid_block2 = CondConv1DBlock(dim_in=mid_dim,
                                 dim_out=mid_dim,
                                 cond_dim=cond_dim,
                                 time_dim=time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout)

        last_dim = mid_dim
        for ind, dim_out in enumerate(reversed(dims[1:])):
            self.ups.append(
                nn.ModuleList([
                    Upsample1d(last_dim, dim_out),
                    CondConv1DBlock(dim_out*2,
                                 dim_out,
                                 cond_dim,
                                 time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout),
                    CondConv1DBlock(dim_out,
                                 dim_out,
                                 cond_dim,
                                 time_dim,
                                 adagn=adagn,
                                 zero=zero,
                                 no_eff=no_eff,
                                 dropout=dropout),       
                ]))
            last_dim = dim_out
        self.final_conv = nn.Conv1d(dim_out, input_dim, 1)

        if zero:
            nn.init.zeros_(self.final_conv.weight)
            nn.init.zeros_(self.final_conv.bias)
        
    def forward(
        self, 
        x, 
        t,
        cond,
        cond_indices,   
    ):
        temb = self.time_mlp(t)

        h = []
        for block1, block2, downsample in self.downs:
            x = block1(x, temb, cond, cond_indices)
            x = block2(x, temb, cond, cond_indices)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, temb, cond, cond_indices)
        x = self.mid_block2(x, temb, cond, cond_indices)

        for upsample, block1, block2 in self.ups: 
            x = upsample(x) 
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, temb, cond, cond_indices)
            x = block2(x, temb, cond, cond_indices)

        x = self.final_conv(x)
        return x

class T2MUnet(nn.Module):  
    def __init__(self,         
                 input_feats,
                 base_dim = 128,
                 dim_mults=(1, 2, 2, 2),
                 dims=None,
                 adagn=True,
                 zero=True,
                 dropout=0.1,
                 no_eff=False,
                 time_dim=512,
                latent_dim=256,
                cond_mask_prob=0.1,
                 clip_dim=512,
                 clip_version='ViT-B/32',
                text_latent_dim=256,
                text_ff_size=2048,
                text_num_heads=4,
                activation="gelu", 
                num_text_layers=4,
                
                ):
        super().__init__()
        self.input_feats = input_feats
        self.dim_mults = dim_mults   
        self.base_dim = base_dim
        self.latent_dim = latent_dim
        self.cond_mask_prob = cond_mask_prob

        print(f'The T2M Unet mask the text prompt by {self.cond_mask_prob} prob. in training')
        
        # text encoder
        self.embed_text = nn.Linear(clip_dim, text_latent_dim)
        self.clip_version = clip_version
        self.clip_model = self.load_and_freeze_clip(clip_version)
        textTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=text_latent_dim,
            nhead=text_num_heads,
            dim_feedforward=text_ff_size,
            dropout=dropout,
            activation=activation)
        self.textTransEncoder = nn.TransformerEncoder(
            textTransEncoderLayer,
            num_layers=num_text_layers)
        self.text_ln = nn.LayerNorm(text_latent_dim)
        
        self.unet = CondUnet1D(
            input_dim=self.input_feats,
            cond_dim=text_latent_dim,
            dim=self.base_dim,
            dim_mults=self.dim_mults,
            adagn=adagn,
            zero=zero,
            dropout=dropout,
            no_eff=no_eff,
            dims=dims,
            time_dim=time_dim
        )

    def encode_text(self, raw_text, device):
        with torch.no_grad():
            texts = clip.tokenize(raw_text, truncate=True).to(
                    device
                )  
            x = self.clip_model.token_embedding(texts).type(self.clip_model.dtype) 
            x = x + self.clip_model.positional_embedding.type(self.clip_model.dtype)
            x = x.permute(1, 0, 2)  # NLD -> LND
            x = self.clip_model.transformer(x)
            x = self.clip_model.ln_final(x).type(self.clip_model.dtype)

        x = self.embed_text(x) 
        x = self.textTransEncoder(x)
        x = self.text_ln(x)
        xf_out = x.permute(1, 0, 2)
        return xf_out
    
    def load_and_freeze_clip(self, clip_version):
        clip_model, _ = clip.load( 
            clip_version, device='cpu',
            jit=False)  

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model
    
    def mask_cond(self, bs, force_mask=False):

        if force_mask:
            cond_indices = torch.empty(0)
        elif self.training and self.cond_mask_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, ) * self.cond_mask_prob)
            mask =  (1. - mask)
            cond_indices = torch.nonzero(mask).squeeze(-1)
        else:
            cond_indices = torch.arange(bs)
        
        return cond_indices
    
    def forward(
        self, 
        x, 
        timesteps, 
        text=None, 
        uncond=False,
        enc_text=None,
    ):

        B, T, _ = x.shape
        x = x.transpose(1, 2) # [bs, nfeats, nframes]

        if enc_text is None:
            enc_text = self.encode_text(text, x.device) # [bs, seqlen, text_dim]

        cond_indices = self.mask_cond(x.shape[0], force_mask=uncond)

        PADDING_NEEEDED = (16 - (T % 16)) % 16

        padding = (0, PADDING_NEEEDED)
        x = F.pad(x, padding, value=0)

        x = self.unet(
            x,
            t=timesteps,
            cond=enc_text,
            cond_indices = cond_indices,
        ) 

        x = x[:, :, :T].transpose(1, 2)

        return x
     
    def forward_with_cfg(
        self, 
        x, 
        timesteps, 
        text=None, 
        enc_text=None,
        cfg_scale=2.5
    ):
        B, T, _ =x.shape
        x = x.transpose(1, 2) # [bs, nfeats, nframes]
        if enc_text is None:
            enc_text = self.encode_text(text, x.device) # [bs, seqlen, text_dim]

        cond_indices = self.mask_cond(B)

        PADDING_NEEEDED = (16 - (T % 16)) % 16
        
        padding = (0, PADDING_NEEEDED)
        x = F.pad(x, padding, value=0)

        combined_x = torch.cat([x, x], dim=0)
        combined_t =torch.cat([timesteps, timesteps], dim=0)
        out = self.unet(
            x=combined_x,
            t=combined_t,
            cond=enc_text,
            cond_indices = cond_indices,        
        )  # [bs, nfeats, nframes]

        out = out[:, :, :T].transpose(1, 2) # [bs, nframes, nfeats,]

        out_cond, out_uncond = torch.split(out, len(out) // 2, dim=0)

        return out_uncond + (cfg_scale * (out_cond - out_uncond))


if __name__ == "__main__":
    import sys
    import tqdm
    import sys
    import time
    device = 'cuda:0'

    n_feats = 52
    num_frames = 196
    text_latent_dim = 256
    adagn = True
    zero = True
    dim_mults = [1,2,4,8]
    base_dim= 64
    model =  Unet(
        input_feats = n_feats,
        num_frames = num_frames,
        text_latent_dim = text_latent_dim,
        base_dim= base_dim,
        dim_mults = dim_mults,
        adagn = adagn,
        zero = zero,
        dataset='t2m',
        version=2,
        cond_mask_prob=0.1
    )

    model = model.to(device)
    model.eval()
    dtype = torch.float32
    bs = 1
    x = torch.rand((bs, 196, 52),dtype=dtype ).to(device)
    timesteps = torch.randint(low=0, high=1000, size=(bs,)).to(device)
    y = ['The man yawns.' for i in range(bs)]
    length = torch.randint(low=20, high=196, size=(bs,)).to(device)
    out = model(x, timesteps, text=y, lengths=length, uncond=True)
    print(out.shape)

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    from diffusers import  DDPMScheduler,DPMSolverMultistepScheduler

    noise_scheduler = DPMSolverMultistepScheduler(
                num_train_timesteps= 1000,
                algorithm_type='sde-dpmsolver++',
                beta_schedule = 'linear',
                use_karras_sigmas=True,
                prediction_type= 'sample')
    noise_scheduler.set_timesteps(4, device)
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    repetitions = 100
    sample = x
    timings = np.zeros((repetitions, 1))
    print('testing Inference time...\n')
    timesteps = [ torch.tensor([t] *bs, device=device).long() for t in noise_scheduler.timesteps]

    for rep in tqdm.tqdm(range(repetitions)):
        torch.cuda.synchronize()
        starter.record()
        torch.cuda.synchronize()
        start_time = time.time()
        for i, t in enumerate(timesteps):
            with torch.no_grad():
                # 1. predict noise residual
                residual = model(sample, t,  text=y)

            # 2. compute less noisy image and set x_t -> x_t-1
            sample = noise_scheduler.step(residual, t[0], sample).prev_sample
       
        torch.cuda.synchronize()
        now_time = time.time()
        ender.record()
        torch.cuda.synchronize()
        curr_time = starter.elapsed_time(ender)
        timings[rep] = curr_time
        print(curr_time)
        print(now_time-start_time)
