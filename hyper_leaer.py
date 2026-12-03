import math
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["MAAN", "SHGNN", "HyperLEAER"]


class MAAN(nn.Module):
    def __init__(self, temporal_length=4):
        super().__init__()
        if isinstance(temporal_length, bool) or temporal_length not in (4, 8):
            raise ValueError("temporal_length must be 4 or 8")
        self.temporal_length = int(temporal_length)
        self.rgb_encoder = _MAANFrameEncoder(self.temporal_length)
        self.event_encoder = _MAANEventEncoder(self.temporal_length)
        self.fusion = _MAANGatedFusion()
        self.tokenizer = _MAANGridTokenizer()

    def forward(self, frame, event):
        if not isinstance(event, torch.Tensor) or event.ndim != 5:
            raise ValueError("event must be a five-dimensional clip tensor")
        if not isinstance(frame, torch.Tensor) or frame.ndim != 5:
            raise ValueError("frame must be a five-dimensional clip tensor")
        time_first = event.shape[1] == self.temporal_length and event.shape[2] in (1, 3)
        channel_first = event.shape[2] == self.temporal_length and event.shape[1] in (1, 3)
        if not (time_first or channel_first) or event.shape[0] != frame.shape[0]:
            raise ValueError("Expected aligned batches with event C=1 or 3 and the configured T")
        sequence = self.rgb_encoder.forward_sequence(frame)
        descriptor = self.rgb_encoder.temporal_descriptor(sequence)
        rgb = self.rgb_encoder.merge_sequence(sequence)
        event_map = self.event_encoder(event)
        event_map = F.adaptive_avg_pool2d(event_map, rgb.shape[-2:])
        fused = self.fusion(rgb, event_map)
        nodes = self.tokenizer(fused)
        return nodes, descriptor, tuple(fused.shape[-2:])


class SHGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.hypergraph = _SparseHypergraphLayer()
        self.pool_attn = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, nodes, descriptor, spatial_shape, *, dense_routing=False):
        refined = self.hypergraph(
            nodes, descriptor, spatial_shape, dense_routing=dense_routing
        )
        attention = torch.softmax(self.pool_attn(refined), dim=1)
        return (attention * refined).sum(dim=1)


class HyperLEAER(nn.Module):
    def __init__(self, num_classes=7, temporal_length=4):
        super().__init__()
        self.maan = MAAN(temporal_length=temporal_length)
        self.shgnn = SHGNN()
        self.classifier = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )

    def forward(self, frames, events, *, dense_routing=False):
        nodes, descriptor, spatial_shape = self.maan(frames, events)
        clip_feature = self.shgnn(
            nodes, descriptor, spatial_shape,
            dense_routing=self.training and dense_routing,
        )
        return self.classifier(clip_feature)

    def load_weights(self, state_dict):
        weights = {}
        for original_name, value in state_dict.items():
            name = original_name.removeprefix("module.")
            module = name.partition(".")[0]
            if module in {"rgb_encoder", "event_encoder", "fusion", "tokenizer"}:
                name = "maan." + name
            elif module in {"hypergraph", "pool_attn"}:
                name = "shgnn." + name
            if name in weights:
                raise ValueError(f"Duplicate checkpoint tensor: {name}")
            weights[name] = value
        return self.load_state_dict(weights, strict=True)


class _MAANConvBN2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1,
                 padding=0, groups=1, with_bn=True):
        super().__init__()
        self.add_module("conv", nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding,
            groups=groups, bias=True))
        if with_bn:
            self.add_module("bn", nn.BatchNorm2d(out_channels))
        nn.init.trunc_normal_(self.conv.weight, std=0.02)


class _MAANStarBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden_dim = 2 * dim
        self.dwconv = _MAANConvBN2d(dim, dim, 7, 1, 3, groups=dim)
        self.f1 = _MAANConvBN2d(dim, hidden_dim, with_bn=False)
        self.f2 = _MAANConvBN2d(dim, hidden_dim, with_bn=False)
        self.g = _MAANConvBN2d(hidden_dim, dim)
        self.dwconv2 = _MAANConvBN2d(
            dim, dim, 7, 1, 3, groups=dim, with_bn=False)
        self.act1 = nn.ReLU6()

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act1(x1) * x2
        x = self.dwconv2(self.g(x))
        return residual + x


def _maan_conv_bn_3d(in_channels, out_channels, kernel_size, stride, padding,
                     bias=True):
    conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                     stride=stride, padding=padding, bias=bias)
    nn.init.trunc_normal_(conv.weight, std=0.02)
    return nn.Sequential(OrderedDict((
        ("conv", conv), ("bn", nn.BatchNorm3d(out_channels)))))


class _MAANFrameEncoder(nn.Module):
    out_channels = 128
    output_stride = 16
    stage_channels = (16, 32, 64)
    stage_depths = (1, 1, 3)

    def __init__(self, temporal_length):
        super().__init__()
        self.temporal_length = temporal_length
        self.color_mode = "gray"
        self.input_channels = 1
        self.stem = nn.Sequential(
            _maan_conv_bn_3d(1, 32, (3, 3, 3), (1, 2, 2), (1, 1, 1)),
            nn.ReLU6(),
        )
        self.stage1_blocks = nn.Sequential(_MAANStarBlock(16))
        self.stage2 = nn.Sequential(
            _MAANConvBN2d(16, 32, 3, 2, 1), _MAANStarBlock(32))
        self.stage3 = nn.Sequential(
            _MAANConvBN2d(32, 64, 3, 2, 1),
            _MAANStarBlock(64), _MAANStarBlock(64), _MAANStarBlock(64))
        self.aligned_sequence_channels = 64
        self.final_projection = nn.Conv2d(64, 128, 1)
        nn.init.trunc_normal_(self.final_projection.weight, std=0.02)
        self.spatial_downsample = _maan_conv_bn_3d(
            32, 16, (1, 3, 3), (1, 2, 2), (0, 1, 1))
        self.temporal_merge = _maan_conv_bn_3d(
            64, 64, (temporal_length, 1, 1), (temporal_length, 1, 1),
            (0, 0, 0), bias=False)

    def _canonicalize_video(self, frame):
        if not isinstance(frame, torch.Tensor) or frame.ndim != 5:
            raise ValueError("frame must have shape [B,T,C,H,W] or [B,C,T,H,W]")
        if frame.shape[1] == self.temporal_length and frame.shape[2] in (1, 3):
            sequence = frame.permute(0, 2, 1, 3, 4)
        elif frame.shape[2] == self.temporal_length and frame.shape[1] in (1, 3):
            sequence = frame
        else:
            raise ValueError(f"frame requires T={self.temporal_length} and C=1 or 3")
        if sequence.shape[1] == 3:
            sequence = sequence.mean(dim=1, keepdim=True)
        return sequence

    def forward_sequence(self, frame):
        sequence = self._canonicalize_video(frame)
        sequence = self.stem(sequence)
        sequence = self.spatial_downsample(sequence)
        batch, channels, time, height, width = sequence.shape
        spatial = sequence.permute(0, 2, 1, 3, 4).reshape(
            batch * time, channels, height, width)
        spatial = self.stage1_blocks(spatial)
        spatial = self.stage2(spatial)
        spatial = self.stage3(spatial)
        channels, height, width = spatial.shape[1:]
        return spatial.reshape(batch, time, channels, height, width).permute(
            0, 2, 1, 3, 4)

    @staticmethod
    def temporal_descriptor(sequence):
        descriptor = (sequence[:, :, 1:] - sequence[:, :, :-1]).abs().mean(2)
        return descriptor.flatten(2).transpose(1, 2)

    def merge_sequence(self, sequence):
        sequence = self.temporal_merge(sequence)
        if sequence.shape[2] != 1:
            raise ValueError("frame sequence length does not match temporal_length")
        return self.final_projection(sequence.squeeze(2))

    def forward(self, frame):
        sequence = self.forward_sequence(frame)
        descriptor = self.temporal_descriptor(sequence)
        return self.merge_sequence(sequence), descriptor


class _MAANFrequencyAdapter(nn.Module):
    def __init__(self, temporal_length):
        super().__init__()
        self.temporal_length = temporal_length
        self.num_freq_bins = temporal_length // 2 + 1
        self.eps = 1e-5
        shape = (1, 32, self.num_freq_bins, 1, 1)
        self.global_static_real = nn.Parameter(torch.zeros(shape))
        self.global_static_imag = nn.Parameter(torch.zeros(shape))
        self.freq_filter_real = nn.Parameter(torch.ones(shape))
        self.freq_filter_imag = nn.Parameter(torch.zeros(shape))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mean = x.mean(dim=2, keepdim=True)
        var = x.var(dim=2, keepdim=True, unbiased=False) + self.eps
        std = torch.sqrt(var)
        x_norm = (x - mean) / std
        x_freq = torch.fft.rfft(x_norm, dim=2, norm="ortho")
        x_static = torch.complex(
            self.global_static_real, self.global_static_imag).expand(
                x.shape[0], -1, -1, -1, -1)
        x_dynamic = x_freq - x_static
        freq_filter = torch.complex(self.freq_filter_real, self.freq_filter_imag)
        x_dynamic_filtered = x_dynamic * freq_filter
        x_freq_filtered = x_static + x_dynamic_filtered
        x_filtered = torch.fft.irfft(
            x_freq_filtered, n=x.shape[2], dim=2, norm="ortho")
        x_filtered = x_filtered * std + mean
        return x + self.gamma * x_filtered


class _MAANDepthwiseSeparable3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, (3, 3, 3),
                      stride=(1, 2, 2), padding=(1, 1, 1),
                      groups=in_channels, bias=False),
            nn.Conv3d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _MAANEventEncoder(nn.Module):
    def __init__(self, temporal_length):
        super().__init__()
        self.input_proj = nn.ModuleDict({
            str(c): nn.Conv3d(c, 8, 1, bias=False) for c in (1, 3)})
        self.stem = nn.Sequential(
            nn.Conv3d(8, 8, (3, 3, 3), stride=(1, 2, 2),
                      padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(8), nn.ReLU6(inplace=True))
        self.stages = nn.Sequential(
            _MAANDepthwiseSeparable3D(8, 16),
            _MAANDepthwiseSeparable3D(16, 32))
        self.temporal_score = nn.Linear(32, 1)
        self.freq_adapter = _MAANFrequencyAdapter(temporal_length)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm3d, nn.LayerNorm)):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    @staticmethod
    def _canonicalize_event(x):
        if x.ndim != 5:
            raise ValueError("event must have shape [B,T,C,H,W] or [B,C,T,H,W]")
        if x.shape[1] in (1, 3) and x.shape[2] not in (1, 3):
            return x
        if x.shape[2] in (1, 3):
            return x.permute(0, 2, 1, 3, 4).contiguous()
        return x

    def forward_sequence(self, event):
        x = self._canonicalize_event(event)
        channel_key = str(x.shape[1])
        if channel_key in self.input_proj:
            x = self.input_proj[channel_key](x)
        else:
            x = self.input_proj["1"](x.mean(dim=1, keepdim=True))
        x = self.stem(x)
        x = self.stages(x)
        return self.freq_adapter(x)

    def merge_sequence(self, x):
        pooled = x.mean(dim=(-1, -2)).transpose(1, 2).contiguous()
        temporal_score = self.temporal_score(pooled)
        temporal_weight = torch.softmax(temporal_score, dim=1)
        weight = temporal_weight.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
        return (x * weight).sum(dim=2)

    def forward(self, event):
        return self.merge_sequence(self.forward_sequence(event))


class _MAANGatedFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_proj = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.GroupNorm(1, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 128, 1, bias=False), nn.GroupNorm(1, 128))
        self.channel_gate = nn.Sequential(
            nn.Linear(256, 32), nn.ReLU(inplace=True), nn.Linear(32, 128))
        self.spatial_gate = nn.Conv2d(2, 1, 3, padding=1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    def forward(self, rgb, event):
        residual = self.event_proj(event)
        channel_gate = torch.sigmoid(self.channel_gate(torch.cat(
            [rgb.mean((-1, -2)), residual.mean((-1, -2))], dim=-1)))[:, :, None, None]
        descriptors = torch.cat(
            [rgb.mean(1, keepdim=True), residual.mean(1, keepdim=True)], dim=1)
        spatial_gate = 2 * torch.sigmoid(self.spatial_gate(descriptors))
        gated = channel_gate * spatial_gate * residual
        return rgb + gated


class _MAANGridTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_proj = nn.Sequential(
            nn.Conv2d(128, 64, 1, bias=False), nn.GroupNorm(1, 64), nn.GELU())

    def forward(self, feature_map):
        return self.value_proj(feature_map).flatten(2).transpose(1, 2)


class _SparseHypergraphLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dim = 64
        self.num_edges = 16
        self.rank = 8
        self.topq = 8
        self.receiver_rank = 8
        self.anchor_grid_size = 4

        self.node_proj = nn.Linear(64, 64, bias=False)
        self.edge_proj = nn.Linear(64, 64, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
        )
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.key_proj = nn.Linear(64, 8, bias=False)
        self.edge_queries = nn.Parameter(torch.empty(16, 8))
        nn.init.xavier_uniform_(self.edge_queries)
        self.temporal_key_proj = nn.Linear(64, 8, bias=False)
        nn.init.zeros_(self.temporal_key_proj.weight)
        self.receiver_in = nn.Linear(128, 8, bias=False)
        self.receiver_out = nn.Linear(8, 64, bias=False)
        nn.init.zeros_(self.receiver_out.weight)

    def _geometry(self, nodes, spatial_shape):
        if not isinstance(spatial_shape, (tuple, list, torch.Size)) or len(spatial_shape) != 2:
            raise ValueError("spatial_shape must contain (height, width)")
        height, width = spatial_shape
        if any(isinstance(size, bool) or not isinstance(size, int) for size in spatial_shape):
            raise ValueError("spatial_shape must contain integer dimensions")
        if height < 4 or width < 4 or height * width != nodes.shape[1]:
            raise ValueError("spatial_shape must match N and cover the 4 x 4 anchor grid")

        rows = torch.arange(height, device=nodes.device)
        cols = torch.arange(width, device=nodes.device)
        region_rows = torch.div(rows * 4, height, rounding_mode="floor")
        region_cols = torch.div(cols * 4, width, rounding_mode="floor")
        region_ids = (region_rows[:, None] * 4 + region_cols[None, :]).flatten()
        yy, xx = torch.meshgrid(
            (rows.to(nodes.dtype) + 0.5) / height,
            (cols.to(nodes.dtype) + 0.5) / width,
            indexing="ij",
        )
        positions = torch.stack((yy.flatten(), xx.flatten()), dim=-1)
        edge_ids = torch.arange(self.num_edges, device=nodes.device)
        centers = torch.stack(
            (torch.div(edge_ids, 4, rounding_mode="floor"), edge_ids % 4), dim=-1
        ).to(nodes.dtype)
        centers = (centers + 0.5) / 4
        distance = (positions[None, :, :] - centers[:, None, :]).square().sum(-1)
        anchor_mask = region_ids[None, :] == edge_ids[:, None]
        return anchor_mask, -distance

    def _select_members(self, scores, anchor_mask):
        minimum = torch.finfo(scores.dtype).min
        anchor_scores = scores.masked_fill(~anchor_mask.unsqueeze(0), minimum)
        anchor_index = anchor_scores.argmax(dim=-1, keepdim=True)
        other_scores = scores.scatter(-1, anchor_index, minimum)
        other_indices = other_scores.topk(self.topq - 1, dim=-1).indices
        return torch.cat((anchor_index, other_indices), dim=-1)

    def _member_hidden(self, values, context):
        left, right = self.receiver_in.weight.split(self.dim, dim=1)
        projected_values = F.linear(values, left)
        if values.ndim == 3:
            projected_values = projected_values.unsqueeze(1)
        projected_context = F.linear(context, right - left).unsqueeze(2)
        return F.gelu(projected_values + projected_context)

    def _sparse_update(self, nodes, scores, anchor_mask):
        batch, node_count, dim = nodes.shape
        indices = self._select_members(scores, anchor_mask)
        weights = torch.softmax(scores.gather(-1, indices), dim=-1)

        flat_indices = indices.flatten(1)
        feature_indices = flat_indices.unsqueeze(-1).expand(-1, -1, dim)
        selected_nodes = nodes.gather(1, feature_indices).reshape(
            batch, self.num_edges, self.topq, dim
        )
        values = self.node_proj(selected_nodes)
        context = (values * weights.unsqueeze(-1)).sum(dim=2)
        shared_messages = self.edge_proj(context)

        messages = (shared_messages.unsqueeze(2) * weights.unsqueeze(-1)).flatten(1, 2)
        shared_sum = nodes.new_zeros(batch, node_count, dim).scatter_add(
            1, feature_indices, messages
        )
        degree = nodes.new_zeros(batch, node_count).scatter_add(
            1, flat_indices, weights.flatten(1)
        )
        denominator = degree.clamp_min(1e-6).unsqueeze(-1)
        shared_update = shared_sum / denominator

        hidden = self._member_hidden(values, context)
        rank_indices = flat_indices.unsqueeze(-1).expand(-1, -1, self.receiver_rank)
        rank_messages = (hidden * weights.unsqueeze(-1)).flatten(1, 2)
        rank_sum = rank_messages.new_zeros(batch, node_count, self.receiver_rank).scatter_add(
            1, rank_indices, rank_messages
        )
        correction = self.receiver_out(rank_sum / denominator)
        return shared_update + correction

    def _dense_update(self, nodes, scores):
        weights = torch.softmax(scores, dim=-1)
        values = self.node_proj(nodes)
        context = torch.bmm(weights, values)
        shared_messages = self.edge_proj(context)
        denominator = weights.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        shared_update = torch.bmm(weights.transpose(1, 2), shared_messages) / denominator
        hidden = self._member_hidden(values, context)
        rank_update = torch.einsum("ben,benr->bnr", weights, hidden) / denominator
        return shared_update + self.receiver_out(rank_update)

    def forward(self, nodes, descriptor, spatial_shape, *, dense_routing=False):
        if not isinstance(nodes, torch.Tensor) or nodes.ndim != 3 or nodes.shape[-1] != self.dim:
            raise ValueError("nodes must have shape [B, N, 64]")
        if not nodes.is_floating_point():
            raise ValueError("nodes must be floating point")
        if (
            not isinstance(descriptor, torch.Tensor)
            or descriptor.shape != nodes.shape
            or descriptor.device != nodes.device
            or descriptor.dtype != nodes.dtype
        ):
            raise ValueError("descriptor must match nodes in shape, device, and dtype")
        if not isinstance(dense_routing, bool):
            raise ValueError("dense_routing must be a boolean")

        anchor_mask, position_score = self._geometry(nodes, spatial_shape)
        keys = self.key_proj(nodes) + self.temporal_key_proj(descriptor)
        scores = torch.matmul(keys, self.edge_queries.t()).transpose(1, 2) / math.sqrt(self.rank)
        scores = scores + position_score.unsqueeze(0)
        if dense_routing:
            update = self._dense_update(nodes, scores)
        else:
            update = self._sparse_update(nodes, scores, anchor_mask)

        combined = self.norm1(nodes + update)
        return self.norm2(combined + self.out_proj(combined))
