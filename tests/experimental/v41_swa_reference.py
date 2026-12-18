"""CPU reference for the SWA-specific MX32 encodings and output layout."""

import torch


def quantize_qa(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    groups = values.float().unflatten(-1, (-1, 32))
    exponent = torch.floor(torch.log2(groups.abs().amax(-1))).sub(8).clamp_min(-22)
    scaled = groups / torch.exp2(exponent).unsqueeze(-1)
    payload = scaled.clamp(-448, 448).flatten(-2).to(torch.float8_e4m3fn)
    return payload, (exponent + 127).to(torch.uint8).contiguous().view(torch.int16)


def encode_kv(rows: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    rows = rows.float().clone()
    even, odd = rows[:, 448::2].clone(), rows[:, 449::2].clone()
    cos, sin = angles.chunk(2, dim=-1)
    rows[:, 448::2] = even * cos - odd * sin
    rows[:, 449::2] = even * sin + odd * cos
    groups = rows.bfloat16().float().unflatten(-1, (16, 32))
    exponent = torch.ceil(torch.log2(groups.abs().amax(-1) / 448)).clamp_min(-22)
    scales = torch.exp2(exponent)
    payload = (groups / scales.unsqueeze(-1)).flatten(-2).to(torch.float8_e4m3fn)
    return torch.cat((payload.view(torch.uint8), scales.bfloat16().view(torch.uint8)), dim=-1)


def split_q(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[:, :32768].flatten(), q[:, 32768:].flatten()))
