# Spandrel Model Info

Tells what a loaded spandrel model is: architecture, purpose, scale, device, precision

Tells what a loaded model is.

- `Architecture`: the network design, e.g. `ESRGAN` or `RealESRGAN Compact`.
- `Purpose`: `SR` (enlarges), `Restoration` (same size), `FaceSR` or `Inpainting`.
- `Scale`: how many times larger the result is.
- `Input Channels`, `Output Channels`: 1 (gray), 3 (RGB) or 4 (RGBA).
- `Tiling`: `SUPPORTED`, `DISCOURAGED` (runs whole unless a tile size is set) or
  `INTERNAL` (the model tiles itself).
- `fp16`, `bf16`: whether the model can run in that precision.
- `Min Size`, `Multiple Of`: input sizes the model needs; smaller or odd sizes
  are padded for it.
- `Non-commercial`: whether the architecture's code is licensed for
  non-commercial use only.
- `Device`, `Precision`: where and how this copy runs.
- `Parameters`: the number of weights.

## Inlets

- **Model** · `LOADED_MODEL` — Loaded model to describe

## Outlets

- **Architecture** · `STRING` — Architecture name, such as ESRGAN
- **Purpose** · `STRING` — What the model does, such as SR or Inpainting
- **Scale** · `INT` — Upscale factor; 1 for restoration
- **Input Channels** · `INT` — Channels the model takes: 1, 3 or 4
- **Output Channels** · `INT` — Channels the model returns
- **Tiling** · `STRING` — Whether it can run in tiles: SUPPORTED, DISCOURAGED or INTERNAL
- **fp16** · `BOOL` — Whether it runs in half precision (fp16)
- **bf16** · `BOOL` — Whether it runs in bfloat16
- **Min Size** · `INT` — Smallest input side in pixels
- **Multiple Of** · `INT` — Input sides must be a multiple of this
- **Non-commercial** · `BOOL` — Whether the model's architecture is licensed for non-commercial use only
- **Device** · `STRING` — Where it runs, such as mps or cuda:0
- **Precision** · `STRING` — Number format it runs in, such as fp16
- **Parameters** · `INT` — Number of weights

## Reference

- Ports: `model` (`haybale-spandrel:type:LOADED_MODEL`), `architecture` (`haywire-core:type:STRING`), `purpose` (`haywire-core:type:STRING`), `scale` (`haywire-core:type:INT`), `input_channels` (`haywire-core:type:INT`), `output_channels` (`haywire-core:type:INT`), `tiling` (`haywire-core:type:STRING`), `supports_fp16` (`haywire-core:type:BOOL`), `supports_bf16` (`haywire-core:type:BOOL`), `min_size` (`haywire-core:type:INT`), `multiple_of` (`haywire-core:type:INT`), `noncommercial` (`haywire-core:type:BOOL`), `device` (`haywire-core:type:STRING`), `precision` (`haywire-core:type:STRING`), `parameters` (`haywire-core:type:INT`)
