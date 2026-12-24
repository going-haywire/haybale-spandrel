# Upscale Image

Enlarges or restores an image with a loaded model

Enlarges or restores an image with a loaded model.

Connect `Model` to Load Spandrel Model. The result stays on the model's device, so a
following model step runs without copying.

- `Scale`: size of the result relative to the image; `0` uses the model's own
  scale. A larger scale runs the model again (a 4x model twice for 8x or 16x);
  a scale between steps is reached by scaling the result down smoothly.
- `Tile Size`: large images run in tiles that fit the memory budget (*Spandrel*
  settings). `auto` picks the size, `none` runs the whole image at once, a number
  sets the tile side in pixels. A model that tiles itself is never tiled.
- `Alpha`: for images with transparency. `resize` scales the transparency
  smoothly; `model` runs it through the model too, which takes twice as long and
  keeps edges sharper.

A gray image comes back gray. A colour image through a grayscale model comes
back gray, with a note on the card.

Fields stamped on the image carry over unchanged, so a field holding a position or
a size in pixels no longer matches the result.

## Inlets

- **Image** · `IMAGE` — Image to process
- **Model** · `IMAGE_MODEL` — A loaded image-to-image model
- **Scale** · `FLOAT` — Size of the result relative to the input; 0 is the model's own scale

## Config

- **Tile Size** · `STRING` — Tile edge in pixels; auto fits the memory, none runs the whole image at once
- **Alpha** · `STRING` — Alpha channel: resize scales it smoothly, model runs it through the model
- **Tiles** · `PROGRESS`

## Outlets

- **Image** · `IMAGE` — The processed image

## Settings

- **Tiles** (progress) · default `PROGRESS(active=False, fraction=None, label='')`

## Reference

- Ports: `image` (`haybale-image:type:IMAGE`), `model` (`haybale-spandrel:type:IMAGE_MODEL`), `scale` (`haywire-core:type:FLOAT`), `tile_size` (`haywire-core:type:STRING`), `alpha` (`haywire-core:type:STRING`), `out_image` (`haybale-image:type:IMAGE`), `progress.main` (`haywire-core:type:PROGRESS`)
- Settings: `progress.main`
