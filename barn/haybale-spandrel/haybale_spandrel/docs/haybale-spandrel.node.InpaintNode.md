# Inpaint

Fills the masked part of an image with a loaded inpainting model

Fills the masked part of an image with a loaded inpainting model, such as LaMa.

Connect `Model` to Load Spandrel Model. White in `Mask` marks what to fill; a mask of a
different size is stretched to the image. The whole image runs at once, and
transparency is kept as it was. A super-resolution model here is an error. Fields
stamped on the image carry over.

## Inlets

- **Image** · `IMAGE` — Image to fill
- **Mask** · `GRAY_IMAGE` — White marks what to fill
- **Model** · `INPAINT_MODEL` — A loaded inpainting model

## Outlets

- **Image** · `IMAGE` — The filled image

## Reference

- Ports: `image` (`haybale-image:type:IMAGE`), `mask` (`haybale-image:type:GRAY_IMAGE`), `model` (`haybale-spandrel:type:INPAINT_MODEL`), `out_image` (`haybale-image:type:IMAGE`)
