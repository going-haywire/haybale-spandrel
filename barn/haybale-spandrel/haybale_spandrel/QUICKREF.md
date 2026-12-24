# haybale-spandrel — component index (v0.0.4)

## node
- `haybale-spandrel:node:InpaintNode` — Inpaint — Fills the masked part of an image with a loaded inpainting model  _tags: inpaint, fill, remove, erase, mask, lama, model, spandrel_
- `haybale-spandrel:node:LoadSpandrelModelNode` — Load Spandrel Model — Loads a spandrel (PyTorch image) model onto the GPU or CPU, for Upscale Image or Inpaint  _tags: model, load, load model, spandrel, upscale, esrgan, pytorch, torch, gpu_
- `haybale-spandrel:node:SpandrelModelInfoNode` — Spandrel Model Info — Tells what a loaded spandrel model is: architecture, purpose, scale, device, precision  _tags: model, info, scale, architecture, spandrel_
- `haybale-spandrel:node:UpscaleImageNode` — Upscale Image — Enlarges or restores an image with a loaded model  _tags: upscale, super resolution, sr, enlarge, restore, esrgan, model, spandrel_

## macro
- `haybale-spandrel:macro:Upscaler` — Upscaler — 

## catalog
- `haybale-spandrel:catalog:2x-realesrgan-x2plus` — RealESRGAN_x2Plus — [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) aims at developing Practical Algorithms for General Image/Video Restoration.

Real-ESRGAN aims at developing Practical Algorithms for General Image/Video Restoration.
We extend the powerful ESRGAN to a practical restoration application (namely, Real-ESRGAN), which is trained with pure synthetic data.
- `haybale-spandrel:catalog:4x-realesr-animevideo-v3` — RealESR AnimeVideo v3 — [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) aims at developing Practical Algorithms for General Image/Video Restoration.

Real-ESRGAN aims at developing Practical Algorithms for General Image/Video Restoration.
We extend the powerful ESRGAN to a practical restoration application (namely, Real-ESRGAN), which is trained with pure synthetic data.

We add small models that are optimized for anime videos :-)

We have made the following improvements:
- better naturalness
- Fewer artifacts
- more faithful to the original colors
- better texture restoration
- better background restoration
- `haybale-spandrel:catalog:4x-realesr-general-x4v3` — RealESR General x4 v3 — [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) aims at developing Practical Algorithms for General Image/Video Restoration.

Real-ESRGAN aims at developing Practical Algorithms for General Image/Video Restoration.
We extend the powerful ESRGAN to a practical restoration application (namely, Real-ESRGAN), which is trained with pure synthetic data.

A tiny small model for general scenes.
- `haybale-spandrel:catalog:4x-realesrgan-x4plus` — RealESRGAN_x4Plus — [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) aims at developing Practical Algorithms for General Image/Video Restoration.

Real-ESRGAN aims at developing Practical Algorithms for General Image/Video Restoration.
We extend the powerful ESRGAN to a practical restoration application (namely, Real-ESRGAN), which is trained with pure synthetic data.

## type
- `haybale-spandrel:type:IMAGE_MODEL` — Image Model — A loaded image-to-image model: upscaling and restoration
- `haybale-spandrel:type:INPAINT_MODEL` — Inpainting Model — A loaded model that fills a masked part of an image
- `haybale-spandrel:type:LOADED_MODEL` — Loaded Model — A model loaded on a device, ready to run. Never saved with the graph.

## setting
- `haybale-spandrel:setting:SpandrelSettings` — Spandrel — Device, precision and memory for models

## panel
- `haybale-spandrel:panel:SpandrelSettingsPanel` — Spandrel — Device, precision and memory budget for spandrel models.
