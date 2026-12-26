# AMDE Modality Provider SDK

Module: `src/amde_v8/sdk.py` (`ModalityProvider`) paired with `src/amde_v8/nd_data.py` (`NDTensorContract`).

## Contract
- Every modality provider exposes `manifest: CapabilityManifest` and `run(data, *, task, config=None) -> dict[str, Any]`.
- Register via `register_modality_provider(registry, provider)`.
- Built-in CPU-first reference pipelines live under `src/amde_v8/modalities/`: `text`, `image_2d`, `audio`, `video`, `timeseries`, `graph`, `spatial_3d`, `spatiotemporal_4d`, and `cross_modal`.
- Validate shape, semantic axis roles, units, coordinate frames, and time semantics before feature extraction (`NDTensorContract.validate()`).
- Optional neural backbones (transformers, CNN/ViT, neural audio/video, GNNs, 3D/4D deep models) plug in via `ModalityProvider` with `required_profile="full"` without becoming mandatory `classic` dependencies.
