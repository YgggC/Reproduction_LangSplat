# LangSplat (3D Language Gaussian Splatting): Custom-Scene Reproduction Technical Report

---

## 1. Evidence and Scope

This report reconciles the reproduction summary with the two audit files in `metrics/`:

- [`experiment_audit.json`](metrics/experiment_audit.json) records the GPU, software versions, dataset image count and dimensions, trained point count, and checkpoint path.
- [`cloud_forensic_timeline.json`](metrics/cloud_forensic_timeline.json) records selected file timestamps and stage records.

The records support some hardware, output, and timestamp statements, but not every runtime, resource, cost, or quality claim previously made. File timestamp spans should not be treated as process runtimes unless the data explicitly records a stage duration.

## 2. Audited Environment and Output

| Item | Value recorded in the audit |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 3090 |
| VRAM | 23.56 GB |
| CUDA version | 11.8 |
| PyTorch version | `2.0.0+cu118` |
| Dataset images | 168 |
| Image dimensions (audit field `image_dimensions_WxH`) | `900 x 1600` |
| Trained 3DGS points | 615,250 |
| Checkpoint | `point_cloud/iteration_30000/point_cloud.ply` |

The checkpoint path includes `iteration_30000`, so the audit identifies a checkpoint under that iteration directory. The JSON does not separately report training duration or image-quality evaluation results.

## 3. Timeline Records

| Stage | Timestamp/count/duration recorded | What can be concluded |
| :--- | :--- | :--- |
| Video frame extraction | 168 files; first file at 2026-11-16 02:05:03 and last at 02:05:10; duration recorded as 6.5 seconds / 0.11 minutes | The JSON explicitly records a 6.5-second span for these files. |
| COLMAP SfM | 2026-11-16 03:36:57–04:16:28; 39.51 minutes | A stage duration of about 39.5 minutes is explicitly recorded. |
| RGB 3DGS training | Checkpoint saved at 2026-11-16 04:40:29 | No start timestamp or duration is supplied. |
| SAM/CLIP distillation artifacts | 168 files; first and last timestamps 05:45:24 and 05:45:25; duration listed as 1.0 second / 0.02 minutes | This is an artifact timestamp span and does not establish model-compute duration. |
| Autoencoder 3D-projection artifacts | 168 files; both timestamps 06:09:13; duration listed as 0 seconds | This does not establish model-compute duration. |
| LangSplat rendering artifacts | 168 files; 06:24:09–06:24:54; duration listed as 45.4 seconds / 0.76 minutes | The JSON records a 45.4-second timestamp span. |
| Overall observed artifact span | 02:05:03 to 06:24:54 on 2026-11-16 | About 4 hours 19 minutes 51 seconds between the first extracted-frame timestamp and the last rendering-artifact timestamp. This is not a measurement of continuous machine uptime or active computation. |

The gaps between recorded stages and the absence of start times for some processes mean the stage entries cannot be summed to infer a reliable total runtime. In particular, the first-to-last artifact span includes any idle time and is not equivalent to billed uptime.

## 4. Metrics Not Established by These JSON Files

The two JSON files do not provide evidence for the following values. They should not be presented as verified audit results without additional logs or evaluation outputs:

- Initial COLMAP sparse-point count.
- PSNR or L1 reconstruction loss.
- Per-stage GPU memory or system RAM peaks.
- RGB 3DGS, SAM/CLIP, or autoencoder computation durations.
- Total GPU compute time or continuous cloud machine uptime.
- Cloud billing amount or experiment cost.
- Quantitative bounding-box accuracy or prompt confidence.

The qualitative result images and notebook may document additional observations, but they are not measurements contained in the two JSON audit files.

## 5. Scene and Qualitative Results

The repository presents a custom tabletop scene with eight objects: a toy duck, roast duck model, green frog toy, peanuts, red panda plush, kebab plush, chili plush, and miniature bubble tea. The `results/` images show example natural-language query outputs and coarse-/fine-grained prompt comparisons. These are qualitative illustrations and should not be interpreted as measured accuracy unless a separate evaluation protocol and results are provided.

## 6. Reproduction Notes

The notebook contains the reproduction workflow and commands. The forensic timeline's `recent_commands` field lists attempted repository-download commands, but it does not establish which command ultimately succeeded or provide a complete record of software setup. For an independently reproducible run, record the exact source revision, complete environment, command outputs, process start/end times, resource usage, billing interval, and evaluation results.

---

## Conclusion

The audit files confirm a run associated with an NVIDIA GeForce RTX 3090, CUDA 11.8, PyTorch `2.0.0+cu118`, 168 dataset images, a recorded image size of `900 x 1600`, and a 615,250-point 3DGS checkpoint in the iteration-30,000 directory. They also explicitly record a 39.51-minute COLMAP stage and a 45.4-second rendering-artifact span. Other elapsed-time, cost, resource-usage, sparse-point, and image-quality claims require supporting evidence beyond these two JSON files.
