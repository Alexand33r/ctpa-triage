# Third-party data, models and software

Checked against each project's own page on 2026-12-30. Re-check at release time.

| Component | Use | License | Source |
|---|---|---|---|
| CAD-PE (Gonzalez et al., arXiv 2003.13440) | Training data and every image shown in the demo | CC BY 4.0 (the dataset page says Creative Commons Attribution; version as recorded in ADR 0005) | https://ieee-dataport.org/open-access/cad-pe, DOI 10.21227/9bw7-6823 |
| RSPECT (RSNA-STR PE CT) | Ingestion pipeline and embedding baseline only; nothing derived is published | RSNA MIRA non-commercial terms | `docs/data.md` |
| TotalSegmentator (Wasserthal et al.) | Pulmonary vessel tree in the demo, run from a separate environment (version 2.18.0) | Code and weights listed by its README as available under Apache-2.0 | https://github.com/wasserth/TotalSegmentator |
| DINOv2-small (Meta) | Frozen encoder of the RSPECT baseline (`facebook/dinov2-small`, pinned revision in `eval/features.py`) | Apache-2.0 | https://huggingface.co/facebook/dinov2-small |
| MONAI | 3D U-Net building block | Apache-2.0 | https://github.com/Project-MONAI/MONAI |
| PyTorch, MLflow, nibabel, PyVista | Training, tracking, files, 3D rendering | BSD-style, Apache-2.0, MIT, MIT | each project's repository |
| niivue | Web viewer, vendored as `docs/demo/niivue.umd.js` | BSD-2-Clause (`docs/demo/niivue.LICENSE`) | https://github.com/niivue/niivue |
| Inter | Typeface in the film (`demo/fonts`) | SIL Open Font License 1.1 | https://rsms.me/inter/ |
| Waiting II by Kistol | Film music, if it stays in the final film | CC0 | https://opengameart.org/content/waiting-ii (`docs/music.md`) |

FUMPE (a possible extra training set) is not used: its license was not verified.
