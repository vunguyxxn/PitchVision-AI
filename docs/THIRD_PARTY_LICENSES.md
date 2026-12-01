# Third-party code, weights and data

Reviewed 2026-11-30. PitchVision AI has no whole-project LICENSE assigned. This is an engineering provenance assessment, not a declaration of commercial clearance. No remote repository, publication or deployment was performed.

## Current scoped decision — broadcast evaluation follow-up

This supersedes the earlier blanket local-evaluation checkpoint block below. The pinned soccer README explicitly identifies the detection model used in its demo as AGPL-3.0 and links its official setup procedure, which supplies the exact three Drive IDs. On re-review, that publisher declaration plus the official artifact links is accepted as the provenance/licensing basis for the user's repeatedly authorized **private local, noncommercial evaluation**, under the license's running/private-use provisions. This is an engineering assessment of the declared demo terms, not a newly discovered per-file license certificate. Individual weight notices are still absent and the earlier concern is retained. All three exact official files were downloaded, SHA-256 recorded and kept outside Git. No third-party mirror or MIT relabeling was used. configs/models.yaml explicitly limits scope and marks redistribution_cleared=false. Before distribution, network service deployment or commercial use, resolve the remaining terms and copyleft obligations; no whole-project license is assigned here.

SoccerNet GSR public task resources are evaluated under the publisher's research-use statement at https://www.soccer-net.org/faq and official task download instructions. The public GSR HF repository declares GPL-3.0 metadata, but that is not treated as a transfer of broadcast rights: underlying footage remains protected, local research only, no marketing/public-demo redistribution. Raw-video repositories requiring NDA were probed and found unavailable; they were not accessed through alternative routes to bypass that gate. Public GSR task archives are a separately documented publisher distribution. Candidate JPEGs/labels are read selectively through standard HTTP Range from official archives, not an entire split download. Data and output footage remain outside Git; attribution and source revisions will accompany local derivatives.

| Component | Code terms / evidence | Weight/data terms | Phase 01 decision |
|---|---|---|---|
| Roboflow Sports, pinned commit | [MIT LICENSE](https://github.com/roboflow/sports/blob/e93359011b2b968a5ef0465613bf6a34f098c885/LICENSE), copyright 2024 Roboflow | Does not identify a license for each linked Drive file | Install code, preserve notice |
| Supervision 0.25.1 | [MIT](https://github.com/roboflow/supervision/blob/0.25.1/LICENSE.md) | No model weights bundled by this project | Install; preserve installed license |
| PyTorch 2.6.0 / torchvision 0.21.0 | [PyTorch BSD-style license and third-party notices](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE); torchvision BSD-3-Clause metadata | CUDA runtime has separate NVIDIA terms in wheel notices | Install local wheel; do not redistribute runtime |
| Ultralytics 8.3.70 | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/v8.3.70/LICENSE); [official policy](https://www.ultralytics.com/legal/agpl-3-0-software-license) | Model licensing must be assessed alongside code and dataset provenance | Local code inspection/testing only; no closed-source licensing assertion |
| Player, ball, pitch Drive checkpoints | Official setup.sh provides source IDs | Pinned soccer README declares AGPL-3.0; no per-file notice supplied | Scoped `private_local_noncommercial_evaluation` only; downloaded & SHA-256 verified outside Git; `redistribution_cleared: false` |
| google/siglip-base-patch16-224 | transformers Apache-2.0 | [Official model card Apache-2.0](https://huggingface.co/google/siglip-base-patch16-224) | Approved feature model; download revision/hash recorded if successful |
| Three Roboflow Universe datasets | [Player](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc), [ball](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg), [pitch](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi) pages display CC BY 4.0 | Attribution required; this page label alone does not establish the terms of old Drive weight files | No training dataset downloaded |
| DFL demo videos in setup.sh | Sports README traces data to DFL Bundesliga Data Shootout | [Competition rules](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/rules) could not be read without interactive access; no explicit per-file rights in setup | BLOCKED; no inferred MIT rights over footage |
| SoccerTrack v2 footage and MOT GT, v1.2 commit 325bd4c57ee8e135ab652f3921d274526ada496b | [Dataset license CC BY 4.0](https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA), distinct MIT source | User accepted [canonical HF access conditions](https://huggingface.co/datasets/atomscott/soccertrack-v2); stored authentication and gated file access verified | Three MOT video/GT pairs downloaded; 32-second derivatives prepared, attributed and hashed; raw/derived data excluded from Git |
| `mguti97/PnLCalib` (commit `42088864170f75ea02e76d20e9a9a1db59edb3e3`) | [GPL-2.0-or-later](https://github.com/mguti97/PnLCalib/blob/42088864170f75ea02e76d20e9a9a1db59edb3e3/LICENSE) (isolated outside project at `E:/PitchVision-References/PnLCalib`) | Official `SV_kp` (`sha256: 7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113`) & `SV_lines` (`sha256: d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455`) declared **CC BY 4.0** in README | Private local noncommercial evaluation via thin adapter (`pnlcalib_adapter.py`); weights outside Git; GPL-2.0 copyleft obligations apply if distributed |

Dataset CC BY 4.0, upstream MIT, model code AGPL and feature-model Apache-2.0 are different grants. None is silently substituted for another. Notebook model type and dataset version establish intended training provenance, not byte identity or license of the Drive checkpoints. Need an official weight release/model card or rights-holder confirmation tying each checkpoint to applicable terms. Do not flip download_allowed merely because code is MIT or files are publicly reachable.

## Follow-up local-research assessment

The user clarified that the scope is private local research/development/testing only, with no weight redistribution or commercial deployment. The pinned soccer README labels its YOLOv8 detection component AGPL-3.0 and sports analytics MIT. [AGPL section 2](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.70/LICENSE) grants running covered unmodified programs; it does not itself identify who licensed a particular externally hosted custom checkpoint. The [Roboflow model licensing page](https://roboflow.com/licensing) describes YOLOv8's copyleft terms, while [Ultralytics' current guidance](https://www.ultralytics.com/license) makes broader project-source claims even for R&D. These sources establish that local research is not an automatic exception to all obligations. They do not supply a distinct per-Drive-checkpoint grant or provenance manifest. No conclusion that AGPL bans local execution is made. Exact checkpoint clearance remains unresolved; no entire-project licensing decision or enterprise purchase was made. Alternative model compatibility is assessed in MODEL_EVALUATION.md.

SoccerTrack data clearance is separate and **verified CC BY 4.0**. After the user configured authentication and accepted conditions, canonical HF access succeeded. Exactly three selected MOT clips plus paired GT were downloaded; dataset revision, source/output hashes, changes, attribution and frame mapping are retained. Earlier Drive quota failures remain historical evidence in benchmarks/video_access.json, not a current HF blocker. Credentials are resolved inside huggingface_hub and are not printed or stored in reports/source. No account creation, quota bypass, paid call, bulk dataset download or redistribution occurred. See DATASET_PREPARATION.md and datasets/ATTRIBUTION.md.

The prepared GT covers only player/goalkeeper boxes and IDs. Ground-truth access does not authorize claiming that MOT clip indexes address full-match GSR/ball/BAS. Their undocumented offset was left unknown; no unrelated labels were imported under an assumed synchronization. Real SigLIP/UMAP/KMeans inference uses GT crops and remains distinct from the still-blocked YOLO checkpoint baseline. Follow-up searches found third-party HF uploads with MIT/AGPL labels, but no authoritative link granting terms for the exact original Drive trio; those uploads were not downloaded or treated as cleared substitutes.

## Other direct runtime/development dependencies

Installed distribution metadata and license files are captured in `benchmarks/dependency_licenses.json` and `docs/licenses/installed/`; see that inventory for exact installed versions and original texts. The dependency lock is `uv.lock`.

| Direct dependency | License indicated by upstream/distribution |
|---|---|
| OpenCV Python | Apache-2.0; bundled OpenCV and codecs have additional notices |
| NumPy | BSD-3-Clause and bundled third-party notices |
| scikit-learn | BSD-3-Clause |
| umap-learn | BSD-3-Clause |
| transformers | Apache-2.0 |
| gdown | MIT |
| PyYAML | MIT |
| psutil | BSD-3-Clause |
| imageio-ffmpeg | BSD-2-Clause Python wrapper; bundled FFmpeg separate license/build flags |
| shapely 2.2.0 | BSD-3-Clause (required by PnLCalib line-refinement utilities) |
| pytest | MIT |
| torchvision | BSD-3-Clause, additional third-party notices |
| setuptools (build) | MIT |
| uv (bootstrap tool) | MIT or Apache-2.0 |

Sports additionally requires protobuf (BSD-3-Clause), sentencepiece (Apache-2.0) and tqdm (MIT/MPL-2.0 portions). Transitives are inventoried separately, not assumed to inherit the top-level package's license. Wheel metadata is evidence of a package declaration; bundled native libraries and CUDA/FFmpeg still require their notices. FFmpeg build configuration/version is recorded in ENVIRONMENT. No system FFmpeg or driver was replaced. Before distribution, review bundled runtime obligations and all artifact notices. Missing exact checkpoint rights are an explicit unresolved gate.
