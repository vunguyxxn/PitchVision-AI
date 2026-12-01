# Environment — measured 2026-11-30

Evidence: benchmarks/environment.json, windows_environment.json, installed_versions.json. These are actual machine measurements, not target specifications.

| Item | Result |
|---|---|
| OS | Windows 11 Home Single Language, build 10.0.26200 |
| CPU | Intel Core i5-12450HX, 8 cores / 12 logical processors |
| RAM | 12,578,578,432 bytes (~11.71 GiB usable); availability fluctuated from ~0.5 to 2.5 GB during inspection |
| GPUs | Intel UHD Graphics; NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| NVIDIA VRAM | 6,441,926,656 bytes reported by PyTorch; nvidia-smi 6144 MiB (WMI AdapterRAM truncated, not used for VRAM) |
| Driver | NVIDIA 581.86; nvidia-smi advertises maximum CUDA compatibility 13.0 |
| Python selected | CPython 3.11.3 x64; project .venv; upstream requires >=3.11 |
| Other installed Python | 3.12 and 3.14 available; not changed |
| Git | 2.53.0.windows.2 |
| Bootstrap | uv 0.13.10 installed in .venv |
| PyTorch | 2.6.0+cu124, torchvision 0.21.0+cu124, bundled CUDA runtime 12.4 |
| CUDA verification | torch.cuda.is_available() True; compute capability 8.6; actual CUDA tensor calculation returned [2.0, 2.0] |
| FFmpeg | System PATH had none. Project-local imageio-ffmpeg provides FFmpeg 7.1, executable tested with -version and -buildconf |
| Disk initial | C free ~44.06 GB; E free ~131.31 GB (decimal) |
| Disk after install snapshot | E free 124,904,873,984 bytes (~116.33 GiB); includes local venv/assets |

Use `--device auto` (CUDA if available) or explicit `--device cpu`. Explicit unavailable CUDA is an error rather than an unnoticed fallback. Intel GPU is not selected: this pipeline uses torch CUDA/CPU and has no configured DirectML/XPU backend. macOS MPS is not relevant to this Windows machine. CUDA toolkit installation was unnecessary; no driver or system runtime was modified. The nvidia-smi CUDA number is a driver capability, not the installed PyTorch runtime version.

Pinned direct versions are in pyproject.toml; all resolved transitives/hashes in uv.lock. Important packages: sports 0.1.0 at e93359011b2b968a5ef0465613bf6a34f098c885; supervision 0.25.1; OpenCV 4.11.0.86; NumPy 1.26.4; transformers 4.49.0; scikit-learn 1.6.1; UMAP 0.5.7; ultralytics 8.3.70; pytest 8.3.4. `uv pip check` passed. Import tests passed, including sports.common.team and ultralytics. Full results and warnings are recorded in PROJECT_STATE.

FFmpeg binary build has --enable-gpl and --enable-version3 plus libx264/libx265; its binary obligations differ from imageio-ffmpeg's BSD wrapper. Preserve bundled license files; no FFmpeg binary is committed or redistributed. Source notices are retained under docs/licenses/installed.

Installation warning: cache on C and project on E prevented hardlinks; uv safely copied files. Use `UV_LINK_MODE=copy` on this layout. First imports/Numba compilation were slow under limited RAM; this is not inference throughput. No player/pitch/ball performance has been measured. Avoid simultaneous large model loads until real VRAM/RAM profiling is available.
