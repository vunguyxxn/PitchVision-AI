"""Capture actual dependency, GPU, FFmpeg and package-license evidence."""
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, errors='replace')
    return dict(command=args, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)


def main():
    import cv2
    import imageio_ffmpeg
    import psutil
    import torch
    data = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                ram=psutil.virtual_memory()._asdict(), disk=psutil.disk_usage(str(ROOT))._asdict(),
                torch_version=torch.__version__, torch_cuda_runtime=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), system_ffmpeg=shutil.which('ffmpeg'),
                ffmpeg_binary=imageio_ffmpeg.get_ffmpeg_exe())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        data['gpu'] = dict(name=props.name, vram_bytes=props.total_memory,
                           capability=torch.cuda.get_device_capability(0),
                           tensor_check=(torch.ones(2, device='cuda') * 2).cpu().tolist())
    data['ffmpeg'] = command([data['ffmpeg_binary'], '-version'])
    data['ffmpeg_build'] = command([data['ffmpeg_binary'], '-buildconf'])
    data['nvidia_smi'] = command(['nvidia-smi'])
    data['opencv_build'] = cv2.getBuildInformation()
    (ROOT/'benchmarks/environment.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    licenses = []
    for dist in sorted(md.distributions(), key=lambda d: d.metadata['Name'].lower()):
        name = dist.metadata['Name']
        row = dict(name=name, version=dist.version, license=dist.metadata.get('License'),
                   license_expression=dist.metadata.get('License-Expression'),
                   classifiers=[c for c in dist.metadata.get_all('Classifier', []) if c.startswith('License')],
                   notice_files=[])
        for file in dist.files or []:
            if not any(p.endswith(('.dist-info', '.egg-info')) for p in file.parts):
                continue
            if not any(token in file.name.lower() for token in ('license', 'copying', 'notice')):
                continue
            source = Path(dist.locate_file(file))
            if source.is_file():
                target = ROOT/'docs/licenses/installed'/name/Path(*file.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                row['notice_files'].append(str(target.relative_to(ROOT)))
        licenses.append(row)
    (ROOT/'benchmarks/dependency_licenses.json').write_text(json.dumps(licenses, indent=2), encoding='utf-8')
    (ROOT/'benchmarks/installed_versions.json').write_text(json.dumps({d.metadata['Name']:d.version for d in md.distributions()}, indent=2), encoding='utf-8')
    print(json.dumps({k: data[k] for k in ('python', 'torch_version', 'torch_cuda_runtime', 'cuda_available', 'gpu', 'ffmpeg_binary')}, indent=2))


if __name__ == '__main__':
    main()
