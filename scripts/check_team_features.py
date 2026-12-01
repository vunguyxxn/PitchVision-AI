"""Real upstream TeamClassifier check on GT crops, NOT the original soccer baseline."""
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.config import detect_device, load_config, resolve_model
from scripts.prepare_soccertrack import MATCHES, SELECTED_STARTS
from scripts.soccertrack_utils import load_mot, write_json


def main() -> int:
    import cv2
    import numpy as np
    import supervision as sv
    import torch
    import sports.common.team as upstream_team
    device = detect_device()
    upstream_team.SIGLIP_MODEL_PATH = str(resolve_model(load_config(), 'team_features'))
    output = ROOT/'outputs/team_features'
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for match in MATCHES:
        start_time = time.perf_counter()
        row = dict(match_id=match, device=device, experiment='upstream_team_classifier_with_GT_boxes',
                   is_original_soccer_baseline=False, detector_executed=False,
                   gt_team_labels_available=False, team_accuracy=None,
                   prediction_frames_overlap_fit_frames=True,
                   source_video=f'mot/clips/{match}.mp4', source_start_frame=SELECTED_STARTS[match],
                   dataset_revision='325bd4c57ee8e135ab652f3921d274526ada496b')
        try:
            raw = ROOT/'datasets/soccertrack_v2'
            gt = load_mot(raw/f'mot/{match}.txt')
            capture = cv2.VideoCapture(str(raw/f'mot/clips/{match}.mp4'))
            crops, samples = [], []
            try:
                for offset in range(0, 800, 100):
                    index = SELECTED_STARTS[match] + offset
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError('Could not decode GT crop source frame')
                    boxes = gt[gt[:, 0] == index]
                    xyxy = boxes[:, 2:6].copy(); xyxy[:, 2:] += xyxy[:, :2]
                    frame_crops = [sv.crop_image(frame, box) for box in xyxy]
                    if any(crop.size == 0 for crop in frame_crops):
                        raise ValueError('Empty GT crop')
                    crops.extend(frame_crops)
                    if offset in (0, 400, 700):
                        samples.append((index, frame, boxes, frame_crops))
            finally:
                capture.release()
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            model = upstream_team.TeamClassifier(device=device, batch_size=16)
            fit_start = time.perf_counter()
            model.fit(crops)
            fit_seconds = time.perf_counter() - fit_start
            predictions = []
            predict_start = time.perf_counter()
            for frame_index, frame, boxes, frame_crops in samples:
                teams = model.predict(frame_crops)
                for box, team_id in zip(boxes, teams):
                    x, y, w, h = box[2:6].astype(int)
                    color = (255, 150, 0) if team_id == 0 else (180, 0, 255)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, f'GT{int(box[1])}:C{team_id}', (x, y-3), 0, .4, color, 1)
                cv2.putText(frame, 'GT BOXES + SigLIP/UMAP/KMeans clusters; NOT detector output',
                            (30, 45), 0, 1, (0, 0, 255), 2)
                cv2.imwrite(str(output/f'{match}-{frame_index}.jpg'), frame)
                predictions.append(dict(source_frame_index=frame_index,
                                        gt_ids=boxes[:, 1].astype(int).tolist(), clusters=teams.tolist()))
            predict_seconds = time.perf_counter() - predict_start
            row.update(status='PASS', fit_crops=len(crops), predict_crops=sum(len(p['gt_ids']) for p in predictions),
                       fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                       predictions=predictions,
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
                       limitations=['GT supplies all boxes and identities; no detection/tracking tested',
                                    'Clusters are arbitrary, not semantic team IDs',
                                    'Goalkeepers included because MOT has no role labels',
                                    'No GT team labels, no classification accuracy claim'])
            del model, crops, samples
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
        except Exception as exc:
            row.update(status='FAIL', error_type=type(exc).__name__, error=str(exc))
        row['elapsed_seconds'] = time.perf_counter() - start_time
        results.append(row)
        write_json(ROOT/'benchmarks/team_features_real.json', results)
        print(json.dumps({k:row[k] for k in ('match_id', 'status', 'elapsed_seconds')}), flush=True)
    return 0 if all(row['status']=='PASS' for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
