# Model inventory and alternatives

Scope: local research only, per the user's clarification. Exact original checkpoint rights remain unresolved; this document evaluates lawful alternatives without silently substituting them into the original baseline.

| Model | Verified source / runtime | Availability / compatibility |
|---|---|---|
| Original football-player-detection.pt | Official pinned setup.sh Drive ID; upstream YOLO class mapping 0 ball, 1 goalkeeper, 2 player, 3 referee; imgsz 1280; .pt | Not downloaded; precise architecture/embedded labels/terms unverified. Notebook trains yolov8x; not proof of bytes |
| Original football-ball-detection.pt | Official setup.sh; YOLO .pt; ball only; 640 inference crops, training notebook 1280 | Not downloaded; exact checkpoint rights unresolved |
| Original football-pitch-detection.pt | Official setup.sh; YOLO pose .pt; upstream expects 32 keypoints; notebook trains at 640 | Not downloaded; runtime input size/embedded class labels unverified |
| SigLIP | google/siglip-base-patch16-224, pinned revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed; safetensors; 224x224; Apache-2.0 model card | Downloaded with hashes; local vision-model and processor load checked separately. Team clustering still untested on real video |

Original local YOLO generators use file paths and no API key. SigLIP normally fetches from HF on first load; adapter points it at a local directory. Full soccer offline inference remains NOT TESTED. Public Universe HTTP API examples require API keys; they were not called. No subscription, paid endpoint, training dataset or substitute checkpoint was purchased/downloaded.

## Alternative evaluated after original rights blocker

[Official RF-DETR pretrained model documentation](https://rfdetr.roboflow.com/latest/learn/pretrained/) and [official inference documentation](https://inference-models.roboflow.com/models/rfdetr-object-detection/) identify COCO-pretrained RF-DETR models with open access and no API key. Nano through Large detection are covered by Apache-2.0; the larger/other families have distinct terms and are not assumed permissive. This is a candidate with clearer published code/weight licensing.

Compatibility assessment: COCO person and sports-ball classes can provide generic detections, but do not distinguish goalkeeper, referee and player. COCO models do not provide the soccer pitch's 32 landmark ordering. RF-DETR's inference API/checkpoint format is not a drop-in ultralytics.YOLO replacement. It would need a separate adapter/class mapping and football-specific role and pitch models; small-ball accuracy would need real measurement. Replacing the original detector changes the baseline being evaluated. Therefore this candidate was researched but not installed or counted as a successful Roboflow Sports baseline. No compatible, fully cleared trio of football-specific player/ball/32-point pitch weights was established in this audit.

Next action for original baseline: obtain publisher model-card/release confirmation for the three exact Drive assets, preserve applicable notices and hashes, then run unchanged upstream before adapter acceptance. Alternative integration would be a separately labeled experiment after scope and model compatibility are resolved; it is not used to manufacture a Phase 01 PASS.
