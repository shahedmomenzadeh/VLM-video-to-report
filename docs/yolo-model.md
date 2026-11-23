# YOLO instrument detector

`model.pt` is the Ultralytics segmentation checkpoint used by
`src/vlm_report_framework/segment_videos.py` and
`src/vlm_report_framework/extract_instruments.py` to produce the instrument
detections used by the teacher and candidate pipelines.

## Checkpoint

| Field | Value |
|---|---|
| File | `yolo-model/model.pt` |
| Size | 55,862,298 bytes (53.3 MiB) |
| SHA256 | `04e9c1996d64becbdb97e5c048c0e4f483aeed3f0808811d2f0c3e1d37921fb2` |
| Task | Ultralytics segmentation (`SegmentationModel`) |
| Architecture | YOLO11 segmentation; checkpoint metadata references `yolo11l-seg.yaml` |
| Classes | 12: 10 instruments + `Cornea` + `Pupil` |
| License | AGPL-3.0 (embedded in checkpoint; https://ultralytics.com/license) |

Instrument classes: `Cannula`, `Cap-Cystotome`, `Cap-Forceps`, `Forceps`,
`I-A-Handpiece`, `Lens-Injector`, `Phaco-Handpiece`, `Primary-Knife`,
`Second-Instrument`, `Secondary-Knife`. The tissue classes `Cornea` and `Pupil`
are excluded from the instrument proposals.

## Download

The checkpoint is hosted in the Hugging Face dataset:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="shahedm2001/cataract-video-to-report",
    filename="yolo-model/model.pt",
    repo_type="dataset",
)
```

Place it at `yolo-model/model.pt` in the repository root before running the
segmentation or instrument-extraction stages.

## License

The checkpoint embeds the Ultralytics AGPL-3.0 license. Review those terms
before redistributing the weights or using them in a commercial product.
