"""Orkestratör döngüsü testleri (model yüklemeden; Pipeline sahte, frames() GERÇEK).

- Tek karede tespit/takip/pose istisnası videonun geri kalanını öldürmemeli.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2  # noqa: E402

import src.predict as predict  # noqa: E402
from roadguard.pipeline.pipeline import Pipeline  # noqa: E402
from roadguard.schema import AnnotationFrame, BBox  # noqa: E402
from src.d2_labels import validate_results  # noqa: E402
from src.utils import write_results  # noqa: E402

FPS = 10.0
N_FRAMES = 6


def _write_video(path, n=N_FRAMES, fps=FPS) -> str:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 32))
    for i in range(n):
        vw.write(np.full((32, 32, 3), i * 20, dtype=np.uint8))
    vw.release()
    return str(path)


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Pipeline'ın model yükleyen __init__/process_frame'ini sahtesiyle değiştirir.

    Sahte process_frame, gerçeği gibi önce Stage-1 dedektörü çağırır; `fail` sözlüğündeki
    karede verilen aşamada (tespit/takip/pose) istisna fırlatır.
    """
    for k in ("ROADGUARD_PROFILE", "AI_MODE", "ROADGUARD_DEVICE"):
        monkeypatch.delenv(k, raising=False)
    state = {"processed": [], "fail": {}}

    def _init(self, cfg):
        self.detector = SimpleNamespace(last_aux=[])
        self.acc = SimpleNamespace(tracks={})
        self.speed = SimpleNamespace(fps=None)
        self.fps = None
        self.frame_idx = 0

    def _process_frame(self, frame, frame_idx=None):
        stage = state["fail"].get(frame_idx)
        if stage:
            raise RuntimeError(f"enjekte {stage} hatası (kare {frame_idx})")
        # tepe güven son karede olsun → çıktı zamanı hatadan SONRAKİ kareleri kanıtlar
        conf = 0.3 + 0.1 * frame_idx
        self.detector.last_aux = [BBox(x1=0, y1=0, x2=10, y2=10, conf=conf, cls="laptop")]
        state["processed"].append(frame_idx)
        return AnnotationFrame(frame_id=frame_idx), []

    monkeypatch.setattr(Pipeline, "__init__", _init)
    monkeypatch.setattr(Pipeline, "process_frame", _process_frame)
    monkeypatch.setattr(Pipeline, "close", lambda self: None)
    return state


@pytest.mark.parametrize("stage", ["tespit", "takip", "pose"])
def test_single_frame_exception_does_not_end_video(tmp_path, fake_pipeline, stage):
    video = _write_video(tmp_path / "video.avi")
    fake_pipeline["fail"] = {2: stage}

    doc = predict.run_inference(video, str(tmp_path))

    # hatalı kare (2) atlandı, sonraki kareler (3,4,5) işlendi
    assert fake_pipeline["processed"] == [0, 1, 3, 4, 5]
    assert validate_results(doc) == []
    objs = [d for d in doc["tespitler"] if d["kategori"] == "nesneler"]
    assert objs and objs[0]["etiket"] == "bilgisayar"
    assert objs[0]["zaman_saniye"] == pytest.approx((N_FRAMES - 1) / FPS)
    out = tmp_path / "out" / "results.json"
    assert write_results(doc, str(out)) == []
    assert out.exists()


def test_every_frame_failing_still_yields_valid_results(tmp_path, fake_pipeline):
    video = _write_video(tmp_path / "video.avi")
    fake_pipeline["fail"] = {i: "tespit" for i in range(N_FRAMES)}
    doc = predict.run_inference(video, str(tmp_path))
    assert fake_pipeline["processed"] == []
    assert validate_results(doc) == []
    assert doc["tespitler"] == []

