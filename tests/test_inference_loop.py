"""Orkestratör döngüsü testleri (model yüklemeden; Pipeline sahte, frames() GERÇEK).

- Tek karede tespit/takip/pose istisnası videonun geri kalanını öldürmemeli.
- Süre bütçesi model yüklemeyi de saymalı.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2  # noqa: E402

import src.predict as predict  # noqa: E402
import roadguard.pipeline.pipeline as pipeline_mod  # noqa: E402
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
    state = {"processed": [], "attempts": 0, "fail": {}, "on_init": None}

    def _init(self, cfg):
        self.detector = SimpleNamespace(last_aux=[])
        self.acc = SimpleNamespace(tracks={})
        self.speed = SimpleNamespace(fps=None)
        self.fps = None
        self.frame_idx = 0
        if state["on_init"]:
            state["on_init"]()  # model yükleme süresi simülasyonu

    def _process_frame(self, frame, frame_idx=None):
        state["attempts"] += 1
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


def test_consecutive_failures_stop_the_stream(tmp_path, fake_pipeline, monkeypatch):
    """Sistematik hata (ardışık N kare) akışı keser; bütçe dışı sonsuz deneme olmaz."""
    monkeypatch.setattr(pipeline_mod, "MAX_CONSECUTIVE_FRAME_FAILURES", 3)
    video = _write_video(tmp_path / "video.avi")
    # 0 başarılı, 1-5 hepsi başarısız → 3. ardışık hatada (kare 3) kesilir
    fake_pipeline["fail"] = {i: "tespit" for i in range(1, N_FRAMES)}
    doc = predict.run_inference(video, str(tmp_path))
    assert fake_pipeline["processed"] == [0]
    assert fake_pipeline["attempts"] == 4
    assert validate_results(doc) == []
    assert [d["etiket"] for d in doc["tespitler"]] == ["bilgisayar"]  # kare 0 sonucu korunur


def test_runtime_budget_counts_model_loading(tmp_path, fake_pipeline, monkeypatch):
    """Model yükleme bütçeyi tüketirse döngü ilk karede kesilmeli (yükleme sayılıyor)."""
    video = _write_video(tmp_path / "video.avi")
    clock = {"t": 1000.0}
    monkeypatch.setattr(predict, "time", SimpleNamespace(time=lambda: clock["t"]))

    def _slow_load():
        clock["t"] += predict.RUNTIME_BUDGET_S + 1.0

    fake_pipeline["on_init"] = _slow_load
    doc = predict.run_inference(video, str(tmp_path))
    # bütçe kontrolü ilk kare üretildikten sonra koşar → en fazla 1 kare, birikim yok
    assert fake_pipeline["processed"] == [0]
    assert doc["tespitler"] == []
    assert validate_results(doc) == []


def test_runtime_budget_honours_process_start(tmp_path, fake_pipeline):
    """main.py'nin verdiği süreç-başlangıç zamanı bütçeye dahil edilir."""
    import time

    video = _write_video(tmp_path / "video.avi")
    start = time.time() - predict.RUNTIME_BUDGET_S - 1.0
    doc = predict.run_inference(video, str(tmp_path), start_time=start)
    assert fake_pipeline["processed"] == [0]
    assert doc["tespitler"] == []
    assert validate_results(doc) == []


def test_main_passes_process_start_to_inference(tmp_path, monkeypatch):
    import main

    video = _write_video(tmp_path / "video.avi")
    seen = {}

    def _fake_run(path, weights, start_time=None):
        seen["start_time"] = start_time
        return {"video_id": "video.avi",
                "arac_bilgisi": {"tip": None, "plaka": "tespit edilemedi", "renk": None,
                                 "confidence_score": 0.0},
                "tespitler": []}

    monkeypatch.setattr(main, "INPUT_PATH", video)
    monkeypatch.setattr(main, "OUTPUT_PATH", str(tmp_path / "out" / "results.json"))
    monkeypatch.setattr(predict, "run_inference", _fake_run)
    assert main.main() == 0
    assert seen["start_time"] == main.PROCESS_START_T


def test_accumulate_errors_are_logged_as_warning(tmp_path, fake_pipeline, monkeypatch, caplog):
    """_accumulate'deki sistematik hata DEBUG'da yutulmamalı (WARNING görünür)."""
    import logging

    video = _write_video(tmp_path / "video.avi")

    def _boom(_t):
        raise KeyError("enjekte birikim hatası")

    monkeypatch.setattr(predict, "round_time", _boom)
    with caplog.at_level(logging.WARNING, logger="teknofestv3.predict"):
        doc = predict.run_inference(video, str(tmp_path))
    assert validate_results(doc) == []
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("birikime yazılamadı, atlandı" in m for m in msgs) == 5  # ilk 5 kare izli
    assert any(f"{N_FRAMES} kare birikime yazılamadı" in m for m in msgs)  # özet
