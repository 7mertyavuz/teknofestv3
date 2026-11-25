"""nesneler/bilgisayar eşleme zinciri (model yüklemeden; ultralytics sahte).

COCO 'laptop' → dedektör last_aux → src.predict OBJECT_CLASS_TO_D2 → 'bilgisayar'.
Yalnız eşleme/süzgeç mantığını sınar; gerçek tespit kalitesi ÖLÇÜLMEZ.
"""

import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from roadguard.config import load_config  # noqa: E402
from roadguard.pipeline.pipeline import _DRIVER_FIELDS  # noqa: E402
from src.d2_labels import NESNELER, OBJECT_CLASS_TO_D2, to_ascii_lower  # noqa: E402

# yolo26l.pt (COCO-80) sınıf adlarından ilgili alt küme
_NAMES = {0: "person", 2: "car", 63: "laptop", 67: "cell phone", 62: "tv"}


class _T:
    def __init__(self, v):
        self._v = v

    def item(self):
        return self._v


class _XY:
    def __init__(self, xyxy):
        self._xyxy = xyxy

    def tolist(self):
        return self._xyxy


class _Box:
    def __init__(self, cls_idx, xyxy, conf, tid=None):
        self.cls = _T(cls_idx)
        self.conf = _T(conf)
        self.xyxy = [_XY(xyxy)]
        self.id = _T(tid) if tid is not None else None


class _FakeYOLO:
    boxes: list = []

    def __init__(self, path):
        self.names = _NAMES

    def track(self, frame, **kw):
        return [types.SimpleNamespace(names=_NAMES, boxes=list(_FakeYOLO.boxes))]


def _detector(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    for k in ("ROADGUARD_PROFILE", "AI_MODE", "ROADGUARD_DEVICE"):
        monkeypatch.delenv(k, raising=False)
    from roadguard.detection.yolo import YOLO26Detector

    cfg = load_config()
    cfg.data.setdefault("runtime", {})["device"] = "cpu"  # torch CUDA probe'u atla
    return YOLO26Detector(cfg)


def test_default_config_keeps_laptop_detection(monkeypatch):
    det = _detector(monkeypatch)
    _FakeYOLO.boxes = [
        _Box(2, [100, 100, 400, 300], 0.8, tid=1),   # araç
        _Box(63, [150, 150, 220, 200], 0.6),          # laptop (kabin içinde)
        _Box(62, [0, 0, 20, 20], 0.9),                # tv → hiçbir kanala girmez
    ]
    dets = det.detect(np.zeros((480, 640, 3), dtype=np.uint8))
    assert [d.bbox.cls for d in dets] == ["car"]  # laptop araç sayılmaz
    aux_cls = [a.cls for a in det.last_aux]
    assert aux_cls == ["laptop"]
    # predict._accumulate ile aynı eşleme yolu
    d2 = [OBJECT_CLASS_TO_D2.get(to_ascii_lower(c)) for c in aux_cls]
    assert d2 == ["bilgisayar"]
    assert "bilgisayar" in NESNELER


def test_laptop_not_fused_into_driver_state():
    # pipeline aux füzyonu yalnız _DRIVER_FIELDS'i sürücü bayrağına OR'lar
    assert "laptop" not in _DRIVER_FIELDS
    assert {"phone", "smoking"} <= _DRIVER_FIELDS
