"""src/predict.py::_build_results birim testleri (model/video yüklemeden).

Sahte veh / behavior_spans / object_spans / person_roles birikimleriyle D-2 çıktısının
kurulumunu sınar: şema geçerliliği, ana-araç (main_tid) filtresi, sürücünün yolcu
sayılmaması, MIN_PASSENGER_FRAMES eşiği ve koltuk başına tek yolcu kaydı.
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.d2_labels import validate_results  # noqa: E402
from src.predict import MIN_PASSENGER_FRAMES, _build_results  # noqa: E402
from src.vehicle_attrs import VehicleTypeClassifier  # noqa: E402

MAIN = 1
OTHER = 2


def _veh_rec(frames, area_max, plate=None):
    return {
        "frames": frames, "conf_sum": 0.8 * frames, "class_votes": Counter({"car": 100.0}),
        "area_max": area_max, "top_crops": [], "plate_value": plate, "plate_conf": 0.9,
        "plate_partial": None, "last_bbox": None,
    }


def _person(vid, driver=0, passenger=0, seat=None, times=()):
    seats = Counter({seat: passenger}) if seat and passenger else Counter()
    return {"driver": driver, "passenger": passenger, "vid": vid,
            "seats": seats, "times": [(t, 0.5) for t in times]}


def _frames(start, n, step=0.1):
    return [round(start + i * step, 2) for i in range(n)]


def _clf(tmp_path):
    # vehicle_type.pt yok → model=None, stok sınıf heuristiği (ağır backend yüklenmez)
    return VehicleTypeClassifier(str(tmp_path))


def _passengers(doc):
    return [d for d in doc["tespitler"] if d["kategori"] == "yolcular"]


def test_empty_inputs_valid_without_type_clf():
    # Araç yokken type_clf hiç kullanılmamalı (None ile çökmemeli)
    doc = _build_results("v.mp4", {}, {}, {}, {}, None)
    assert validate_results(doc) == []
    assert doc["arac_bilgisi"]["plaka"] == "tespit edilemedi"
    assert doc["tespitler"] == []


def test_output_valid_and_main_tid_filter(tmp_path):
    veh = {MAIN: _veh_rec(100, 5000.0, plate="34TC8532"), OTHER: _veh_rec(10, 9000.0)}
    behavior_spans = {
        (MAIN, "sofor_eylemi", "telefonla_konusma"): [(1.0, 0.7), (1.1, 0.8)],
        (OTHER, "sofor_eylemi", "sigara_icme"): [(2.0, 0.9)],
    }
    doc = _build_results("v.mp4", veh, behavior_spans, {}, {}, _clf(tmp_path))
    assert validate_results(doc) == []
    assert doc["arac_bilgisi"]["plaka"] == "34TC8532"
    etiketler = [d["etiket"] for d in doc["tespitler"]]
    assert etiketler == ["telefonla_konusma"]  # OTHER'ın davranışı sızmamalı
    assert doc["tespitler"][0]["zaman_saniye"] == 1.1


def test_driver_pid_not_counted_as_passenger(tmp_path):
    veh = {MAIN: _veh_rec(100, 5000.0)}
    # driver_lock tek kişiyi çoğunlukla passenger etiketlese de en çok kare gören = sürücü
    persons = {7: _person(MAIN, driver=5, passenger=40, seat="on_koltuk", times=_frames(0.0, 40))}
    doc = _build_results("v.mp4", veh, {}, {}, persons, _clf(tmp_path))
    assert validate_results(doc) == []
    assert _passengers(doc) == []


def test_min_passenger_frames_threshold(tmp_path):
    veh = {MAIN: _veh_rec(100, 5000.0)}
    n = MIN_PASSENGER_FRAMES
    persons = {
        1: _person(MAIN, driver=80),
        2: _person(MAIN, passenger=n - 1, seat="arka_koltuk_1", times=_frames(1.0, n - 1)),
        3: _person(MAIN, passenger=n, seat="arka_koltuk_2", times=_frames(5.0, n)),
        4: _person(OTHER, passenger=30, seat="on_koltuk", times=_frames(9.0, 30)),
    }
    doc = _build_results("v.mp4", veh, {}, {}, persons, _clf(tmp_path))
    assert validate_results(doc) == []
    assert [d["etiket"] for d in _passengers(doc)] == ["arka_koltuk_2"]


def test_one_record_per_seat_on_track_id_switch(tmp_path):
    # Aynı yolcunun track ID'si değişince iki pid oluşabilir (sentetik senaryo; STATE.md'deki
    # video_2 'on_koltuk×2' sürücü-FP'siydi, P2'de giderildi). Koltuk başına tek kayıt
    # beklenir, en çok kare gören epizodun tepesiyle.
    veh = {MAIN: _veh_rec(200, 5000.0)}
    persons = {
        1: _person(MAIN, driver=150),
        2: _person(MAIN, passenger=12, seat="on_koltuk", times=_frames(1.0, 12)),
        3: _person(MAIN, passenger=30, seat="on_koltuk", times=_frames(10.0, 30)),
    }
    doc = _build_results("v.mp4", veh, {}, {}, persons, _clf(tmp_path))
    assert validate_results(doc) == []
    pax = _passengers(doc)
    assert [d["etiket"] for d in pax] == ["on_koltuk"]
    assert 10.0 <= pax[0]["zaman_saniye"] <= 12.9  # 30 karelik epizottan
