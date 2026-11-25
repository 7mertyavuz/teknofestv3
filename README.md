# teknofestv3 — TEKNOFEST 2026 · 5G & Yapay Zekâ ile Akıllı Yol Güvenliği (FTR)

[![CI](https://github.com/7mertyavuz/teknofestv3/actions/workflows/ci.yml/badge.svg)](https://github.com/7mertyavuz/teknofestv3/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#yerel-geliştirme--test)

Yol kenarı kamera videosundan **tek geçişte** araç bilgisi (tip/plaka/renk) ve yol
güvenliği tespitleri (sürücü eylemleri, kabin nesneleri, yolcular) üretip
**D-2 şemasına birebir uyumlu** `results.json` yazan, **Tesla T4** için Dockerize
çıkarım paketi.

```
/app/data/input/video.mp4  ──►  main.py  ──►  /app/data/output/results.json
```

![Mimari şeması](docs/figures/mimari.png)

## Mimari (kuşbakışı)

```
video.mp4
  │  cv2 kare akışı (fps-bağımsız)
  ▼
[Stage-1] YOLO26 araç + kişi tespiti + ByteTrack takip ─┐
  │  alan-ağırlıklı sınıf oyu, min-track kapısı          │ driver_lock
  ▼                                                       ▼ (sürücü/yolcu)
[Stage-2a] Sürücü durumu (YOLO26-pose hibrit + custom_smoking)
           16/8 zaman-oylaması → sigara/telefon/slalom (kemer: kapalı, aşağıya bkz.)
[Stage-2b] Plaka: custom_license_plate (mAP50 0.983) sıkı kırpma
           → fast-plate-ocr / EasyOCR + TR-normalizasyon + ağırlıklı oy konsensüsü
[Attrs]    Araç tipi (7-sınıf model/heuristik) + renk (HSV baskın-renk)
  │
  ▼  ID-merkezli birikim → ana araç + zaman damgalı olay epizotları
D-2 results.json  (şema doğrulayıcıdan geçer)
```

Detaylar: `src/predict.py` (orkestratör), `src/d2_labels.py` (D-2 sözleşmesi + doğrulayıcı),
`src/vehicle_attrs.py` (tip/renk), `roadguard/` (tespit/takip/plaka/sürücü-durum primitifleri).

## Çıktı şekli (`results.json`)

D-2 §5.1 şemasına birebir. Örnek (alan adları ve tipler sabittir):

```json
{
  "video_id": "video.mp4",
  "arac_bilgisi": {
    "tip": "sedan",
    "plaka": "34TC8532",
    "renk": "siyah",
    "confidence_score": 0.94
  },
  "tespitler": [
    {"zaman_saniye": 14.5, "kategori": "sofor_eylemi", "etiket": "telefonla_konusma", "confidence_score": 0.89},
    {"zaman_saniye": 22.1, "kategori": "nesneler",     "etiket": "bilgisayar",         "confidence_score": 0.95},
    {"zaman_saniye": 45.8, "kategori": "yolcular",     "etiket": "on_koltuk",           "confidence_score": 0.91}
  ]
}
```

Plaka okunamazsa `"tespit edilemedi"`; net ayırt edilemeyen tip/renk uydurulmaz
(dürüst düşük-güven). Bu şekil `src/d2_labels.validate_results` ile CI'da doğrulanır.

## D-2 uyum

| Kural | Durum |
|---|---|
| `/app/data/input/video.mp4` oku → `/app/data/output/results.json` yaz | ✅ `main.py` (sabit yol) |
| Şema anahtarları birebir (`arac_bilgisi{tip,plaka,renk,confidence_score}`, `tespitler[{zaman_saniye,kategori,etiket,confidence_score}]`) | ✅ `d2_labels.validate_results` (CI testli) |
| Etiketler ASCII + küçük harf (Türkçe karakter yok) | ✅ beyaz-liste + `to_ascii_lower` |
| Plaka TR-regex (01-81) ya da `"tespit edilemedi"` | ✅ `normalize_plate` |
| `confidence_score ∈ [0,1]` float | ✅ `clamp_conf` |
| base `nvidia/cuda:12.1.0-base-ubuntu22.04`, GPU=cuda | ✅ `Dockerfile` |
| İmaj ≤8GB, çalışma ≤10dk, runtime internet YOK | ✅ torch cu121 + offline model-bake |
| §5.4: ortam/IP/hostname/env tespitiyle davranış değiştirme YOK | ⚠️ `main.py` yolları sabit; ancak `roadguard/config.py` `ROADGUARD_PROFILE`, `AI_MODE`, `ROADGUARD_DEVICE` env'leri tanımlıysa profili/AI modunu/cihazı değiştirir. Teslim imajı (`Dockerfile`) bunları tanımlamaz. |
| Bozuk/eksik video'da çökme yok | ✅ kare-başına (`Pipeline.frames`: hatalı kare loglanıp atlanır) + global try/except, fallback results.json |

## Çalıştırma (D-2 hakem akışı)

```bash
docker build -t teknofest/teknofestv3:latest .
docker run --rm --gpus all \
  -v /yol/video.mp4:/app/data/input/video.mp4 \
  -v /yol/cikti:/app/data/output \
  teknofest/teknofestv3:latest
```

## Yerel geliştirme / test

```bash
pip install -r requirements.txt   # + torch (cu121/cpu/mps)
pytest tests/                      # D-2 şema sözleşmesi testleri
# tek video:
python -c "from src.predict import run_inference; import json; print(json.dumps(run_inference('video_1.mp4','weights'),ensure_ascii=False,indent=2))"
```

## Modeller (`weights/`, YOLO26 tabanlı)

| Ağırlık | Görev | Held-out |
|---|---|---|
| `yolo26l.pt` | Stage-1 araç/kişi/nesne (stok COCO) | COCO mAP50 0.709 |
| `yolo26l-pose.pt` | Sürücü pose (kişi keypoint) | stok |
| `custom_license_plate.pt` | Plaka tespiti (sıkı kırpma) | mAP50 **0.983** |
| `custom_smoking.pt` | Sigara tespiti | mAP50 **0.856** |
| `custom_seatbelt.pt` | Emniyet kemeri | mAP50 **0.895** — **çıkarım hattına bağlı DEĞİL** |

> **Kemer:** `custom_seatbelt.pt` imaja kopyalanır ama hiçbir kod yolu onu yüklemez ve
> `models.driver_state.no_seatbelt.enabled: false` → bugünkü teslimde
> `emniyet_kemeri_ihlali` **üretilmez**.

Araç-tip (7-sınıf, `vehicle_type.pt`, held-out top1 **0.933**) eğitilip `weights/`'e
eklenir; **yoksa** sistem stok heuristiğe + dürüst düşük-güvene düşer (asla uydurma
değer üretmez). Buna karşılık **Stage-1 dedektör / pose ağırlığı** yoksa sistem sessizce
devam etmez: `weights/` yalnız `l`-varyantlarını içerdiğinden, `laptop` profilinin
beklediği `yolo26s*` ağırlıkları bulunamazsa yükleyici net bir `FileNotFoundError` ile
durur (offline D-2 imajında sessiz ağ-indirmesi yok). Ayrıntı: `config/README.md`.

### YOLO26 provenans

Dedektör/pose/cls omurgası **Ultralytics YOLO26** ailesidir; bu proje **ultralytics
8.4.66** (8.4.x sürüm hattı) ile sabitlenmiştir (`requirements.txt`). YOLO26, DFL'yi
kaldıran ve **NMS-free** (uçtan-uca tek-adım) çıkarım kafası getiren, `ProgLoss` +
`STAL` + `MuSGD` eğitim iyileştirmeleriyle **edge-öncelikli** hızı hedefleyen sürümdür
(Ultralytics, 8.4.x, 2025+). Referans: <https://docs.ultralytics.com/models/yolo26/>.
