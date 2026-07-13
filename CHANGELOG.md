# Changelog

Bu projedeki dikkate değer değişiklikler burada tutulur.
Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/) temellidir.

Not: proje henüz sürüm etiketlenmemiştir (git tag yok). Aşağıdaki kayıt
git geçmişinden dürüstçe türetilmiştir; TEKNOFEST 2026 FTR teslimi için
geliştirme sürümüdür.

## [Unreleased]

### Added
- v3 D-2 çıkarım paketi: video → `results.json` orkestratörü (`main.py`,
  `src/predict.py`, `src/d2_labels.py`) — D-2 §8 sabit yol sözleşmesi.
- Araç-tip YOLO26-cls entegrasyonu (7 D-2 sınıfı, held-out top1 0.933).
- Sürücü-eylem YOLO26-cls scaffolding'i (`train/driver_action_cls.py`).
- 540 sn süre-bütçe guard'ı (D-2 ≤10 dk garantisi; bütçe aşımında eldeki
  sonuçla geçerli `results.json` yazılır).
- FTR PDF render motoru (`docs/make_ftr_pdf.py`) + şekiller
  (`docs/figures/mimari.png`, `map_bar.png`) + teslim paketi.
- Dayanıklılık + saf-yardımcı test seti (`tests/`, 22 test): D-2 şema
  doğrulayıcı, plaka normalizasyonu, epizot/koltuk geometrisi, fallback
  roundtrip.
- CI: pytest + ruff iş akışı (push/PR; Python 3.10 + 3.13).
- `.editorconfig`, bu `CHANGELOG.md`, MIT `LICENSE`.

### Changed
- Yolcu mantığı: ana araçtaki birincil kişi = sürücü (rol-salınım
  `on_koltuk` yanlış-pozitifi elenir).
- Dedektör/pose yükleyicisi: yapılandırılan **ve** fallback ağırlığı diskte
  yoksa sessiz ağ-indirmesi yerine net `FileNotFoundError` fırlatır
  (offline D-2 imajında sessiz kırılma riski kapatıldı).
- FTR: FPS ölçümleri dürüstçe güncellendi (MPS ~7.5 FPS; detektör RTX 5070
  ~27 FPS); Türkçe metin insansı yeniden yazıldı (10 sayfa).
- İterasyon günlükleri `loglar/` → `docs/history/` altında toplandı.

### Fixed
- Docker imaj boyutu doğrulaması (3.63 GB ≤ 8 GB, offline model-bake).

### Notes
- `yolo26m` araç-tip alternatifi denendi (top1 0.9416) ancak 3 test aracında
  tutarsız çıktı → `s`-model (0.933, 3/3 tutarlı) korundu (revert).
