# ptx3 uygulama raporu — Aşama 3a / FD / 3b hattı

Tarih: 25 Kasım 2026
Kapsam: `source-code/ptx-pipeline` kodu ve taslak ayarları. Dayanak: `proje-uc-tan-uca-calisma-protokolu.md`,
`baseline_correction.md` ve stage2 referans kodu (`ref-source-code/sharpness-matters`, dal `stage2-corrected`).

## 1. Durum özeti

- Hat kodu yazıldı. `uv run pytest -q` → **206 passed**. Bunların 7'si yereldeki SIIM, PTX-498 ve CheXlocalize
  verisiyle koşan `real_data` testleridir (`uv run pytest -q -m real_data` → 7 passed).
- **Yapılmayanlar:** eğitim, ImageNet ağırlık indirme, E1–E5 çıkarımı ve gerçek XAI koşusu. Bütün testler rastgele
  başlatılmış modellerle (`pretrained=False`, `tests/conftest.py` zorlar) ve sentetik veriyle koşar.
- `runs/`, `outputs/` ve `logs/` hiç oluşturulmadı. Stage2 deposuna yazılmadı.

## 2. Ortam ve stage2

- Stage2 klonu `e1a5914` → `bda734d` ileri sarıldı (`git merge --ff-only`). Yereldeki commit-dışı MONOCHROME1
  değişikliği (`vin_dataset.py`) git stash'te duruyor; aynı düzeltme remote'ta `5cbbf61` olarak var.
- Python 3.8.20, `uv`. Kilit dosyası stage2 `uv.lock` tercih edilerek çözüldü; kurulu paket sürümleri stage2
  `.venv` ile birebir aynı (`uv pip list` karşılaştırması).
- Stage2 **editable** yol bağımlılığıdır (`[tool.uv.sources]`). Editable zorunlu: `frozen.manifest_dir()` manifestleri
  kaynak ağacına göre çözer.

## 3. Yazılanlar

| Bölüm | Dosyalar | İçerik |
|---|---|---|
| Ayarlar | `configs/common.yaml`, `configs/candidates/D01–D10.yaml`, `configs/fd_seeds.yaml`, `configs/xai.yaml` | Hepsi `status: draft`. `common.yaml` plandaki blokla bayt bayt aynı. `xai.yaml`'da OOF pilotundan sonra doldurulacak alanlar `null`. |
| Config / kilit | `config.py`, `lock.py` | Şema doğrulama (bilinmeyen/eksik/null alan → hata), `compose_recipe`, `recipe_sha256`, stage2'nin `<dosya>.sha256` konvansiyonuyla kilit ve write-once JSON. |
| Veri | `transforms.py`, `data.py` | Fotometrik augmentation; eval dönüşümü stage2 `eval_transform` ile piksel-eşit. Kohortlar stage2 `evaluate_kfold` mod tablosunun birebir karşılığı. |
| Model | `model/heads.py`, `mixstyle.py`, `ema.py`, `losses.py`, `classifier.py`, `train/schedule.py` | Draelos başı (konv ile FC arasında aktivasyon/havuzlama yok), MixStyle, EMA, ağırlıklı BCE/focal kayıp, epoch-bazlı cosine çizelge, `PTXClassifier`. |
| Eğitim / seçim / tahmin | `train/cv.py`, `train/fd.py`, `select.py`, `predict.py`, `provenance.py` | CV stage2 `train_with_kfold` üstünden; 1. tur seçim ve D11–D13 açılış kuralları; `fd_plan`; FD eğitimi; tek-model tahmin ve E1 exposure log. |
| XAI | `xai/targets.py`, `cams.py`, `geometry.py`, `localization.py`, `faithfulness.py`, `sanity.py`, `baselines.py`, `run_oof.py`, `run_final.py` | G0, HiResCAM, LayerCAM (+ füzyon), geometri, lokalizasyon, sadakat (ROAD, deletion/insertion), sanity, OOF pilotu, final XAI. |
| Rapor | `report/seeds.py`, `report/plans.py` | Üç-seed betimsel özeti (p üretmez); stage2 `analysis.py` şemasında plan üretimi. |
| CLI / belge | `cli.py`, `README.md` | `ptx3` komutları; çalıştırma sırası ve ayrı yetki gerektiren adımlar (`[AYRI YETKİ]`). |

Kod alt ajanlara dalgalar hâlinde yazdırıldı: ModelCore, ConfigData, TrainSelect, XaiCore, Runners. Ardından iki
bağımsız salt-okuma incelemesi yapıldı (Review, Review2).

## 4. İncelemelerde bulunan ve düzeltilen hatalar

### 4.1 Birinci inceleme (model, veri, seçim, tahmin, XAI çekirdeği)

| Önem | Bulgu | Düzeltme |
|---|---|---|
| Blocker | EMA'lı modelin dışa aktarılan ağı gradyansızdı; D03/D05/D07/D11/D13'te bütün gradyan-tabanlı XAI çöküyordu. | `export_inference_net` kopyada gradyanı açar. EMA export'unda HiResCAM kimliğini doğrulayan test eklendi. |
| Major | XAI yardımcıları GPU/MPS'te cihaz uyuşmazlığıyla çöküyordu. | `faithfulness.py` ve `targets.py` girişi ve maskeyi ağın cihazına taşır. |
| Major | D13, D10'un batch/precision sapmalarını düşürüyordu (protokol §8.4.4). | D13, D10'un kayıtlı `deviations`'ını taşır; test eklendi. |
| Major | `ema.buffers: recompute` FD koşusunda hiç uygulanmıyordu. | BN istatistikleri `on_train_end`'de yeniden hesaplanır; test eklendi. |
| Minor | Gradyan biriktirmede EMA her mikro-batch'te güncelleniyordu. | Optimizer adımı başına bir güncelleme; FD adım/epoch hesabı optimizer adımı sayar; test eklendi. |
| Minor | Seçim, koşuların aynı kilitli config'le eğitildiğini denetlemiyordu. | `run_meta.json` kilitli olmalı; bütün koşular aynı kilitli `common.yaml`'ı paylaşmalı; açılan D11–D13 üretilen config'le eğitilmiş olmalı; test eklendi. |
| Minor | `cv.target_sensitivity` sessizce yok sayılıyordu (τ stage2 config'inden gelir). | Değer stage2'nin 0,95'inden farklıysa CV çalışmaz. |
| Minor | Holdout tahmini train/holdout örtüşme denetimini atlayabiliyordu. | Holdout'u stage2'den kurmak CV kaydı ister; test eklendi. |
| Minor | Yinelenen-tarif denetimi hiç tetiklenemiyordu. | Hash `candidate_id` ve `order_rank` hariç hesaplanır. |
| Minor | Bir çizelge testi fonksiyonu kendisiyle karşılaştırıyordu. | Test silindi. |

### 4.2 İkinci inceleme (runner'lar, rapor, CLI)

Doğrulanan: stage2 `analysis lock` + `run`, bizim kodun ürettiği planı gerçek sütun şemalarındaki sentetik dosyalar
üzerinde uçtan uca çalıştırdı; 11 ailenin tamamı hesaplandı.

| Önem | Bulgu | Düzeltme |
|---|---|---|
| Blocker | Analiz planı ancak tahmin ve XAI çıktıları oluştuktan sonra kurulabiliyordu; bu ön-kaydı geçersiz kılar. | Plan yalnız adlandırma kurallarından, kilitli `fd_plan.json` ve kilitli `xai.yaml`'dan kurulur; çıktı dizinlerinden hiçbir şey okunmaz. `--cam-threshold` kaldırıldı. |
| Major | Bir seed HiResCAM kimlik denetiminden kalırsa sınıflandırma dahil bütün analiz duruyordu. | HiResCAM-vs-G0 karşılaştırmaları ayrı plan dosyasında (`*_h.json`); başarısızlık yalnız o planı durdurur. |
| Major | `xai oof` ve `xai final` CUDA'da girişi CPU'da bırakıp çöküyordu. | Her batch ağın cihazına taşınır; iki komuta `--device` eklendi. |
| Major | Final XAI ve tahmin çıktıları sessizce üzerine yazılabiliyordu. | Write-once; her CSV'nin yanında `.sha256`. Reddetme testleri eklendi. |
| Minor | `report seeds --label-column label_any` geçerli dosyaları reddediyordu; satır sırası farkı da hata veriyordu. | Etiket denetimi `image_id` birleştirmesinden sonra, kayıtlı etiket sütununda yapılır. |
| Minor | `--no-faithfulness` sonrası boş sadakat sütunları fark edilmiyordu. | `summary.json` `faithfulness: true/false` kaydeder. |
| Minor | "Kendi fold'u" testi yanlış fold modelini yakalayamıyordu. | Test her satırın olasılığını o fold'un OOF olasılığıyla karşılaştırır. |
| Minor | Test boşlukları. | Stage2 `run_plan` uçtan uca testi ve kimliğin geçtiği, sadakatin açık olduğu `run_final` testi eklendi. |

### 4.3 Ana ajanın ek düzeltmeleri

- **OOF XAI ölçek sorunu:** ilk sürüm bütün haritaları bellekte tutuyordu (gerçek ölçekte ~88 GB) ve ortalama-maske
  baseline'ını her görüntü için ~1.700 maske üzerinden yeniden hesaplıyordu. Şimdi haritalar görüntü başına ayrı dosyaya
  yazılır, baseline fold başına bir kez hesaplanır. Bir fold'un ortalama maskesi o fold'un maskelerini kullanmaz.
- **Maske belleği:** stage2'nin maskeli SIIM loader'ı yüklediği her görüntünün 1024² maskesini çözer; geliştirme
  kümesinin tamamı için ~9,6 GB. OOF ve final XAI artık yalnız fold manifestinin pozitif görüntülerini yükler. Gerçek
  veride doğrulandı: 2.141 görüntü, manifestin pozitifleriyle birebir aynı, 1,5 GB bellek, ~4 s. `real_data` testi var.
- **MPS:** `hirescam_identity` içindeki `torch.autocast` MPS'te desteklenmiyordu; yalnız cuda/cpu'da açılır. MPS'te
  kimlik denetimi `True` döndü.
- **README:** stage2 `analysis run` için zorunlu `--out-dir` eklendi.

## 5. Açık kararlar (ekip / kullanıcı)

1. **TASLAK değerler.** `common.yaml`, `fd_seeds.yaml` ve `xai.yaml` taslaktır. Ekip `status: approved` yapmadan
   kilitlenemez ve çalıştırılamaz (protokol §13.1).
2. **D10 sapması.** `D10.yaml` `deviations: []` içerir. Protokol D10'un zorunlu batch/precision sapması için sayı
   vermez; değer fold başına bellek/süre ölçümünden sonra yazılmalıdır (§13.4.4 madde 23).
3. **Run-id adlandırması.** Tahmin run id'leri `fd_{winner}_seed{seed}` biçiminde olmalı; aksi hâlde analiz planı
   dosyaları bulamaz. `--run-id-template` ile değiştirilebilir.
4. **Commit.** Kod commit edilmedi. Dış `ap_articles` deposunda henüz commit yok; commit olana kadar koşu kayıtları
   `pipeline_commit=None` ve dirty gösterir. Stage2 de izlenmeyen `.DS_Store` yüzünden dirty görünür.
5. **Plandan devralınan açık noktalar:**
   - C'nin geometrik augmentation'ı stage2 `train_transform` ile aynı tutuldu (protokol §13.4.2 madde 21 ekip onayına
     bırakır).
   - K4(a) (`head.type: gap`) kodda desteklenir ama aday config'i yazılmadı (protokol K4 karar bekliyor).
   - Doğrulayıcı hedef (tek artefakt ↔ üç seed ortalaması) açık; kod ikisini de üretir, seçim yapmaz.

## 6. Testlerin kapsamadığı yerler

- `predict_cohort`'un model + loader yolu gerçek 512 px DICOM verisiyle koşturulmadı (çıkarım yetkisi yok). Uçtan uca
  analiz testi tahmin dosyalarını `predict`'in dosya yazıcısıyla, sentetik olasılıklarla üretir.
- VinDr kohortları (E2, E2-wide, E5'in VinDr kısmı): görüntüler diskte yok; testler yalnız stage2'nin hatayı
  yükselttiğini doğrular.
- Gerçek ölçekte süre ve bellek (CV, FD, OOF XAI, final XAI) ölçülmedi.
- Önceden eğitilmiş ağırlıklarla davranış (`pretrained=True`, çözülen `pretrained_tag`) test edilmedi; testler ağ
  kullanmaz.

## 7. Sonraki adım (ayrı yetki gerekir)

Sıra `README.md` §2'dedir: `ptx3 init-exposure-log` → ayar onayı + `ptx3 lock common` → D01–D10 için `ptx3 cv`.
CV ağırlık indirir ve eğitir; yetki olmadan başlatılmaz.
