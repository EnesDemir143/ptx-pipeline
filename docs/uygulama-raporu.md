# ptx3 uygulama raporu — Aşama 3a / FD / 3b hattı

**Belgenin amacı:** `ptx-pipeline` kodunun neyi uyguladığını, incelemelerde bulunup
düzeltilen hataları, protokolde açık kalan yerleri, kod dışı ön koşulları ve karar
bekleyen maddeleri kaydetmek.

**Güncelleme amacı (3 Aralık 2026):** 3 Aralık 2026'da uygulanan inceleme
düzeltmelerinin kod durumunu kaydetmek: kohort denetimi (`cohort-audit`/
`verify-cohort-audit` ve `predict` ön denetimi), `oof_completion.json` zinciri, XAI
maliyet kaydı, `p_adjusted`/`correction_applied`, E3/E4 H koşulları, bootstrap ön
denetimi, eğitim tahmin tanısı, rastgele-sıra ROAD serisi ve
`ptx3.report.publication.publish_run`. Açık kararlar (A3, A4, A6, A8–A12) ve M §17
dosya adı düzeni kapatılmaz; kod gerçek veriyle uçtan uca koşulmadığı için hiçbir
madde "doğrulandı" diye yazılmaz. Değişiklik öncesi kopya:
`uygulama-raporu-yedek2-2026-12-03.md`.

**Güncel durum:** B/Aşama-3 E5'i değerlendirmez; E5 yalnız A/stage-1 tarihsel kaydındadır. E2 18.000
görüntülük `vindr_wide` kohortudur ve resmî-test görünümü aynı tahminlerin `split == "test"` süzgecidir.
FD checkpoint kimliği, CV kaydı/fold bağı ve hash zinciri, sınıflandırma collate'i ve LayerCAM L adayı
denetimleri belgede kayıtlıdır. 30 Kasım değişiklikleriyle E1–E4 tahmini kilitli analiz planlarını ve
kilitli `configs/xai.yaml`'ı ister; her tahmin kohortuna ait write-once
`<kohort>_prediction_record_<run_id>_<img_size>.json` ve kilitli
`metrics.json` bırakır. 3 Aralık 2026'da kohort denetimi, OOF tamamlanma kaydı, XAI
maliyet kaydı, `p_adjusted`/`correction_applied`, E3/E4 H koşulları, bootstrap ön
denetimi, eğitim tanısı, rastgele-sıra ROAD serisi ve yayın modülü kod okumasıyla
eklendi (§4.8); hiçbiri test/çalışma ile doğrulanmadı. VinDr DICOM'ları bu makinede mevcuttur; eksik olan dondurulmuş
`vindr_wide.csv` manifestidir. Tarihsel `206 passed` kaydı stage2 `bda734d` ağacına aittir. Bu belge
güncel ağacın test, build, eğitim veya çıkarım sonucunu bildirmez; güncel ağacın doğrulaması bu raporun
kapsamı dışındadır.

**3 Aralık 2026 durumu:** Kod okumasıyla A1/A2 (kapı ailelerinin plan ön-kaydı), A5, A7, B1, B4
ve #9 (`cost_total` = gözlenen eğitim görüntüsü × 3 × F_fwd) için yapılar bulundu (§4.7);
3 Aralık'ta kohort denetimi, `oof_completion.json`, XAI maliyet kaydı,
`p_adjusted`/`correction_applied`, E3/E4 H koşulları, bootstrap ön denetimi, eğitim
tahmin tanısı, rastgele-sıra ROAD serisi ve yayın modülü kod okumasıyla eklendi (§4.8).
Hiçbirinin test/çalışma sonucu bu raporda bildirilmez. **XAI entegrasyonu tamamlandı diye iddia
edilmez:** final runner'ın protokole uygunluğu ayrıca doğrulanmaktadır ve kod ağacı
(çalışma ağacı) commit edilmemiş değişiklikler içerir. Kalibrasyon (Brier ötesi), `predict`
çıkarım süre-belleği, S kapısı, kapı marjları ve M §17 dosya adı düzeni açıktır.

Tarih: 3 Aralık 2026 (ilk sürüm 25 Kasım 2026)
Kapsam: `ptx-pipeline` kodu ve taslak ayarları. Dayanak: `proje-uc-tan-uca-calisma-protokolu.md`,
`baseline_correction.md` ve stage2 referans kodu (`sharpness-matters-stage2`, dal `stage2-corrected`).

## 1. Durum özeti

- Hat kodu yazıldı; 26 Kasım 2026 bütünlük değişiklikleri (§4.4), 29 Kasım 2026
  değişiklikleri (§4.5) ve 30 Kasım 2026 kilit/değerlendirme zinciri (§4.6) bu
  sürümün kapsamındadır. 25 Kasım 2026'da,
  **stage2 `bda734d` ağacındayken** alınan kayıt (sonraki `7a38e80` E5 kaldırma ve 26 Kasım değişikliklerinden
  önce):
  `uv run pytest -q` → **206 passed**, bunların 7'si yereldeki SIIM, PTX-498 ve
  CheXlocalize verisiyle koşan `real_data` testleriydi (`uv run pytest -q -m real_data`
  → 7 passed). **Bu `206 passed` kaydı tarihseldir;** bu rapor güncel ağacın test
  sonucunu bildirmez ve güncel ağacın doğrulaması kapsamı dışındadır.
- **Yapılmayanlar:** eğitim, ImageNet ağırlık indirme, E1–E4 çıkarımı ve gerçek XAI
  koşusu. Bütün testler rastgele başlatılmış modellerle (`pretrained=False`,
  `tests/conftest.py` zorlar) ve sentetik veriyle koşar.
- `runs/`, `outputs/` ve `logs/` hiç oluşturulmadı. Stage2 deposuna yazılmadı.

## 2. Ortam ve stage2

- Stage2 klonu `e1a5914` → `bda734d` ileri sarıldı (`git merge --ff-only`). Yereldeki commit-dışı MONOCHROME1
  değişikliği (`vin_dataset.py`) git stash'te duruyor; aynı düzeltme remote'ta `5cbbf61` olarak var.
- Stage2 `stage2-corrected` dalının güncel ucu `6fcb843`'tür. Bu iş için ilgili commit'ler: E5
  değerlendirmesini B'den çıkaran `7a38e80`, E2 metnini 18.000 görüntülük kohorta hizalayan `a543879`
  ve E2/E3 ailelerini örnek plana ekleyen `6fcb843`. E5 manifest üreticileri (`make_e5.py`,
  `e5_multidraw.py`) ve `reference_like*` kayıtları **silinmedi**: bunlar A/stage-1'in tarihsel
  kaydıdır, yalnız B değerlendirmesi kaldırılmıştır.
- Python 3.8.20, `uv`. Kilit dosyası stage2 `uv.lock` tercih edilerek çözüldü; ancak bu ağaçta kurulu paket
  sürümlerinin stage2 `.venv` ile birebir aynı olduğu **doğrulanmadı**. 3 Aralık 2026'da
  `../sharpness-matters-stage2/.venv` dizini artık **mevcuttur** (önceki "yok" kaydı bayatlamıştır);
  bu, kurulumun bu ağaçla uyumlu olduğunu kanıtlamaz ve `uv.lock` bu ağaçtaki kurulumu tek başına kanıtlamaz.
- Stage2 **editable** yol bağımlılığıdır (`[tool.uv.sources]`). Editable zorunlu: `frozen.manifest_dir()` manifestleri
  kaynak ağacına göre çözer. **Bu makinede stage2 checkout'u `../sharpness-matters-stage2`'dir** (dal
  `stage2-corrected`, uç `6fcb843`; çalışma ağacında commit edilmemiş değişiklikler vardır, ör.
  `analysis.py` ve `saliency_eval.py`). 2 Aralık 2026 itibarıyla `pyproject.toml` ve `uv.lock`
  editable kaynağı bu çalışma ağacında `../sharpness-matters-stage2` olarak gösterir (eski değer
  `../../ref-source-code/sharpness-matters` çözülmüyordu); bu değişiklik commit edilmemiştir.
  `uv sync`/`uv run` bu rapor için **çalıştırılmadı**.

## 3. Yazılanlar

| Bölüm | Dosyalar | İçerik |
|---|---|---|
| Ayarlar | `configs/common.yaml`, `configs/candidates/D01–D10.yaml`, `configs/fd_seeds.yaml`, `configs/xai.yaml` | Ortak, seed ve XAI ayarları `status: draft`; aday dosyaları protokol §8.4.2 matris satırlarını taşır. `common.yaml` plandaki blokla bayt bayt aynı. `xai.yaml`'da OOF pilotundan sonra doldurulacak alanlar `null`. |
| Config / kilit | `config.py`, `lock.py` | Şema doğrulama (bilinmeyen/eksik/null alan → hata), `compose_recipe`, `recipe_sha256`, stage2'nin `<dosya>.sha256` konvansiyonuyla kilit ve write-once JSON; aday tablosu kilidi (`candidates_lock_payload`/`verify_candidate_locked`) ve `deviations` izin listesi. |
| Veri | `transforms.py`, `data.py` | Fotometrik augmentation; eval dönüşümü stage2 `eval_transform` ile piksel-eşit. Kohortlar: `holdout` (E1), `vindr_wide` (E2; 18.000 görüntü), `chexlocalize` (E4), `ptx498` (E3). E2 resmî test ayrı kohort değildir: aynı `vindr_wide` tahminlerinin `split == "test"` görünümüdür. E5 kohortu yoktur. |
| Model | `model/heads.py`, `mixstyle.py`, `ema.py`, `losses.py`, `classifier.py`, `train/schedule.py` | Draelos başı (konv ile FC arasında aktivasyon/havuzlama yok), MixStyle, EMA, ağırlıklı BCE/focal kayıp, epoch-bazlı cosine çizelge, `PTXClassifier`. |
| Eğitim / seçim / tahmin | `train/cv.py`, `train/fd.py`, `select.py`, `predict.py`, `provenance.py` | CV stage2 `train_with_kfold` üstünden; 1. tur seçim ve D11–D13 açılış kuralları; `fd_plan`; FD eğitimi; tek-model tahmin ve E1 exposure log. `cv` kayda `cv_record_sha256` + fold manifesti + `init_weights_sha256`/`pretrained_tag` bağını yazar; `select round1` aday→hash eşlemesini, `select final` `winner_record_sha256`, `cv_runs_sha256`, `init_weights_sha256` ve `pretrained_tag` alanlarını üretir; `ptx3 fd` planın kazanan kaydını ve başlangıç ağırlığını eğitimden önce doğrular; `predict` checkpoint'i yalnız bitişik ve kilitli `fd_record.json` ile, holdout'ta CV kaydını `winner_record_sha256` ile eşler; kilitli plan/`xai.yaml` ve `format_run_id` doğrulaması; kohort başına write-once `<kohort>_prediction_record_<run_id>_<img_size>.json`; sınıflandırma loader'ı stage2 `classification_collate`'ini kullanır. Metrik dosyası iki-sınıflı kohortlarda TP/FP/FN/TN,… |
| XAI | `xai/targets.py`, `cams.py`, `geometry.py`, `localization.py`, `faithfulness.py`, `sanity.py`, `baselines.py`, `run_oof.py`, `run_final.py` | G0, HiResCAM, LayerCAM (+ füzyon), geometri, lokalizasyon, sadakat (ROAD, deletion/insertion), sanity, OOF pilotu, final XAI. `xai lock --oof-dir` pilotun `summary.json`'undaki geometri, kazanan, `faithfulness` ve eşik/L listeleriyle `selected.*` eşitliğini zorlar; pilotun `settings` bloğunu `xai.yaml`/`fd_plan.json` ile karşılaştırıp `xai_lock_record.json` yazar; final XAI kilitli `fd_plan`/`fd_record`, `xai_lock_record.json` ve `winner_record_sha256` eşitliğini doğrular, `xai_sha256`'yı summary'ye yazar. `selected.l_option` yalnız `l_candidates.<backbone>` içinde kayıtlı bir aday olabilir. `G0_blur`/Kapı-R kaldırılmıştır. OOF ve final tam koşuları `xai_cost.json` (+ `.sha256`) yazar (pencere toplamı tepe bellek, float32/aynı cihaz plain referans; plain referans hatası → `partial`, tüm yöntemler başarısızsa `failed`, manifest-SHA+seed+`image_id` alt kümesi ve ayrı `id_digest`). |
| Rapor | `report/seeds.py`, `report/plans.py`, `report/publication.py` | FD seed betimsel özeti (p üretmez; tek seed'de stage2 planının eşli ΔAUC'sini tekrarlar); stage2 `analysis.py` şemasında plan üretimi. E2 aileleri `e2_main` (`label`), `e2_label_any` (`label_any`) ve `e2_official_test_subset` (`cohort.where: {"split": "test"}`) aynı `vindr_wide` dosyalarını okur; hedef FD/XAI CSV'si varsa plan yazılmaz. `publication.py` (`publish_run`/`publish_report`) kayıtlı E1–E4 artefaktlarından tablo/figür verisi ve `publication_manifest.json` üretir; ayrı CLI'si yoktur, `matplotlib` bildirilmemiştir ve gerçek artefaktlarla koşulmadı. |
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

Doğrulanan (25 Kasım 2026 kaydı): stage2 `analysis lock` + `run`, bizim kodun ürettiği planı gerçek sütun şemalarındaki sentetik dosyalar
üzerinde uçtan uca çalıştırdı; 11 ailenin tamamı hesaplandı. Bu çalıştırma 26 Kasım değişikliklerinden sonra
tekrarlanmadı.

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
  kümesinin tamamı için ~9,6 GB. OOF ve final XAI artık yalnız fold manifestinin pozitif görüntülerini yükler. 25
  Kasım 2026 kaydı: gerçek veride 2.141 görüntü, manifestin pozitifleriyle birebir aynı, 1,5 GB bellek, ~4 s;
  `real_data` testi var. Bu ölçüm 26 Kasım değişikliklerinden sonra tekrarlanmadı.
- **MPS:** `hirescam_identity` içindeki `torch.autocast` MPS'te desteklenmiyordu; yalnız cuda/cpu'da açılır. MPS'te
  kimlik denetimi `True` döndü.
- **README:** stage2 `analysis run` için zorunlu `--out-dir` eklendi.

### 4.4 26 Kasım 2026 bütünlük değişiklikleri (uygulanması istenen; doğrulanmadı)

Bu alt bölüm, kullanıcı tarafından yetkilendirilen ve kodda uygulanması istenen değişiklikleri kaydeder.
Bu alt bölümde test, build veya koşu sonucu bildirilmez; maddeler tasarım kararı ve kod durumu olarak
yazılmıştır, doğrulanmış davranış olarak değil (rapordaki `206 passed` kaydı §1'de tarihsel olarak işaretlidir).

| Konu | Değişiklik | Kapsam / not |
|---|---|---|
| E5 kapsamı | `ptx3.data.COHORTS` artık `holdout`, `vindr_wide`, `chexlocalize`, `ptx498`. E5 reference-like (`ood_reference_like`), E5-clean (`ood_clean`) ve `predict --e5-manifest` kaldırıldı; CLI yardımı E1–E4 der. | B/Aşama-3 E5 değerlendirmez (25 Kasım 2026 kararı). Stage2'deki E5 üreticileri (`make_e5.py`, `e5_multidraw.py`), `reference_like*` ve `reference_like_clean*` manifest/kayıtları ile A'nın E5 sonuç kaydı **silinmedi**; bunlar A/stage-1 tarihsel kaydıdır. |
| E2 tanımı | E2 = `vindr_wide`, 18.000 görüntü (15.000 train + 3.000 test). Ayrı `vindr_test` kohortu ve çıkarımı yok. Analiz planındaki resmî test ailesi aynı `vindr_widepred_*.csv` dosyalarını `cohort.where: {"split": "test"}` ile süzer; aile adları 30 Kasım 2026'da `e2_classification` → `e2_official_test_subset`, `e2wide_main` → `e2_main`, `e2wide_sensitivity` → `e2_label_any` olarak değiştirildi. | Süzgeç B ve FD taraflarına birlikte uygulanır; tahmin dosyaları ortaktır. `e2_main` (`label`) ve `e2_label_any` (`label_any`) 18.000 satırın tamamını kullanır; eski adlar yalnız tarihçededir. |
| FD checkpoint kimliği | `predict`, cohort kurmadan ve checkpoint'i yüklemeden **yalnız checkpoint'in dizinindeki** `fd_record.json`'u okur ve `.sha256` kilidini doğrular (`require_locked`; argümanla başka kayıt verilemez). `checkpoint_path`, `checkpoint_sha256`, `recipe_sha256`, `winner` ve `tau` bağlarının hepsi zorunlu ve doğrulanır. | Uyuşmazlıkta veya kilit yoksa tahmin reddedilir; sessizce farklı checkpoint/reçete/eşikle skorlama yoktur. |
| CV kaydı / fold bağı | `cv`, stage2'nin yazdığı kaydı yeniden okuyup `model_name`/`img_size`/`k_folds` ve fold manifesti özetini doğruladıktan sonra `run_meta.json`'a `cv_record_sha256`, `fold_manifest_sha256` ve `fold_manifest_path` yazar. `select`, adayın kayıt baytını, fold manifesti özetini ve provenance sürümünü, `img_size`/`k_folds` uyumunu, fold-başı `best_epoch`/`stopped_epoch` eşleşmesini doğrular; bütün adayların aynı fold manifestini kullandığını kontrol eder ve özeti `round1.json` ile `fd_plan.json`'a yazar. | Sonradan düzenlenmiş bir `cv_record.json` veya değişmiş fold manifesti sıralamaya alınmaz. Bu, "CV kayıt/fold ve checkpoint denetimleri" isteğinin karşılığıdır. |
| CV kaydı → seçim → FD → predict bağı | `select round1` her adayın doğrulanmış `cv_record_sha256` değerini yazar; `select final` bu değeri güncel kayıtla karşılaştırıp kazananı `winner_record_sha256`, tüm adayları `cv_runs_sha256` olarak `fd_plan.json`'a koyar. `fd` eğitimden ve çıktı dizinini açmadan planın `winner_record_sha256`'sını kayıt baytlarıyla doğrular, `fd_record.json`'a taşır; `predict` holdout CV kaydını `winner_record_sha256` ile eşleştirmeden kohort kurmaz. | Eksik alan taşıyan eski plan/kayıt sessizce kabul edilmez; round 1 sonrası veya plan sonrası değişen CV kaydı reddedilir. |
| Seçim bütünlüğü | `select final`, `round1.json`'un kilitli olmasını, `opened` listesinin tekrarsız ve yalnız D11–D13'ten oluşmasını, her açılan adayın üretilen config'inin kimlik ve `order_rank` eşleşmesini ister. | Düzenlenmiş bir `round1.json` kayıtsız bir adayı FD planına sokamaz. |
| Sınıflandırma collate | `predict` loader'ı stage2 `classification_collate`'ini kullanır ve `image_id` listesini yeniden ekler. | VinDr'nin tensör maskesi ile PTX-498'ün yerel ızgara maskesi aynı batch'e girmez; loader sırası yine kohort kimlikleriyle doğrulanır. |
| LayerCAM L adayı | `xai lock`, `selected.l_option` en az bir backbone'un `l_candidates` listesinde kayıtlı değilse kilidi reddeder. `report plan` ve final XAI'daki `selected_l_entry`, seçimin **kazananın backbone'unda** kayıtlı olmasını ister; kayıtlı olmayan düz katman adı veya fusion etiketi plan aşamasında ya da cohort/maske/checkpoint yüklenmeden `ValueError` verir. | Bu denetim "L kolunun G0'ı hangi tensörde" kararını çözmez; yalnız kayıtlı olmayan bir yöntemin kilitlenmesini/dondurulmasını engeller. |

### 4.5 29 Kasım 2026 değişiklikleri (uygulandı; doğrulanmadı)

Bu alt bölüm 29 Kasım 2026 tarihli kararların ve kod değişikliklerinin tasarım/kod durumunu kaydeder; test
veya koşu sonucu bildirmez.

| Konu | Değişiklik | Kapsam / not |
|---|---|---|
| CV kaydı hash zinciri | `select round1` her adayın doğrulanmış `cv_record_sha256` değerini `round1.json`'a aday→hash eşlemesi olarak yazar; `select final` kayıtları yeniden okuyup round1'deki hash'lerle eşitliği zorlar ve `fd_plan.json`'a `winner_record_sha256` ile tüm adaylar için `cv_runs_sha256` eşlemesini yazar. `ptx3 fd` eğitimden ve çıktı dizinini açmadan önce planın `winner_record` dosyasını hash'leyip `winner_record_sha256` ile karşılaştırır ve `fd_record.json`'a yazar; `ptx3 predict` holdout'ta CV kaydını tek kez baytlarıyla okuyup kilitli `fd_record["winner_record_sha256"]` ile karşılaştırır. | Alanı taşımayan eski plan/kayıt reddedilir; uyuşmazlıkta çıktı dizini oluşmaz, sessiz kabul yoktur. §4.4'teki "CV kaydı → seçim → FD → predict bağı" satırının 29 Kasım 2026 uygulamasıdır. |
| XAI geometri sözleşmesi | `ptx3 xai lock` (ve aynı `ptx3 lock xai`) zorunlu `--oof-dir` ister; kilit yazılmadan önce `summary.json`'daki `geometry` ile `selected.geometry` eşit ve `geometry.RULES` içinde geçerli olmalıdır. `configs/xai.yaml`'daki `geometry.head_conv` kuralı pilotta her haritanın ızgara eşlemesine verilir: katman ızgarasındaki haritalar (G0, H, tek-katman L) kurala göre ölçeklenir, füzyon haritası girdi ızgarasında kurulduğu için tam kareye yeniden boyutlanır (bileşenleri kurala göre eşlenir); kullanılan kural `summary.json`'a yazılır; kilide giren OOF dizini seçilen kuralla koşulmuş olmalıdır. Varsayılan kural `center_aligned`'dır (30 Kasım 2026); `ptx3 xai oof --geometry full_extent` veya `--geometry center_aligned` yalnız o koşu için `geometry.head_conv` değerini geçersiz kılar ve config dosyasını değiştirmez. `run_final_xai` `selected.geometry`'yi plan, cohort, maske veya checkpoint okunmadan önce doğrular. | Varsayılan, ağ aritmetiğinden türeyen `center_aligned` kuralıdır; `full_extent` kodda kalır ve yalnız pilot duyarlılık karşılaştırması içindir. **[AÇIK]** "fark küçük/büyük" için sayısal eşik tanımlı değildir; karşılaştırma sonrası kural seçimi ekip onayına bağlıdır. Sözleşme yalnız pilot ile finalin aynı kuralı kullanmasını zorlar. |
| Metrik alanları | İki-sınıflı kohortlarda (E1 holdout, E2 `vindr_wide`, E4 `chexlocalize`) tau eşiğinde `tp, fp, fn, tn` ile Clopper–Pearson %95 `sensitivity_ci`/`specificity_ci`; tüm kohortlarda `threshold_0_5` ikinci çalışma noktası (`ptx498`/E3'te yalnız `threshold, tp, fn, sensitivity, sensitivity_ci`); `vindr_wide`'da `label_any` bloğu (`n_pos, auroc, auroc_ci, auprc, prevalence`, tau ve 0,5 blokları). | 29 Kasım durumu. 2 Aralık 2026 kod okuması: `predict` ayrıca seeded bootstrap AUROC/AUPRC/Brier aralıkları üretir, yani Brier kodda vardır; **3 Aralık 2026:** OOF pilotu ve final XAI `xai_cost.json` ile süre/tepe bellek yazar, ancak `predict` çıkarım süre-belleği hâlâ yoktur. Brier ötesi kalibrasyon (§11.1, A9) açıktır; §8.1 #6'da kısmi eksik olarak kalır. |
| ROAD imputasyon gürültüsü seed'i | `road_scores` artık zorunlu `seed` ve `image_ids` alır. Her görüntü, her yüzdelik dilim için `sha256(road.seed, image_id, percentile)` ile türetilen tohumla ve `torch.random.fork_rng` içinde skorlanır; global torch RNG durumu çağrı sonrası değişmez. Tohum yöntemler (G0, HiResCAM, L) arasında ve MoRF/LeRF arasında aynıdır. `mean_mask` için sadakat (ROAD/deletion/insertion) **hesaplanmaz**; bu taban yalnız lokalizasyon satırları üretir, dolayısıyla ROAD tohumu ortalama maskeye uygulanmaz. `configs/xai.yaml`'a `road.seed: 7` (taslak) eklendi; `config.py` `road.seed`'i negatif olmayan int olarak doğrular, null/eksik reddedilir ve alan OOF-sonrası bekleyen listesinde değildir. OOF pilotu ve final XAI `summary.json`'u kullanılan taban seed'i `road_seed` olarak yazar. | Uygulandı (29 Kasım 2026); test/build/koşu sonucu bu raporda bildirilmez. `faithfulness.csv`'deki `seed` kolonu ROAD'ı kontrol etmez (OOF'ta bootstrap, finalde FD seed'i). Sınır: aynı tohum farklı maske boyutlarında piksel düzeyinde aynı gürültüyü vermez, çünkü gürültü vektörünün uzunluğu maskelenen piksel sayısıdır. **[AÇIK — pilot]** ROAD gürültüsünün SD'si ölçülmeli: aynı görüntü, aynı model, aynı yöntem, K farklı tohum; sonuç yöntemler arası farkla karşılaştırılmalı (kod yok, prosedür). |

### 4.6 30 Kasım 2026 kilit, kurtarma ve değerlendirme zinciri (uygulandı; doğrulanmadı)

Bu alt bölüm 30 Kasım 2026 tarihli kod değişikliklerinin tasarım/kod durumunu kaydeder; test, build
veya koşu sonucu bildirmez.

| Konu | Değişiklik | Kapsam / not |
|---|---|---|
| Aday config kilidi | `ptx3 lock candidates` D01–D10 dosyalarının SHA-256 tablosunu write-once `configs/candidates.lock.json` olarak yazar; `ptx3 cv` aday dosyasını bu tabloyla doğrular; `select` (`round1`/`final`) `run_meta.json`'daki `candidate_sha256` değerini kilitli tabloyla karşılaştırır. Conditional D11–D13 yalnız `configs/candidates/generated/` altından kabul edilir ve `select final` tarafından `round1.json`'a bağlanır. | Uygulandı (30 Kasım 2026). Kilit dosyası da `require_locked` ile korunur; kilit yoksa `cv` eğitim başlatmaz. |
| `deviations` izin listesi | Yalnız D10 ve ondan türeyen D13 sapma kaydedebilir; izinli alanlar `input.normalization`, `train.batch_size`, `train.precision`, `train.accumulate_grad_batches`. Diğer alanlar (optimizer, çizelge, patience, EMA, kayıp, kimlik) C'nin parçasıdır ve aday düğmesi değildir. | Uygulandı (30 Kasım 2026); protokol §8.4.2. |
| CV/FD başlangıç ağırlığı bağı | `cv`, her fold'un başında yalnız ImageNet gövdesinin (`net.backbone`; baş ve rastgele başlatma dışarıda) `init_weights_sha256` değerini alır ve fold'lar arası eşitliği zorlar; `run_meta.json` `init_weights_sha256` + `pretrained_tag` taşır. `select final` bu ikisini `fd_plan.json`'a yazar. `fd`, planı kazananın kilitli `run_meta.json`'uyla ve FD modelinin başlangıç gövdesiyle eşler; uyuşmazsa ilk optimizer adımından ve çıktı dizini oluşmadan önce durur. | Uygulandı (30 Kasım 2026). `init_weights_sha256`/`pretrained_tag` taşımayan eski CV `run_meta.json`'ları FD tarafından reddedilir; kazanan CV yeniden koşulmalıdır (henüz hiç koşu yok). |
| Tek FD seed'i | `load_fd_seeds` `seeds` listesini tam olarak bir elemana zorlar; `build_final_plan` de tek seed ister ve planın onaylı seed'inden farklı bir seed listesini reddeder. | Uygulandı (30 Kasım 2026). `configs/fd_seeds.yaml` seed **11** değerini **aday değer** olarak taşır; ekip onayı bekliyor. |
| FD işaret dosyası ve kurtarma | Her koşu `<out>.inprogress` işaretini (`pid`, `host`, `utc`, `seed`) `O_CREAT`/`O_EXCL` ile sahiplenir; başarıdan sonra silinir, istisnada kalır. İşaret varken normal başlatım reddedilir. `--recover-crashed` ile yarım dizin `<out>.crashed-<UTC>`, işaret `<out>.inprogress.crashed-<UTC>` adına taşınır ve aynı seed yeniden eğitilir; deneme `fd_record.json`'daki `recovered_attempts` listesine (`moved_to`, `marker`, `had_final_ckpt`, `final_ckpt_sha256`) yazılır. `fd_record.json` varsa bayrakla da ret. | Uygulandı (30 Kasım 2026). Taşıma hedefi zaten varsa ret; yarım koşu kanıt olarak saklanır. Protokol §13.1 başarısız denemelerin kaydını ister ve §5.4 FD'nin tek kez eğitildiğini söyler; yeniden eğitim davranışını **tanımlamaz**; bu davranış protokolde açık maddedir. |
| `predict` kilit zinciri | Kohort kurulmadan ve checkpoint yüklenmeden önce kilitli `runs/selection/analysis_plan.json`, `_h` kardeşi ve kilitli `configs/xai.yaml` doğrulanır; sınıflandırma kohortunda ana plan bu koşunun tam CSV yolunu kaydetmiş olmalıdır. `run_id`, `fd_record`'daki kazanan/seed için `format_run_id(run_id_template, winner, seed)` sonucuna eşit olmalıdır. E1'de modelden önce `event: "start"`, bitince CSV/metrics hash'leriyle `event: "complete"` yazılır. Kohort açılmadan önce o kohortun CSV, metrics ve `<kohort>_prediction_record_<run_id>_<img_size>.json` dosyalarından biri ya da `.sha256` kardeşi varsa koşu reddedilir; her kohort write-once `<kohort>_prediction_record_<run_id>_<img_size>.json` (checkpoint, `fd_record`, reçete, kohort manifesti, CSV/metrics hash'leri, pipeline/stage2 commit'leri, ortam) ve kilitli `metrics.json` bırakır. | Uygulandı (30 Kasım 2026). Kilit yoksa hiçbir şey oluşmaz; alanları taşımayan eski plan/kayıt reddedilir. |
| `xai lock` koşulları ve kaydı | Zorunlu `--oof-dir`; `--fd-plan` varsayılan `runs/selection/fd_plan.json` ve kilitli olmalı. Pilot `summary.json`'un `faithfulness` değeri `true`, `winner` değeri kilitli planın kazananıyla eşit olmalı; `selected.geometry` pilotun `geometry` değeriyle eşleşmeli; `selected.l_option` pilotun kaydettiği `l_candidates` listesinde bulunmalı; `xai.yaml` `thresholds` sabit A7 kümesi olmalı ve pilotun kaydettiği eşiklerle eşleşmeli (2 Aralık 2026: `selected.cam_threshold` alanı kaldırıldı). Pilotun `settings` bloğu (road seed/yüzdelikler, deletion, `identity_rtol`, sanity, bootstrap, füzyon katmanları, `cv_record_sha256`) `xai.yaml` ve `fd_plan.json` ile, `area_tertiles` ise pilotun `area_tertiles.json` sınırlarıyla karşılaştırılır. Başarılı kilit `xai.yaml` yanına write-once `xai_lock_record.json` yazar (`pilot_summary_sha256`, `fd_plan_sha256`, `winner`, `xai_yaml_sha256`, `settings`). | Uygulandı (30 Kasım 2026; eşik denetimi 2 Aralık 2026 kod okuması). `--no-faithfulness` duman koşusu `xai.yaml`'ı kilitleyemez; kaydı olmayan eski kilit final XAI tarafından reddedilir. |
| `xai final` bağı | Kohort/maske/checkpoint okunmadan önce kilitli ana analiz planı, `_h` kardeşi ve kilitli `xai.yaml` (yanında `xai_lock_record.json`) doğrulanır; kilit kaydının `fd_plan_sha256` değeri kullanılan planla eşleşmeli. Kilitli `fd_plan.json` ve seed'in kilitli `fd_record.json`'u zorunlu; seed kaydının `winner_record_sha256` değeri planınkiyle eşleşmeli. `--seed`/`--seeds` yinelenenler ayıklandıktan sonra **tek** seed olmalı ve planın onaylı seed'i olmalı; çok seed'li liste reddedilir. `--no-faithfulness` yalnız kayıtlı XAI köklerinin (varsayılan `outputs/xai_final` dahil) dışında açık `--out-dir` ile kabul edilir. `seed_<s>/summary.json` kullanılan `xai.yaml`'ın SHA-256'sını (`xai_sha256`) ve plan SHA-256'sını taşır. | Uygulandı (30 Kasım 2026). Write-once: `summary.json` varsa koşu reddedilir. |
| Write-once kilit sıkılaştırması | `write_once_json` boş `.sha256` dosyasını ve kaydı silinmiş sarkık `.sha256`'yı reddeder; aynı içerik yeniden yazılırsa yalnız eksik hash tamamlanır, farklı içerik reddedilir. | Uygulandı (30 Kasım 2026). |
| Koşullu aday → round1 bağı | `ptx3 cv`, koşullu D11–D13 için kilitli `round1.json`'ı (`--round1`; varsayılan `runs/selection/round1.json`) ister; aday `opened` listesinde olmalı ve dosya içeriği `generated_configs`'ta kayıtlı dosyayla aynı olmalıdır. Sınırlama: `round1.json` config'in **yolunu** kaydeder, hash'ini değil; `cv` dosyayı eğitim anındaki hâliyle hash'ler, `select final` eğitimde kaydedilen `candidate_sha256` ile güncel dosyayı karşılaştırır. | Uygulandı (30 Kasım 2026). `round1` ile `cv` arasında yerinde düzenleme hiçbir aşamada yakalanmaz; `cv` sonrası düzenleme ancak `select final`'da yakalanır. |
| `random_pair_ssim` bellek | `random_pair_ssim` yalnız `len` ve `maps[i]` kullanır; tembel indeks sayesinde yalnız örneklenen iki harita okunur, tüm GT-ızgara haritalarını tutan ~8,4 GiB'lik liste kalkar. | Uygulandı (30 Kasım 2026). Gerçek pilotun tepe belleği **ölçülmedi**. |
| Test ağsız-model kapsamı | `tests/conftest.py`'deki `timm.create_model` yaması oturum kapsamlıdır (`autouse`, session scope); `tests/test_conftest_guard.py` bu kapsamı ve `pretrained=False` yönlendirmesini korur. `real_data` kapısı yalnız SIIM kökünü denetler. | Uygulandı (30 Kasım 2026). Bu makinede stage2 `config.yaml` macOS yolu yüzünden 6 `real_data` testi atlanır; SIIM varken PTX-498/CheXlocalize yoksa testler atlanmaz, başarısız olur. |
| Analiz planı ön-kaydı | `report plan`, hedef FD tahmin CSV'si veya XAI CSV'si zaten varsa planı yazmaz (yalnız B baseline CSV'leri önceden var olabilir). E2 resmî test ailesinin adı `e2_classification` → **`e2_official_test_subset`**, diğer iki aile `e2wide_main` → **`e2_main`** ve `e2wide_sensitivity` → **`e2_label_any`** olarak değiştirildi. | Uygulandı (30 Kasım 2026). Plan, kilitli `xai.yaml`'ı istediği için `xai lock`'tan sonra yazılır; eski adlar yalnız tarihçededir. |
| E2 aile çıktısı | Stage-2 her aile için bir CSV yazar ve CSV'de karşılaştırma başına bir satır bulunur (tahmin dosyası değil; `comparison_id`, `n`, `estimate`, `ci_low`, `ci_high`, `p_raw`, `p_adjusted`, `correction_applied`, `reject` vb.). `correction_applied` üretilen yöntemi adlandırır (`bh`, `holm` veya düzeltme uygulanmayan kapı ailesi/E4-XAI için `none`); ayrı bir `p_bh` kolonu yoktur. `e2_official_test_subset.csv` tek satırdır ve `n = 3.000`; `e2_main.csv`/`e2_label_any.csv` aynı 18.000 görüntülük kohortu kullanır. E2'de `p_raw`/`p_adjusted`/`reject` betimseldir; "anlamlı/anlamsız" dili kurulmaz, BH her ailede tek karşılaştırma için çalışır (`m = 1`, `p_adjusted = p_raw`). | Kod durumu; sayılar stage-2 `analysis.run_plan` şemasından okunmuştur; bu raporda koşu sonucu değildir. |

### 4.7 2 Aralık 2026 kararları: kod durumu (kod okuması; test/çalışma sonucu yok)

Kaynak: `enesin_attıkları/kalan-acik-maddeler-ve-cozumler-2026-12-01.md`; çekinceler:
`research/a1-a2-istatistik-kaynak-dogrulama-20261202.md`,
`research/xai-a5-a7-b1-b4-claim-verification-20261202.md`,
`research/maliyet-olcum-literatur-dogrulama-20261202.md`. Onaylananlar A1, A2, A5, A7, B1,
B4 ve #9; açık kalanlar A3, A4, A6, A8–A12 (§5, §8.2). "Kodda var" bir yapının yazıldığını
söyler, çalıştığını değil; XAI entegrasyonu eşzamanlı sürer ve final runner'ın protokol
uygunluğu ayrıca doğrulanır.

| Konu | Kod durumu | Çekince / literatür ↔ proje tercihi |
|---|---|---|
| A1/A2 kapılar | `report/plans.py`: her kapı (H kolu: B, F-üstünlük, lokalizasyon-non-inferiority; L kolu: B, F-non-inferiority, lokalizasyon-üstünlük) ayrı `saliency_gate` ailesi; `alpha = 0,025` tek yönlü, `B = 10.000`, kollar arası düzeltme yok; ikincil metrikler PTX-498'de tek Holm ailesidir; E4-XAI (hasta birimi) yalnız CI'dır. Dört marj `xai.yaml`'dan okunur; eksikse veya negatif/sonlu değilse plan kapalı başarısız olur. Stage-2 `saliency_gate` ve `run_plan`'ın yazdığı `arms.csv`/`arms.json` (kol başına `pmax`, `conditional_on_s: true`) stage2 çalışma ağacındadır (commit edilmemiş; bu rapor için çalıştırılmadı). | Kollar arası düzeltmesizlik birleşim sınırından gelir (FWER ≤ 0,05; bağımsızlık gerekmez); co-primary/IUT analojisi yalnız kol içi kapılar içindir. `(1+#)/(B+1)` biçimi Davison–Hinkley/North vd. ile uyumludur; merkezlenmemiş eşli bootstrap sıfır altında üretilmediği için p **geçerli null p-değeri değil, birinci mertebe yaklaşık**tır (rapordaki yapay simülasyonda tip-I 0,009–0,070; gerçek Δ dağılımı değildir). `p ≤ 0,025 ⇔ L > m` cebirsel tutarlılıktır, düzey kanıtı değildir. |
| A5 sadakat | `xai/faithfulness.py`: 32×32 px atom ızgarası; ROAD-MoRF birincil skoru silinen %{10..50} AOPC'si, ikincil %{10..90} eğrisi; ham değer negatif=sadık (işaret çevirme analiz katmanındadır); deletion/insertion atom ızgarasında, insertion Gauss bulanık tuvalden; rastgele-sıra tabanı (≥5 tekrar); gürültü/jitter seed'i `sha256(seed, image_id, silinen yüzde)`; `[0,1]` dışı girdi reddedilir. | Yöntem iskeleti (ROAD, AOPC, deletion/insertion) literatürdendir; ızgara boyutu, %10–50 penceresi, gürültü 0,01 (grad-cam 1.5.4 varsayılanı; ROAD makalesi σ=0,1), 1e-4 jitter, adım sayısı, ≥5 tekrar **proje tercihidir**. "Yalnız etiket=1" K1 kohort tanımıdır. |
| A7 lokalizasyon | `config.py` `FIXED_CAM_THRESHOLDS = (0,25; 0,5; 0,75)`; başka liste reddedilir; `localization.py` `dice = 2·IoU/(1+IoU)` ve `overlap_summary` (`mIoU_3`, `mIoU@0,50`, Dice; betimsel, kapıya girmez); `area_tertile` satır kolonu. | Aynı eşik kümesi S13 ile uyumludur; CheXlocalize eşiği Otsu/doğrulamada seçer, bu yüzden yayımlanmış mIoU değerleriyle sayısal kıyas yapılmaz. mIoU/Dice açıklama doğruluğu değildir; Dice/IoU eşitliği maske düzeyindedir, ortalama sıralaması farklı olabilir. |
| B1 ayrışma | `xai/cams.py`: `relu(raw)` G0/HiResCAM Pearson r; kontrast yoksa `NaN` (`ptp ≤ 1e-6·max(1,max|m|)`); `r ≥ 1−1e-6` özdeş; `f = n_farklı/n_tanımlı`, tek yönlü Clopper–Pearson alt sınırı, `f_lower > 0` → "uygulanabilir"; `n_tanımlı = 0` → `f = null`, `f_lower = 0`, "uygulanamaz". OOF pilotu `divergence.csv` ve özet yazar. `run_final.py` kimlik geçerse kohort başına `<kohort>_divergence.csv` ve `divergence_summary` yazar (kimlik başarısızsa "sınanmadı"); **E3 (PTX-498) H** kapıları `h_identity == "ok"` **ve** `cohorts.ptx498.divergence.status == "uygulanabilir"` koşuluna bağlıdır (`uygulanamaz` → `not_applicable`); **E4 (CheXlocalize) H** betimseldir, yalnız `h_identity == "ok"` ister, E3 ayrışma kararına bağlanmaz ve kendi CheXlocalize ayrışma statüsü `summary.json`'da raporlanır (geçme/kalma değil). Bağlar kod okumasıyladır; final runner'ın protokol uygunluğunun ayrı doğrulaması ve gerçek koşu sonucu bu raporda yoktur. `divergence_min_fraction` kaldırıldı. | Eşikler ve ReLU ön işleme proje mühendisliğidir; "yayımlanmış sayısal ölçüt yok" yalnız incelenen iki kaynak (Draelos & Carin; Bylinskii vd.) için söylenebilir. k > 0 iken Clopper–Pearson alt sınırı her zaman > 0'dır: "uygulanabilir" "en az bir farklı görüntü" demektir, fark-oranı eşiği değildir. |
| B4 ham harita | OOF (`maps/<image_id>.npz`) ve final (`seed_<s>/maps/<kohort>/`) imzalı, ReLU öncesi ham CAM'i float32 `raw|<yöntem>` anahtarlarıyla yazar; `atomic_savez` atomik yazım + `.sha256`; indeks CSV'leri. | Ham ara sonuç saklama Sandve vd. (2013) Kural 5/7 ile uyumludur; şema/dtype/atomik yazım proje mühendisliğidir. float16: ≥65520 `inf`, NaN ancak sonraki `inf` işleminde oluşur (">65504 → NaN" değil). |
| #9 maliyet | `cost.py`: `training_cost_total = Σ_fold train_images × 3 × F_fwd`, `F_fwd = 2×MAC` (ptflops 0.7.3 `pytorch` arka ucu), MAC aday başına bir kez; `train_images` mikro-batch başına sayılır (`PTXClassifier`); `cv.py` `run_meta.json`'a `forward_flops`, `batch_size`, `cost_total` yazar; `select.ranking_key` bunu kullanır, duvar saati sıralamaya girmez. `cross_check_forward_flops` (`FlopCounterMode`, >%5 işaretlenir). `python -m ptx3.cost` süre/throughput/tepe bellek ölçer (`cli.py`'ye bağlı değil, çalıştırılmadı). Eğitim kaydı `train_seconds` ve CUDA'da `peak_memory_bytes`. | `cost_total` **model-FLOPs vekilidir**: eğitim ileri/geri model FLOPs'u, birinci mertebe (Kaplan vd. 6ND Transformer içindir); validation, veri yükleme, optimizer güncellemesi hariç. `FLOPs = 2×MAC` bu projenin konvansiyonudur, evrensel standart değildir. `ptflops` `pytorch` arka ucu BN/ReLU/pool/upsample de sayar (D01/D10: `aten`'e göre %1,21/%1,07); **`cost.py` docstring'i hâlâ "yalnız conv/linear" der, bu yanlıştır ve düzeltilmemiştir**. `measure_peak_memory` model + dummy dahil reset sonrası toplam pencere tepesidir (artımlı değil). p90 betimseldir, GA yoktur; 50'lik blok, IQR ≤ 0,10, 60 s, batch 1/16 proje tercihidir. |

Diğer kod değişiklikleri (kod okuması): `train_log` (tanı; seçime girmez) `run_meta.json`/
`fd_record.json`'a yazılır; `predict` seeded bootstrap AUROC/AUPRC/Brier aralıkları
(`--boot-n`, `--boot-seed`) ekler; ortam kaydı GPU/CPU/CUDA/cuDNN içerir.

**Açık/doğrulanmamış (XAI):** (1) S kapısı (A3): `sanity.py` randomizasyonunu hiçbir runner
çağırmaz; yalnız rastgele-çift SSIM referansı hesaplanır; geçme kuralı kullanıcı kararıdır ve
S plan kapı ailelerinde yoktur (kol kayıtları `conditional_on_s`). (2) Marjlar (A4) `null`. (3) Final XAI'daki B1 ayrışma özetinin protokol uygunluğu ayrıca doğrulanmaktadır
(yukarıda). (4) Protokolün `(1, 3, 512, 512)` girdi şekli modelle (`in_chans=1`) uyuşmaz;
`cv.py` ve `ptx3.cost` CLI'si `(1, img, img)` kullanır, ancak `cost.py` varsayılan
`INPUT_SIZE` `(3, 512, 512)`'dir. (5) `ptflops` için `backend='aten'` önerisi uygulanmadı.

### 4.8 3 Aralık 2026 uygulanan denetimler (kod okuması; test/çalışma sonucu yok)

| Konu | Kodda ne var | Sınır / açık nokta |
|---|---|---|
| Kohort denetimi | `data_checks.py`: `preflight_cohort_audit` tek kohort kaydı üretir; `run_cohort_audit` spec'ten kohort başına kayıt yazar; `verify_existing_cohort_audit` kaydı **salt okunur** doğrular. CLI: `python -m sharpness_matters.ptx.corrected.data_checks cohort-audit --input <spec> --out <dir>` ve `verify-cohort-audit --cohort <ad> --manifest <dosya>`. `predict`, stage-2'den kohort kurmadan önce `verify_existing_cohort_audit` çağırır; kayıt yoksa/uyuşmazsa kohort açılmaz. | Kayıt adı `<audit_dir>/cohort_audit_<kohort>_<tarih>.json` **geçicidir** (M §17 açık). Manifest SHA-256'sı **dosya baytlarından** alınır; ID'lerden sentezlenmez. Kısmi hasta kimliği veya bilinmeyen karşı taraf kapsamı boş kesişimi `doğrulanamadı` yapar; gerçek ortak ID `örtüşme bulundu` olur. |
| OOF tamamlanma kaydı | `threshold.py` `oof_completion.json` (+ `.sha256`) yazar; `verify_oof_artifacts` kaydı, üç artefaktın baytlarını, kilitli τ'yu ve kimlik/duyarlılık alanlarını doğrular; `verify_tau` τ'yu yeniden denetler. `select.load_run` ve stage-2 baseline `evaluate_kfold` bunu çağırır. | Eksik/kilitsiz/değişmiş kayıt sıralamaya veya baseline değerlendirmesine girmez; onarım yapılmaz. |
| XAI maliyet kaydı | OOF pilotu ve final tam koşu `xai_cost.json` (+ `.sha256`) yazar: yöntem başına süre ve **pencere toplamı** tepe bellek (artımlı değil); `plain_inference` aynı cihaz/float32 referans; `peak_delta_vs_plain_inference` iki ayrı ölçümün farkı (negatif olabilir). Hata veren yöntem `failed` işaretlenir, diğerleri koşar; plain referans hata verirse üst düzey `status: "partial"`, bütün yöntemler başarısızsa `failed`; H kimliği geçmezse H `not_tested`, ortalama maske `not_measured`. Alt küme gerçek manifest dosya SHA-256'sı + seed + `image_id`'den (manifest hash'i yoksa yalnız seed ve eksiklik kaydı); seçilen sıranın `id_digest`'i ayrı. | Gerçek donanımda **ölçülmedi**. `predict` çıkarım süresi/belleği hâlâ yok. |
| `p_adjusted` | Stage-2 `analysis.py` her satırda `p_raw`, `p_adjusted`, `correction_applied` (`bh`/`holm`/`none`) yazar; `p_bh` kolonu **yok**. Kapı satırı `p_gate`/`lower_bound`/`decision` taşır ve düzeltme uygulamaz (`none`). | E2 betimselliği ve karar-dışı kip açıklığı (M §15 şeması) sürer; E2'de `p_adjusted` betimsel okunur. |
| E3/E4 H koşulları | `report/plans.py`: E3 (PTX-498) H kapıları `h_identity == "ok"` **ve** `cohorts.ptx498.divergence.status == "uygulanabilir"` ister (`uygulanamaz` → `not_applicable`); E4 (CheXlocalize) H betimseldir, yalnız `h_identity == "ok"` ister, E3 ayrışma kararına bağlanmaz; kendi CheXlocalize ayrışma statüsü `summary.json`'daki `cohorts.chexlocalize.divergence` alanından raporlanır. | E4 H betimsel sunum kuralı **açıktır**; kod koşulu pass/fail kuralı üretmez. |
| Rastgele-sıra ROAD | `faithfulness.py` `random_order_road` ayrı seri (`random_road_morf/lerf`, `*_full`, `*_curve`, `*_repeats`); `MIN_RANDOM_REPETITIONS = 5`, 5'ten az reddedilir. | Deletion/insertion rastgele-sıra kontrolleri korunur ve bu seriden ayrıdır. ≥5 tekrar **proje tercihidir** (A5). |
| Eğitim tahmin tanısı | `cv.py` her fold'un en iyi checkpoint'inden `trainpred_<id>_512_ids.csv` (`image_id,label,prob,fold,checkpoint`) ve τ/0,5 eğitim bloklarını `run_meta.json`'a yazar; `fd.py` aynısını `trainpred_fd_<winner>_seed_<s>_512_ids.csv` ve `fd_record.json` ile yapar. Boyut/etiket/checkpoint uyuşmazlığı hata verir; tanı hatası CV kaydını düşürmez (`status: failed`). | Tanı seçime, eşiğe ve erken durdurmaya girmez. FD τ tanısıdır, karar değildir. |
| Bootstrap ön denetimi | `predict` kohort açmadan `validate_bootstrap_policy(boot_n, boot_seed)` çağırır; geçersiz değer hata verir. `metrics.json` `bootstrap` bloğu `n`, `seed`, `n_used`, birim ve `auroc_unit: "image"` istisnasını taşır; τ ve 0,5 blokları aynı genişletilmiş karşılaştırma/eşik şemasını kullanır, baseline ve FD satırları ortaktır. E4'te AUPRC/Brier/eşik oranları hasta-kümeli; tek-model AUROC görüntü düzeyinde. E2 `subset_test` AUROC/AUPRC/Brier + aralıklar ve τ/0,5 hücrelerini taşır. | Bootstrap yaklaşıktır; AUROC'un küme-duyarlı sürümü yoktur (protokol §11.2 istisnası). |
| Yayın modülü | `report/publication.py` `publish_run`/`publish_report`: kayıtlı E1–E4 artefaktlarından tablo/figür verisi ve `publication_manifest.json` (girdi/çıktı SHA-256'ları); HiResCAM yoksa `not_tested`; kapı p/marj, S, K4, Fig. 6 seçimi, kalibrasyon, E1 kararı, E2 ikinci etiket kapsamı üretmez. | Ayrı CLI komutu **yok**; Python'dan çağrılır. `matplotlib` `pyproject.toml`'de **bildirilmemiştir** (yalnız `figures=True` yolunda import edilir). Gerçek artefaktlarla uçtan uca **koşulmadı**. |

## 5. Açık kararlar (ekip / kullanıcı)

E5 kapsamı artık açık karar değildir: B/Aşama-3 onu değerlendirmez (25 Kasım 2026 kararı, §4.4); E5
yalnız A/stage-1 tarihsel kaydında kalır. Aşağıdakiler hâlâ açıktır.

**3 Aralık 2026 karar durumu:** Onaylananlar A1, A2, A5, A7, B1, B4 ve #9 (kod durumu §4.7–§4.8).
**Açık kalanlar (hiçbir varyant kilitlenmedi):** A3 (kapı S geçme kuralı), A4 (kapı B eşiği ve
`δ_F`, `ε_F`, `ε_AUPRC`, `δ_L`), A6 (K4 köprüsü: payda, FN, eşikler), A8 (CAM→GT geometrisi ve
L'nin G0 tensörü), A9 (Brier ötesi kalibrasyon), A10 (vaka seçim algoritması), A11 (E1/H2 karar
kuralı), A12 (E2 ikinci etiket metrik seti), M §17 (artefakt/dosya adı düzeni; `cohort_audit_*`
ve `xai_cost.json` adları geçici) ve E4-H betimsel sunum kuralı. Kaynak:
`enesin_attıkları/kalan-acik-maddeler-ve-cozumler-2026-12-01.md`.

1. **TASLAK değerler.** `common.yaml`, `fd_seeds.yaml` ve `xai.yaml` taslaktır. Ekip `status: approved` yapmadan
   kilitlenemez ve çalıştırılamaz (protokol §13.1). `fd_seeds.yaml`'daki seed **11** bir **aday değerdir**;
   FD başlamadan önce ekip onayıyla kilitlenir (protokol §5.4).
2. **D10 sapması.** `D10.yaml` `deviations: []` içerir. Protokol D10'un zorunlu batch/precision sapması için sayı
   vermez; değer fold başına bellek/süre ölçümünden sonra yazılmalıdır (§13.4.5 madde 23).
3. **Run-id adlandırması.** Tahmin run id'leri `fd_{winner}_seed{seed}` biçiminde olmalı; `predict` artık
   `run_id`'yi `format_run_id(run_id_template, winner, seed)` ile birebir karşılaştırır ve uyuşmazlığı reddeder.
   `--run-id-template` ile değiştirilebilir, ancak analiz planı da aynı şablonla üretilmelidir.
4. **Commit.** Depo `ptx-pipeline` altında ayrı bir git worktree'sidir; koşu kayıtlarındaki `pipeline_commit` ve
   `pipeline_dirty` alanları o ağacın HEAD'ini ve kirlilik durumunu yazar. Commit sayısı, uzak depoya push durumu ve
   stage2 worktree'sinin kirliliği bu raporda **ölçüm/doğrulama olarak kaydedilmez**; doğrulanmadıkça sayı olarak
   yazılmamalıdır.
5. **Plandan devralınan açık noktalar:**
   - C'nin geometrik augmentation'ı stage2 `train_transform` ile aynı tutuldu (protokol §13.4.5 madde 21 ekip onayına
     bırakır).
   - K4(a) (`head.type: gap`) kodda desteklenir ama aday config'i yazılmadı (protokol K4 karar bekliyor).
   - Doğrulayıcı hedef tek FD artefaktı olarak kapandı (29 Kasım 2026); kod seed-ortalamalı
     çok-modelli test kurmaz.
   - Tek FD checkpoint'inde HiResCAM kimlik denetimi başarısız olursa H4-H "sınanmadı" olarak
     raporlanır; yedek seed yoktur.

**Protokol hizalaması (30 Kasım 2026, aday protokol).** Aşağıdaki ifadeler protokolün güncel taslağıyla
uyumludur; bu bölüm yalnız bu maddeleri kaydeder, belgenin bütünü için kapsamlı bir çelişki taraması iddia etmez:

- **H3 bir hipotez değildir; sınır kaydıdır.** Kaynak–etiket karışması E2'de ölçülemez (E2 tek kaynaklı ve
  karışmayı ayıracak karşıtlık yok). E2'deki eşli farklar betimsel ve belirsizlik aralığıyla raporlanır; bu,
  karışma açıklamasını dışlamaz.
- **E2 betimseldir; dış üstünlük iddiası kurmaz.** E2 ana kuralda 76, duyarlılık kuralında 114 pozitif içerir ve
  resmî test alt kümesinin pozitifi 18'dir; bu sayılar üstünlük veya eşdeğerlik kanıtı değildir.
- **PTX-498 yön düzeltmesi.** A/Aşama-1 yazarın yönünde kalır; B/FD düzeltilmiş yönü kullanır (görüntü ve maskeye
  aynı döndürme + yatay çevirme, stage2 `orient_ptx498`; 497/498 görüntüde yazar yönüne göre sol–sağ aynalanmış).
  Bu yüzden A↔B E3 farkı yön düzeltmesini de içerir; skor etkisi ölçülmemiştir ve iddia edilmez.
- **XAI sınırlılığı.** LayerCAM kazancının basit uzamsal yumuşatmayla açıklanıp açıklanamayacağı bu çalışmada
  sınanmamıştır. `G0_blur` kontrolü ve Kapı-R 30 Kasım 2026'da kaldırılmıştır; L kolunun kapıları B, S, F ve
  lokalizasyondur (AUPRC üstünlüğü, marj `δ_L`).

## 6. Testlerin kapsamadığı yerler

- `predict_cohort`'un model + loader yolu gerçek 512 px DICOM verisiyle koşturulmadı (çıkarım yetkisi yok). Uçtan uca
  analiz testi (`tests/test_report.py`) tahmin ve saliency CSV'lerini `predict`'in dosya yazıcısıyla değil,
  `_prediction_rows`/`_write_csv` ve `_saliency_rows` ile elle yazar; `predict` yazıcısı ile sözleşme uçtan uca
  **sınanmıyor**.
- VinDr (E2): DICOM'lar bu makinede **var** (15.000 train + 3.000 test,
  `../datasets/vinbigdata-chest-xray-abnormalities-detection`); train/test anotasyonları
  ve `image_labels_test.csv` (3.000 satır) da
  `../datasets/AP-20261124T092159Z-1-004/AP/vindr-cxr/annotations` altında mevcut.
  E2'yi engelleyen eksik artefakt, diğer donmuş manifestler gibi `.sha256` ve
  `.record.json` eşlikleriyle birlikte `vindr_wide.csv` manifestinin henüz donmamış
  olmasıdır; başka veri eksikleri bu raporda ayrıca denetlenmedi. Ayrıca stage2
  `config.yaml` veri yolları yazarın macOS yollarıdır. Bu yüzden E2 kohortu gerçek
  veriyle kurulmadı; `real_data` testi yalnız stage2'nin manifest hatasını bekler ve
  sonucu bu raporda bildirilmez. E5 B kapsamında olmadığı için VinDr E5 kısmı bu hattın
  kapsamı dışıdır. Açık madde: `tests/test_data.py::test_wide_cohort_raises_without_its_frozen_manifest`
  manifestin **yokluğunu** bekler; `vindr_wide.csv` donduğunda bu test kırılacaktır.
- Gerçek ölçekte süre ve bellek (CV, FD, OOF XAI, final XAI) ölçülmedi.
- Önceden eğitilmiş ağırlıklarla davranış (`pretrained=True`, çözülen `pretrained_tag`) test edilmedi; testler ağ
  kullanmaz (oturum kapsamlı `timm.create_model` yaması `pretrained=False`'a zorlar; `tests/test_conftest_guard.py`
  bu kapsamı korur).

## 7. Kod kapsamı: Aşama 3 ve sonrası

Eğitim ve değerlendirme kodu yazıldı. 25 Kasım 2026 kaydındaki testler rastgele başlatılmış modelle ve sentetik
veriyle koşmuştur; gerçek ağırlıklarla 512 px'te hiçbir koşu yapılmadı. 26, 29 ve 30 Kasım'daki değişikliklerin
doğrulaması bu raporun kapsamı dışındadır; burada bir koşu sonucu bildirilmez. Aşağıdaki "Hazır" / "Kod
yazıldı" ifadeleri kodun yazıldığını söyler, çalıştığının doğrulandığını değil.

| Aşama | Komut | Kod durumu |
|---|---|---|
| 3a — aday CV | `ptx3 lock candidates`, `ptx3 cv` | Hazır: D01–D10 config'leri, stage2 `train_with_kfold` üstünden CV, fold başına maliyet kaydı; `run_meta.json` CV kaydı, fold manifesti ve `init_weights_sha256`/`pretrained_tag` bağını taşır; aday dosyası kilitli tabloyla doğrulanır; son olarak `oof_completion.json` (+ `.sha256`) yazılır ve `select`/baseline `verify_oof_artifacts` ile doğrular; tanı olarak `trainpred_<id>_512_ids.csv` ve τ/0,5 eğitim blokları yazılır |
| 3a — seçim | `ptx3 select round1`, `ptx3 select final` | Hazır: sıralama, D11–D13 açılışı, `E_FD`, τ aktarımı, kilitli `fd_plan.json`; kayıt/fold bağı, tek fold manifesti ve başlangıç ağırlığı doğrulanır; tek seed zorunlu |
| FD | `ptx3 fd` | Hazır: tek seed, EMA decay kuralı, CV ile aynı LR ufku, plan/CV ile aynı başlangıç ağırlığı; `<out>.inprogress` işareti, `--recover-crashed` ile yarım dizin `<out>.crashed-<UTC>` adına taşınır ve `recovered_attempts` yazılır; `trainpred_fd_<winner>_seed_<s>_512_ids.csv` ve kilitli τ/0,5 tanı blokları `fd_record.json`'a yazılır |
| 3b — OOF pilotu | `ptx3 xai oof` | Hazır: G0 / HiResCAM / LayerCAM (+ füzyon), lokalizasyon, sadakat, kimlik ve ayrışma, ortalama-maske tabanı, alan tersil sınırları, rastgele-çift SSIM referansı; ayrı rastgele-sıra ROAD serisi (≥5 tekrar, 5'ten az reddedilir); tam koşu `xai_cost.json` (+ `.sha256`); `G0_blur`/Kapı-R 30 Kasım 2026'da kaldırıldı |
| 3b — final XAI | `ptx3 xai final` | Hazır (E3 faithfulness için `--baseline-cv-root` zorunlu: baseline `cv_record.json` + 5 fold checkpoint SHA-256 doğrulanır, ayrı `baseline_cv/` G0 arşivi yazılır; gerçek model üretimi koşulmadı; yarım seed dizininde otomatik taşıma/silme yok, açık hata): PTX-498 K1 ve CheXlocalize üzerinde tek seed, checkpoint kimlik denetimi; kilitli `fd_plan`/`fd_record`, `xai_lock_record.json` ve `winner_record_sha256` eşitliği; `selected.l_option` yalnız kayıtlı `l_candidates` adayı olabilir; `--no-faithfulness` yalnız kayıtlı XAI kökleri dışında açık `--out-dir` ile; tam koşu `xai_cost.json` (+ `.sha256`) yazar (pencere toplamı tepe bellek, float32/aynı cihaz plain referans; plain referans hatası → `partial`, tüm yöntemler başarısızsa `failed`, manifest-SHA+seed+`image_id` alt kümesi ve ayrı `id_digest`) |
| Değerlendirme | `ptx3 predict` | Kod yazıldı: E1–E4 tahmini; stage-2'den kurulan kohortlarda `build_cohort` öncesi `verify_existing_cohort_audit` (kayıt yok/uyuşmazsa kohort açılmaz); E2 resmî testi aynı `vindr_wide` çıktısının `split == "test"` süzgeci ve `subset_test` AUROC/AUPRC/Brier + aralıklar; E1/E2/E4 iki-sınıflı kohortlarda TP/FP/FN/TN ve Clopper–Pearson duyarlılık/özgüllük, `threshold_0_5` çalışma noktası, E2 `label_any` bloğu; E3 duyarlılığı + Clopper–Pearson; bootstrap parametreleri kohort açılmadan `validate_bootstrap_policy` ile doğrulanır, E4'te AUPRC/Brier/eşik oranları hasta-kümeli (tek-model AUROC görüntü düzeyinde); E1 maruziyet günlüğü (`start`/`complete`); kilitli ana plan, `_h` kardeşi ve `xai.yaml` ön koşulu; kohort başına write-once `<kohort>_prediction_record_<run_id>_<img_size>.json`; FD checkpoint kimliği ve sınıflandırma collate'i. Brier ötesi kalibrasyon ve çıkarım süre/belleği henüz yok |
| Analiz | `ptx3 report plan`, `ptx3 report seeds` | Hazır: stage2 `analysis.py` için ön-kayıtlı plan (E2 `cohort.where` süzgeciyle); çıktı satırları `p_raw`, `p_adjusted`, `correction_applied` (`bh`/`holm`/`none`) taşır, `p_bh` yoktur; kapı satırı `p_gate`/`lower_bound`/`decision` taşır; plan hedef FD/XAI CSV'leri varsa yazılmaz; `report seeds` betimsel özeti mevcut ama tek seed'de gereksiz |
| Yayın | `ptx3.report.publication.publish_run` | Kod yazıldı (ayrı CLI yok): kayıtlı E1–E4 artefaktlarından tablo/figür verisi ve `publication_manifest.json`; HiResCAM yoksa `not_tested`; kapı p/marj (A2/A4), S (A3), K4 (A6), geometri (A8), kalibrasyon (A9), Fig. 6 seçimi (A10), E1 kararı (A11), E2 ikinci etiket kapsamı (A12) üretilmez; `matplotlib` `pyproject.toml`'de bildirilmemiştir; gerçek artefaktlarla uçtan uca koşulmadı |

## 8. Protokolün isteyip kodda eksik kalanlar

Bunlar eğitim veya test kodu değildir; rapor ve analiz eklentileridir ve eğitimin başlamasını engellemez. Koddan
grep ile doğrulandı (25 Kasım 2026; 26, 29 ve 30 Kasım değişiklikleri bu taramaya dahil değildir). 4. madde
29 Kasım 2026'da uygulandı; 30 Kasım değişiklikleri §4.6'da, 2 Aralık kararları §4.7'de, 3 Aralık
denetimleri §4.8'dedir. #2 ve #6 3 Aralık 2026 kod okumasıyla güncellendi. Kalan açıklar aşağıdadır.

### 8.1 Karar beklemeden yazılabilecekler

| # | Protokol | Eksik | Yapılacak |
|---|---|---|---|
| 1 | §9.7 S kapısı | `sanity.py`'deki cascading/independent ağırlık randomizasyonunu hiçbir runner çağırmıyor. OOF yalnız rastgele-çift SSIM referansını hesaplıyor; S kapısının kendisi ölçülmüyor | `run_oof` ve `run_final`'a randomizasyon + SSIM ölçümünü bağlamak |
| 2 | §9.6 tersil kırılımı | **Kodda karşılandı (3 Aralık 2026 kod okuması):** final XAI lokalizasyon satırları `area_tertile` (0/1/2) taşır; `publish_run` `<section>_xai_by_area.csv` ve E3 `e3_sensitivity_by_area.csv` tablolarını üretir. Tersil sınırları OOF'tan kilitlenir, dış veride yeniden öğrenilmez | Koşu sonucu yok; gerçek artefaktlarla doğrulanmadı |
| 3 | §5.2, §10.1 CV ablasyon raporu | Fold bazında aday−baseline farkları ve mevcut aday çiftlerinin karşılaştırma tablosu yok (B↔D01, D01↔D02/D03/D04, D02↔D05, D02↔D06, D05↔D07, D06↔D07, D11↔D07, D01↔D08/D09, D01↔D10, G\*↔D12, D10↔D13). `select` yalnız sıralama yapar | Yalnız çalıştırılmış adaylardan fold-başı farklar, S(h) ve pooled OOF AUROC tablosu üreten rapor komutu |
| 4 | §4.4 duyarlılık aralığı | **Uygulandı (29 Kasım 2026):** E1, E2 ve E4'te tau eşiğinde TP/FP/FN/TN ile Clopper–Pearson duyarlılık/özgüllük; tüm kohortlarda `threshold_0_5` çalışma noktası; E2'de `label_any` bloğu; E3'ün pozitif-sınıf aralığı `threshold_0_5` ile genişletildi | — |
| 5 | §11.1 kalibrasyon | Kalibrasyon ölçüsü olarak yalnız Brier (+ bootstrap aralığı) kodda var (kod okuması); Brier ötesi (eğim/kesişim vb.) yok | A9 kararı bekler; ölçü seçimi raporda yazılır |
| 6 | §11.3 maliyet | Eğitim süresi, CUDA'da eğitim tepe belleği ve FLOPs vekili `cost_total` kayıtlı. **3 Aralık 2026:** OOF pilotu ve final tam XAI `xai_cost.json` yazar (yöntem süresi, pencere toplamı tepe bellek, aynı cihaz/float32 plain referans; plain referans hatası → `partial`, tüm yöntemler başarısızsa `failed`). `predict` çıkarım süresi/tepe belleği hâlâ yok; `ptx3.cost` CLI'ye bağlı değil ve çalıştırılmadı | Yalnız `predict` çıkarım kaydına süre/tepe bellek eklemek; §4.7 (#9) ve §4.8 çekincelerini uygulamak |
| 11 | §9.4 H4 plan aileleri | 2 Aralık 2026 kod okuması: `report/plans.py` H kolu için B, F (`road_morf`) ve lokalizasyon (pixel-AUPRC) kapı ailelerini ve ikincil `deletion_auc` ailelerini kaydeder; `road_lerf` ve `insertion_auc` için plan ailesi olup olmadığı doğrulanmadı | H4-H'nin kalan ailelerinin protokolle karşılaştırılması; kapı eşikleri marjlara (A4) bağlı kalır |
| 12 | Kapsam dışı koruma | `predict`/`build_cohort` yalnız E1–E4 kohort adlarını kabul eder, ancak analiz planı yolu kapsam dışı bir kohort/aile adına karşı ayrıca denetlenmez; elle yazılmış bir plan stage-2 `validate_plan`'dan geçip kilitlenebilir | `report plan`/kilit öncesi ailelerin yalnız E1–E4 kohortlarına ve kayıtlı aile adlarına başvurduğunu doğrulayan bir kapsam denetimi eklemek |
| 13 | §9.5 ROAD eşit değerleri | `pytorch_grad_cam` 1.5.4 (`perturbation_confidence.py`) eşiği `np.percentile(mask, p)` ile alır ve tutulan pikselleri `mask < eşik` seçer; sıfır oranı `z ≥ p/100` ise eşik 0 olur ve tüm sıfır kümesi birlikte kaldırılır. **2 Aralık 2026 kod okuması:** `faithfulness.py` sıralamadan önce atom haritasına tohumlu `1e-4·randn` jitter ekler (`_jittered_atom_map`, `road_tie_seed`), bu yüzden kütüphaneye giren harita eşit değer içermez ve bu mekanizma büyük ölçüde etkisiz kalmalıdır [INFERENCE: kod okumasından çıkarım]; jitter sonrası fiilen kaldırılan piksel oranı ve etkisi **ölçülmedi**. | Jitter sonrası kaldırılan oranı pilotta ölçüp rapora eklemek; kütüphane eşiği yerine sıralama tabanlı tam-k atom maskesi kararı |

### 8.2 Karar veya ön koşul bekleyenler

| # | Protokol | Eksik | Neyi bekliyor |
|---|---|---|---|
| 7 | §9.7 karar kapıları | 2 Aralık 2026: `report plan` kapıları `saliency_gate` ailesi olarak ön-kaydeder (§4.7; stage-2 desteği commit edilmemiş); marjlar `xai.yaml`'da `null` olduğundan plan yazılamaz. Kol kararı (kapıların kesişimi) stage-2 `arms.csv`/`arms.json`'da (`pmax`) üretilir; S kapısı hiçbir kodda hesaplanmaz (kollar `conditional_on_s`); OOF pilotu marjları yazmaz | Marjlar (`δ_F`, `ε_F`, `ε_AUPRC`, `δ_L`; A4) OOF pilotundan sonra; S geçme kuralı (A3) kullanıcı kararı; `δ_R` kaldırılmıştır |
| 8 | §11.2 üç-seed doğrulayıcı test | Kapandı (29 Kasım 2026): doğrulayıcı hedef tek FD artefaktı; seed'leri tek kontrastta birleştiren çok-modelli test kurulmaz, `report seeds` yalnız betimseldir | — |
| 9 | §10 B+G0 ↔ FD+G0 | Bu karşılaştırma analiz planına girmiyor; B'nin G0 haritaları stage2 saliency koduyla üretilir | B'nin eğitilmesi ve B G0 çıktılarının yollarının sabitlenmesi |
| 10 | §11.3 alt gruplar | Lezyon boyutu dışındaki alt gruplar (tüp/dren, projeksiyon, kaynak) uygulanmadı | Anotasyon erişimi ve güvenilirliğinin doğrulanması |
| 14 | §9.6 `G0_blur` birimi | **Kapandı (30 Kasım 2026): kontrol kaldırıldı.** `g0_blur`, `blur_sigmas_px`, `selected.blur_sigma_px` ve `margins.delta_R` kodda yok; `xai.yaml` şeması bu anahtarları bilinmeyen anahtar olarak reddeder. | — |
| 15 | §9.4 geometri ofseti | `center_aligned`, gövde ızgarasının girdiyi tam kapladığını ve hücre merkezinin `stride/2` olduğunu varsayar (DenseNet-121/head_conv aritmetiği). EfficientNet-B3'ün padded strided konvolüsyonlarında bu ofset **ölçülmedi/doğrulanmadı**; kural aynı sabit aritmetikle uygulanıyor | EfficientNet-B3'ün gerçek alıcı-alan/hücre hizası ölçülüp ofset doğrulanmalı veya backbone'a özgü kural tanımlanmalı |
| 16 | §9.5 ROAD tie-break | **Kısmen kapandı (2 Aralık 2026 kod okuması):** eşit atom değerleri, `sha256(road_seed, image_id, silinen yüzde)` tohumlu `1e-4·randn` jitter ile sıralamadan önce bozulur; aynı görüntüde bütün yöntemler aynı eşitlik bozma sırasını kullanır. Jitter genliği (1e-4) ve tohum kuralı proje tercihidir (literatürde belirlenmiş değer yok); ROAD referans kodunda var, makalede yok | Jitter'ın skorlara etkisi pilotta ölçülmeli; kural A5 onayı kapsamındaki proje tercihi olarak kilitlenmiş sayılır mı, ekip teyit etmeli |
| 17 | §9.4 E3 duyarlılık ailesi | E3 (PTX-498) için B↔FD tau-duyarlılık ailesi plana **eklenemedi**: stage2 plan şeması yalnız `classification_auroc` (tek sınıfta tanımsız) ve `saliency_paired` türlerini destekliyor; olasılığı tau'da ikilileştiren eşli test yok. `ptx498` tahmin CSV'si plana hiç kaydedilmiyor ve `require_evaluation_locks` ptx498 için kayıt denetimi yapmıyor (yalnız sınıflandırma kohortlarını denetler). | Stage2 şemasına eşli duyarlılık türü eklemek veya `predict` tarafında ptx498 için ayrı plan-kayıt denetimi yazmak |
| 18 | §11.2 E2 betimselliği | E2 ailelerinde `bh`/`alpha`/`reject` üretiliyor; stage2 şemasında "betimsel/kararsız" kipi yok. Yorum kuralı: E2'de `p_raw`/`p_adjusted`/`reject` betimseldir, "anlamlı/anlamsız" dili kurulmaz. BH her ailede tek karşılaştırma için çalışır (`m = 1`, `p_adjusted = p_raw`). | Stage2 şemasına karar-dışı kip eklemek (şema değişikliği) |

## 9. Kod dışı ön koşullar

Kod hazır olsa da aşağıdakiler yapılmadan ilgili adım çalışmaz veya karşılaştırma eksik kalır.

| Ön koşul | Durum | Etkisi |
|---|---|---|
| B (Aşama 2 baseline-CV) eğitimi ve B'nin E1–E4 çıkarımı | Stage2 kodu hazır; koşulmadı. `runs/checkpoints/ptx_stage2` ve B tahmin dosyaları diskte yok | Ana karşılaştırmanın bir tarafı eksik; `report plan`'ın `--baseline-dir`'i boş kalır |
| VinDr DICOM'ları | **Var**: 15.000 train + 3.000 test DICOM; train/test anotasyonları ve `image_labels_test.csv` (3.000 satır) da mevcut. Donmuş `vindr_wide.csv` manifesti (ve `.sha256`/`.record.json` eşlikleri) yok; stage2 `config.yaml` yolları yazarın macOS yolları | E2 (18.000 görüntü ve `split == "test"` alt kümesi) çalışmaz. E5 B kapsamında değildir |
| E1 maruziyet günlüğü | Kod hazır (`ptx3 init-exposure-log`); günlük açılmadı | CV, günlük açılmadan başlamaz |
| Kohort denetim kayıtları | Üretilmedi. `python -m sharpness_matters.ptx.corrected.data_checks cohort-audit --input <spec.json> --out reports/cohort_audit` ile kohort başına tarihli kayıt yazılmalı; `predict` bunu `verify_existing_cohort_audit` ile salt okunur doğrular | Stage-2'den kurulan hiçbir kohort, kayıt yoksa/uyuşmazsa açılmaz; kayıt adı M §17'ye kadar geçicidir |
| Ayar onayı ve kilitler | `common.yaml`, `fd_seeds.yaml`, `xai.yaml` taslak; aday tablosu (`configs/candidates.lock.json`) ve analiz planları henüz yok | `ptx3 cv` aday kilidi olmadan, `ptx3 select final` onaylı seed olmadan, `ptx3 predict` kilitli analiz planları ve `xai.yaml` olmadan, `ptx3 xai final` kilitli `xai.yaml`/`xai_lock_record.json`/`fd_plan` olmadan çalışmaz |
| Stage2 editable kaynak yolu | `pyproject.toml` ve `uv.lock` 2 Aralık 2026 itibarıyla `../sharpness-matters-stage2` gösterir (commit edilmemiş değişiklik); `uv sync`/`uv run` bu belge için çalıştırılmadı. 3 Aralık 2026'da stage2 `.venv` dizini **mevcut**, ancak paket sürümlerinin bu ağaçla aynı olduğu doğrulanmadı | Kurulumun bu ağaçla uyumlu olduğu doğrulanmadı |
| `matplotlib` bağımlılığı | `report/publication.py` figür yolu `matplotlib`'i çalışma anında import eder; paket `pyproject.toml` bağımlılıklarında **bildirilmemiştir** | `figures=True` çağrısı ortamda `matplotlib` yoksa hata verir; `figures=False` bu bağımlılığı istemez |
| FD başarısızlık/yeniden eğitim kuralı | Protokol §13.1 başarısız denemelerin kaydını ister, §5.4 FD'nin tek kez eğitildiğini söyler; yeniden eğitim davranışı **tanımlı değil**. Kod `--recover-crashed` ile yarım koşuyu taşıyıp aynı seed'i yeniden eğitir ve `recovered_attempts` yazar | Protokol kararı: yeniden eğitim izinli mi, kaç kez, hangi kanıtla |
| Yetkili duman testi (§13.4.5, madde 25) | Denetimlerin birim testleri yazıldı; sonuçları bu raporda bildirilmez. Gerçek ImageNet ağırlıklarıyla yetkili duman testi yapılmadı | İlk CV öncesi yapılmalı |
| Fizibilite ölçümü (madde 17, 23) | Yapılmadı | D10'un zorunlu batch/precision sapması bu ölçüme bağlı |
| Correction ve veri doğrulamaları (madde 8, 9, 11–14, 16) | Açık | B reçetesinin ve veri kilidinin kanıt kaydı |

## 10. Protokolde karar bekleyenler

E5 kapsamı bu listede değildir: B/Aşama-3 onu değerlendirmez (25 Kasım 2026 kararı); E5 yalnız A/stage-1
tarihsel kaydında kalır.

**[KARAR BEKLİYOR] olarak işaretli:**
- K4 (GAP'li D01 kontrolü; kodda `head.type: gap` destekli, config yazılmadı)
- FD seed'i: `configs/fd_seeds.yaml` seed **11** değerini **aday değer** olarak taşır; FD başlamadan önce ekip onayıyla kilitlenir (protokol §5.4)
- CAM geometrisi (`xai.yaml` `geometry`): varsayılan ağ aritmetiğinden türeyen `center_aligned` (30 Kasım 2026); `full_extent` kodda kalır, yalnız `ptx3 xai oof --geometry full_extent` duyarlılık karşılaştırması için. "Fark küçük/büyük" eşiği tanımsızdır; pilot karşılaştırması sonrası nihai kural ekip onayına bağlıdır
- L kolunun G0'ı hangi tensörde hesaplanacak; özel konv çıkışında ayrıca LayerCAM kontrolü olacak mı
- D15'te reçete aktarımı varsayımı (LR, epoch ve EMA'nın yeni başla yeniden ayarlanmaması)
- D15 kabul ölçütü
- H4-H/H4-L karar kapıları: marjlar, tek-yönlü alt güven sınırı, intersection–union ve Holm (§8.2 #7); H4 planına eksik ailelerin eklenmesi (§8.1 #11)
- EfficientNet-B3 `center_aligned` ofseti (§8.2 #15)
- E3 tau-duyarlılık ailesi ve ptx498 plan-kayıt denetimi (§8.2 #17); E2 karar-dışı kip (§8.2 #18)
- M §17 artefakt/dosya adı düzeni (`cohort_audit_*`, `xai_cost.json` adları geçici)
- E4-H (CheXlocalize H) betimsel sunum kuralı; kod koşulu yalnız `h_identity == "ok"`

**Etiketsiz ama karar verilmemiş:**
- EMA ölçeği (a) `scale_by_steps` ↔ (b) `same`, ve BN-buffer politikası (`ema.fd_decay_rule`, `ema.buffers`; ikisi de kodda)
- D01↔D10 BN politikası (`train.bn_mode`: `train` ↔ `frozen`; ikisi de kodda)
- Geometrik augmentation'ın referansla aynı kalıp kalmayacağı (madde 21; kodda stage2 `train_transform`)

Tek final artefaktı belirleme kuralı **kapandı (29 Kasım 2026):** seed numarası FD başlamadan kilitlenir;
test sonucuna göre seed/model seçilmez ve tahmin/CAM ensemble'ı yapılmaz (protokol kontrol listesi madde 30;
protokoldeki kutu bu iş kapsamında işaretlenmedi).

`G0_blur`/Kapı-R kuralı **kapandı (30 Kasım 2026):** kontrol kaldırıldı; `xai.yaml` şeması ilgili anahtarları
bilinmeyen anahtar olarak reddeder (§8.2 #14).

## 11. §13.4.5 kontrol listesinin durumu

32 maddeden 8'i işaretli (1–5, 7, 10, 15). Bu işin açık maddelere katkısı ağırlıkla kod tarafıdır; protokol
kontrol listesindeki kutular bu işle değiştirilmedi (madde 30'un kuralı §10'da kapandı, protokoldeki kutu açık):

| Madde | Bu işin katkısı | Neden açık |
|---|---|---|
| 6 (E1 maruziyeti) | Kod CV'den önce günlüğü zorunlu tutar; `select` E1 çıktısını okumaz (Review2 doğruladı) | Günlük açılmadı; geçmiş maruziyet denetimi yapılmadı |
| 19, 21–24 (ortak eğitim, augmentation, P/EMA/MixStyle, model/giriş, maliyet ölçüsü) | Taslak değerler `configs/`'ta; maliyet ölçüsü `eğitim FLOPs` | Ekip onayı yok |
| 25, 29 (uygulama doğruluğu, kimlik denetimi) | Denetimlerin birim testleri yazıldı; sonuçları bu raporda bildirilmez | Gerçek ağırlıklarla yetkili duman testi yok |
| 8, 9, 11–14, 16–18, 20 | — | Veri, correction ve B işleri |
| 26–28, 30–32 | Kod altyapısı var (bkz. §8); 30 Kasım'da anahtar/kimlik zinciri (§4.6) güçlendirildi | OOF pilotu, marjlar ve test öncesi kararlar; 30'un kuralı §10'da kapandı, protokoldeki kutu açık |

## 12. Sonraki adım (ayrı yetki gerekir)

Sıra `README.md` §2'dedir: `ptx3 init-exposure-log` → ayar onayı + `ptx3 lock common` →
`ptx3 lock candidates` → D01–D10 için `ptx3 cv`. CV ağırlık indirir ve eğitir; yetki olmadan başlatılmaz.
FD seed'i (aday 11) ve aday config'leri onaylanmadan kilitlenemez. E2 çıkarımından önce VinDr `vindr_wide.csv`
manifesti (18.000 satır) donmalı ve stage2 veri kökleri yerel yollara bağlanmalıdır; DICOM'lar ve
`image_labels_test.csv` zaten mevcut. `pyproject.toml`'daki stage2 yolu `../sharpness-matters-stage2`'ye
ayarlıdır (commit edilmemiş); `uv sync`/`uv run` doğrulanmadı. §8.1'deki eksikler karar
beklemeden yazılabilir.
