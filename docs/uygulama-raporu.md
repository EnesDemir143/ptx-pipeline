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
4. **Commit.** Kod 27 atomik commit olarak `https://github.com/EnesDemir143/ptx-pipeline` deposuna (`main`)
   pushlandı; `source-code/ptx-pipeline` artık `ap_articles` içinde iç içe ayrı bir git deposudur. Koşu kayıtlarındaki
   `pipeline_commit` bu deponun commit'ini yazar. Stage2 izlenmeyen `.DS_Store` yüzünden dirty görünür.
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

## 7. Kod kapsamı: Aşama 3 ve sonrası

Eğitim ve test (değerlendirme) kodu tamamdır. Bütün testler rastgele başlatılmış modelle ve sentetik veriyle
koşmuştur; gerçek ağırlıklarla 512 px'te hiçbir koşu yapılmadı.

| Aşama | Komut | Kod durumu |
|---|---|---|
| 3a — aday CV | `ptx3 cv` | Hazır: D01–D10 config'leri, stage2 `train_with_kfold` üstünden CV, fold başına maliyet kaydı |
| 3a — seçim | `ptx3 select round1`, `ptx3 select final` | Hazır: sıralama, D11–D13 açılışı, `E_FD`, τ aktarımı, kilitli `fd_plan.json` |
| FD | `ptx3 fd` | Hazır: 3 seed, EMA decay kuralı, CV ile aynı LR ufku |
| 3b — OOF pilotu | `ptx3 xai oof` | Hazır: G0 / HiResCAM / LayerCAM (+ füzyon), `G0_blur`, lokalizasyon, sadakat, kimlik ve ayrışma, ortalama-maske tabanı, alan tersil sınırları, rastgele-çift SSIM referansı |
| 3b — final XAI | `ptx3 xai final` | Hazır: PTX-498 K1 ve CheXlocalize üzerinde 3 seed, seed başına kimlik denetimi |
| Değerlendirme | `ptx3 predict` | Hazır: E1–E5 tahmini ve metrikleri, E3 duyarlılığı + Clopper–Pearson, E1 maruziyet günlüğü |
| Analiz | `ptx3 report plan`, `ptx3 report seeds` | Hazır: stage2 `analysis.py` için ön-kayıtlı plan, üç-seed betimsel özeti |

## 8. Protokolün isteyip kodda eksik kalanlar

Bunlar eğitim veya test kodu değildir; rapor ve analiz eklentileridir ve eğitimin başlamasını engellemez. Koddan
grep ile doğrulandı (25 Kasım 2026).

### 8.1 Karar beklemeden yazılabilecekler

| # | Protokol | Eksik | Yapılacak |
|---|---|---|---|
| 1 | §9.7 S kapısı | `sanity.py`'deki cascading/independent ağırlık randomizasyonunu hiçbir runner çağırmıyor. OOF yalnız rastgele-çift SSIM referansını hesaplıyor; S kapısının kendisi ölçülmüyor | `run_oof` ve `run_final`'a randomizasyon + SSIM ölçümünü bağlamak |
| 2 | §9.6 tersil kırılımı | Tersil sınırları OOF'ta bulunuyor, ama final XAI sonuçları küçük/orta/büyük lezyona göre ayrılmıyor | Final XAI satırlarına OOF tersil sınırlarıyla alan sınıfı eklemek (dış veride sınırlar yeniden öğrenilmez) |
| 3 | §5.2, §10.1 CV ablasyon raporu | Fold bazında aday−baseline farkları ve mevcut aday çiftlerinin karşılaştırma tablosu yok (B↔D01, D01↔D02/D03/D04, D02↔D05, D02↔D06, D05↔D07, D06↔D07, D11↔D07, D01↔D08/D09, D01↔D10, G\*↔D12, D10↔D13). `select` yalnız sıralama yapar | Yalnız çalıştırılmış adaylardan fold-başı farklar, S(h) ve pooled OOF AUROC tablosu üreten rapor komutu |
| 4 | §4.4 duyarlılık aralığı | Clopper–Pearson yalnız E3'te var; E1, E2 ve E4'te duyarlılık/özgüllük aralığı ve ham TP/FP/FN/TN üretilmiyor | `predict` metriklerine bütün iki-sınıflı kohortlar için eklemek |
| 5 | §11.1 kalibrasyon | Tahmin metriklerinde kalibrasyon yok | Uygun kohortlarda kalibrasyon ölçüsü eklemek (ölçü seçimi raporda yazılır) |
| 6 | §11.3 maliyet | Yalnız eğitim süresi kaydediliyor; çıkarım ve XAI süresi ile tepe bellek yok | `predict`, `xai oof`, `xai final` ve eğitim kayıtlarına süre ve tepe bellek eklemek |

### 8.2 Karar veya ön koşul bekleyenler

| # | Protokol | Eksik | Neyi bekliyor |
|---|---|---|---|
| 7 | §9.7 karar kapıları | B/S/F/R kapılarını marjlarla karara bağlayan kod yok (tek-yönlü alt güven sınırı, intersection–union, Holm). Kod yalnız kapı girdilerini üretir; stage2 analizi BH ve iki-yönlü p kullanır | Marjlar (`δ_F`, `ε_F`, `ε_AUPRC`, `δ_L`, `δ_R`) OOF pilotundan sonra yazılır. Kod marjları `xai.yaml`'dan okuyacak biçimde önceden yazılabilir |
| 8 | §11.2 üç-seed doğrulayıcı test | Üç seed'i tek kontrastta birleştiren çok-modelli test yok; `report seeds` yalnız betimseldir | Doğrulayıcı hedef kararı (tek artefakt ↔ üç seed ortalaması) |
| 9 | §10 B+G0 ↔ FD+G0 | Bu karşılaştırma analiz planına girmiyor; B'nin G0 haritaları stage2 saliency koduyla üretilir | B'nin eğitilmesi ve B G0 çıktılarının yollarının sabitlenmesi |
| 10 | §11.3 alt gruplar | Lezyon boyutu dışındaki alt gruplar (tüp/dren, projeksiyon, kaynak) uygulanmadı | Anotasyon erişimi ve güvenilirliğinin doğrulanması |

## 9. Kod dışı ön koşullar

Kod hazır olsa da aşağıdakiler yapılmadan ilgili adım çalışmaz veya karşılaştırma eksik kalır.

| Ön koşul | Durum | Etkisi |
|---|---|---|
| B (Aşama 2 baseline-CV) eğitimi ve B'nin E1–E5 çıkarımı | Stage2 kodu hazır; koşulmadı. `runs/checkpoints/ptx_stage2` ve B tahmin dosyaları diskte yok | Ana karşılaştırmanın bir tarafı eksik; `report plan`'ın `--baseline-dir`'i boş kalır |
| VinDr DICOM'ları | Diskte yok; `vindr_test.csv` ve `vindr_wide.csv` donmadı; VinDr DICOM kontrolleri koşulmadı | E2, E2-geniş ve E5'in VinDr kısmı çalışmaz |
| E1 maruziyet günlüğü | Kod hazır (`ptx3 init-exposure-log`); günlük açılmadı | CV, günlük açılmadan başlamaz |
| Ayar onayı ve kilitler | `common.yaml`, `fd_seeds.yaml`, `xai.yaml` taslak | `ptx3 cv`, `ptx3 select final`, `ptx3 xai final` kilitsiz çalışmaz |
| Yetkili duman testi (§13.4.2, madde 25) | Denetimler birim testlerde var; gerçek ImageNet ağırlıklarıyla yapılmadı | İlk CV öncesi yapılmalı |
| Fizibilite ölçümü (madde 17, 23) | Yapılmadı | D10'un zorunlu batch/precision sapması bu ölçüme bağlı |
| Correction ve veri doğrulamaları (madde 8, 9, 11–14, 16) | Açık | B reçetesinin ve veri kilidinin kanıt kaydı |

## 10. Protokolde karar bekleyenler

**[KARAR BEKLİYOR] olarak işaretli:**
- K4 (GAP'li D01 kontrolü; kodda `head.type: gap` destekli, config yazılmadı)
- CAM geometrisi (`xai.yaml` `geometry`: `full_extent` ↔ `center_aligned`; ikisi de kodda)
- L kolunun G0'ı hangi tensörde hesaplanacak; özel konv çıkışında ayrıca LayerCAM kontrolü olacak mı
- D15'te reçete aktarımı varsayımı (LR, epoch ve EMA'nın yeni başla yeniden ayarlanmaması)
- D15 kabul ölçütü
- Doğrulayıcı hedef: tek artefakt mı, üç seed ortalaması mı

**Etiketsiz ama karar verilmemiş:**
- EMA ölçeği (a) `scale_by_steps` ↔ (b) `same`, ve BN-buffer politikası (`ema.fd_decay_rule`, `ema.buffers`; ikisi de kodda)
- D01↔D10 BN politikası (`train.bn_mode`: `train` ↔ `frozen`; ikisi de kodda)
- Tek final artefaktı belirleme kuralı
- Geometrik augmentation'ın referansla aynı kalıp kalmayacağı (madde 21; kodda stage2 `train_transform`)

## 11. §13.4.5 kontrol listesinin durumu

34 maddeden 7'si işaretli (1–5, 7, 10, 15). Bu işin açık maddelere katkısı yalnız kod tarafıdır; hiçbir madde bu
işle kapanmadı:

| Madde | Bu işin katkısı | Neden açık |
|---|---|---|
| 6 (E1 maruziyeti) | Kod CV'den önce günlüğü zorunlu tutar; `select` E1 çıktısını okumaz (Review2 doğruladı) | Günlük açılmadı; geçmiş maruziyet denetimi yapılmadı |
| 19, 21–24 (ortak eğitim, augmentation, P/EMA/MixStyle, model/giriş, maliyet ölçüsü) | Taslak değerler `configs/`'ta; maliyet ölçüsü `optimizer_steps × params` | Ekip onayı yok |
| 25, 29 (uygulama doğruluğu, kimlik denetimi) | Denetimler birim testlerde var | Gerçek ağırlıklarla yetkili duman testi yok |
| 8, 9, 11–14, 16–18, 20 | — | Veri, correction ve B işleri |
| 26–28, 30–34 | Kod altyapısı var (bkz. §8) | OOF pilotu, marjlar ve test öncesi kararlar |

## 12. Sonraki adım (ayrı yetki gerekir)

Sıra `README.md` §2'dedir: `ptx3 init-exposure-log` → ayar onayı + `ptx3 lock common` → D01–D10 için `ptx3 cv`.
CV ağırlık indirir ve eğitir; yetki olmadan başlatılmaz. §8.1'deki altı eksik karar beklemeden yazılabilir.
