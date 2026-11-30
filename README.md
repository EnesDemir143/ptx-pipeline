# ptx3 — PTX Aşama 3a / FD / 3b hattı

**Belgenin amacı:** `ptx-pipeline` hattının kurulumunu, çalıştırma sırasını ve her
adımın yetki durumunu tanımlamak.

**Güncelleme amacı (30 Kasım 2026):** Kodun `G0_blur`/Kapı-R kontrolünden
arındırılmasını ve 30 Kasım kilit/kurtarma sertleştirmelerinin
(`xai_lock_record.json`, FD `.inprogress`/`--recover-crashed`, koşullu aday
`round1` bağı, oturum kapsamlı ağsız-model test kuralı) belgelenmesini işlemek;
bayat yol, sürüm ve test-kapsamı ifadelerini düzeltmek.

**Güncel durum:** B/Aşama-3 E5'i değerlendirmez; E5 yalnız A/stage-1 tarihsel kaydındadır. E2 18.000
görüntülük `vindr_wide` kohortudur ve resmî-test görünümü aynı tahminlerin `split == "test"` alt
kümesidir (ayrı `vindr_test` çıkarımı yoktur). FD checkpoint kimliği, CV kaydı/fold bağı ve hash zinciri,
sınıflandırma collate'i ve LayerCAM L adayı denetimleri bu belgede kayıtlıdır. E1–E4 tahmini artık
kilitli analiz planlarını ve kilitli `configs/xai.yaml`'ı ister; her tahmin kohortuna ait write-once
`<kohort>_prediction_record_<run_id>_<img_size>.json` ve kilitli `metrics.json` bırakır. **Bu belge güncel ağacın
test, build, eğitim veya çıkarım sonucunu bildirmez; burada anılan `206 passed` kaydı tarihseldir**
(stage2 `bda734d` ağacı; `docs/uygulama-raporu.md` §1) ve güncel ağacın doğrulaması bu belgenin kapsamı
dışındadır.

`sharpness-matters` deposunun `stage2-corrected` dalını (B = düzeltilmiş baseline)
**editable yol bağımlılığı** olarak içe aktaran kendi hattımız. Bu paket yalnız kod ve
taslak ayar üretir: **eğitim, ağırlık indirme, E1–E4 çıkarımı ve XAI koşuları bu
belgedeki komutlarla ayrı yetki verilmeden çalıştırılmaz** (protokol §13.1). E5 B'nin
değerlendirme satırı değildir (25 Kasım 2026 kararı; ayrıntı: `docs/uygulama-raporu.md`).

Klasörler: `configs/` (ortak + aday + seed + XAI ayarları), `src/ptx3/` (kod),
`tests/` (ağsız, `pretrained=False`), `runs/`, `outputs/`, `logs/` (kod üretir, git'e
girmez).

## 1. Kurulum

Stage-2 klonunun güncel olması gerekir (`bda734d` veya sonrası): bu hat manifestleri
(`siim_folds.csv`, `siim_holdout.csv`, `ptx498_cohort.csv`, `chexlocalize_*.csv`)
oradan okur; editable kurulum `frozen.manifest_dir()` çözümü için **zorunludur**.
`stage2-corrected` dalının güncel ucu `6fcb843`'tür; E5 değerlendirmesinin (reference-like
ve E5-clean) B'den çıkarılması (`7a38e80`) ve E2 metninin 18.000 görüntülük kohorta
hizalanması (`a543879`) bu aralıktadır. E5 manifest üreticileri ve `reference_like*`
kayıtları stage2'de A'nın tarihsel kaydı olarak durur; B bunları değerlendirmez.

```bash
cd ptx-pipeline                           # bu deponun kökü
uv python install 3.8.20
uv sync --python 3.8.20 --extra dev     # testler için --extra dev
uv run python -c "import ptx3, sharpness_matters.ptx.corrected.frozen as f; print(f.manifest_dir())"
```

**Bu makinedeki stage2 yolu `../sharpness-matters-stage2`'dir.** `pyproject.toml`
editable kaynağı `../../ref-source-code/sharpness-matters` olarak gösterir; bu yol bu
makinede **çözülmez** (`ref-source-code` dizini yok). `pyproject.toml` bu belge
kapsamında değiştirilmemiştir; `uv sync`/`uv run` çalışmadan önce kaynak yolunun
`../sharpness-matters-stage2`'ye bağlanması gerekir. Yol bağlandığında son komut o
checkout'un `manifests` dizinini yazmalıdır.

Kilit dosyası stage-2 `uv.lock` tercih edilerek çözüldü; ancak bu ağaçta kurulu paket
sürümlerinin stage-2 `.venv` ile birebir aynı olduğu **doğrulanmadı** (bu `.venv`
içinde yalnız `_virtualenv*` var; `uv.lock` bu ağaçtaki kurulumu kanıtlamaz ve
`pyproject.toml`'daki editable stage2 yolu bu makinede çözülmüyor). Pin yükseltme
kararı ekip onayına bağlıdır.

## 2. Çalıştırma sırası

Her adımın **yetki** durumu yazılıdır. `[AYRI YETKİ]` = insan onayı olmadan
çalıştırılmaz (eğitim, ağırlık indirme, E1–E4 çıkarımı, XAI koşusu). Sıra koddaki
gerçek bağımlılıklardan türetilmiştir: analiz planı kilitli `xai.yaml`'ı, `xai.yaml`
kilidi OOF pilotunu, `predict` ise kilitli iki analiz planını ve kilitli `xai.yaml`'ı
ister.

1. **Exposure log'unu aç** — CV'den *önce* zorunlu, append-only (§7.1).
   ```bash
   uv run ptx3 init-exposure-log          # logs/e1_exposure.jsonl
   ```
2. **Ortak ayarları onayla ve kilitle** — `configs/common.yaml` içindeki TASLAK değerler
   ekip tarafından onaylanır (`status: approved`), sonra kilitlenir. Kilitli ve sonradan
   değişmemiş ayar olmadan `cv` çalışmaz.
   ```bash
   uv run ptx3 lock common
   ```
3. **Aday tablosunu kilitle** — D01–D10'un SHA-256 listesi write-once
   `configs/candidates.lock.json` olarak yazılır. `ptx3 cv`, aday dosyasının kilitten
   sonra değişmediğini bu tabloyla doğrular; `select` de `run_meta.json`'daki
   `candidate_sha256` değerini aynı tabloyla karşılaştırır. `deviations` yalnız D10 ve
   ondan türeyen D13'te kaydedilebilir; izinli alanlar
   `input.normalization`, `train.batch_size`, `train.precision`,
   `train.accumulate_grad_batches` ile sınırlıdır.
   ```bash
   uv run ptx3 lock candidates
   ```
4. **[AYRI YETKİ] Aday CV'leri** — D01–D10 (onaylanan sırayla; pretrained ağırlık
   indirir ve eğitir):
   ```bash
   uv run ptx3 cv --candidate configs/candidates/D01.yaml
   # ... D10'a kadar
   ```
   Çıktı: `runs/cv/<id>/<id>_512_logs/{cv_record.json,run_meta.json,oof_predictions.csv}`.
   Tamamlanmış bir CV sessizce tekrar koşmaz (kayıt varsa hata verir). `run_meta.json`
   `init_weights_sha256` (yalnız ImageNet gövdesi) ve `pretrained_tag` alanlarını taşır;
   aynı adayın fold'ları aynı başlangıç ağırlığıyla başlamalıdır, aksi hâlde CV yazılmaz.
5. **1. tur seçim** — D01–D10 sıralanır, §8.4.4 açılış kuralları D11–D13'ü üretir:
   ```bash
   uv run ptx3 select round1              # runs/selection/round1.json
   ```
6. Açılan aday(lar) varsa **[AYRI YETKİ]** onların CV'si (yalnız
   `configs/candidates/generated/` altından). Koşullu D11–D13 için kilitli
   `round1.json` zorunludur (`--round1`; varsayılan `runs/selection/round1.json`);
   adayın `opened` listesinde olması ve dosyasının içeriğinin `generated_configs`'ta
   kayıtlı dosyayla aynı olması eğitimden önce doğrulanır. Sınırlama: `round1.json` üretilen
   config'in **yolunu** kaydeder, hash'ini değil; `cv` dosyayı eğitim anındaki
   hâliyle hash'ler, `select final` ise eğitimde kaydedilen `candidate_sha256` ile
   güncel dosyayı karşılaştırır. Bu yüzden `round1` ile `cv` arasında yerinde
   yapılan bir düzenleme hiçbir aşamada yakalanmaz; `cv` sonrası düzenleme ancak
   `select final`'da yakalanır:
   ```bash
   uv run ptx3 cv --candidate configs/candidates/generated/D11.yaml \
     --round1 runs/selection/round1.json
   ```
7. **Final seçim** — `E_FD = ceil(mean(best_epoch))`, `tau` ve **tek** FD seed'i kilitli
   `fd_seeds.yaml`'dan gelir (`seeds` listesi tam olarak bir eleman içermelidir; çok seed'li
   liste reddedilir). `configs/fd_seeds.yaml`'daki seed **11** bir **aday değerdir** ve ekip
   onayıyla kilitlenir. `fd_plan.json` yazılır **ve kilitlenir**. Plan kazananın
   `init_weights_sha256` ve `pretrained_tag` değerlerini kilitli `run_meta.json`'dan okur
   ve içine yazar:
   ```bash
   uv run ptx3 lock seeds                 # fd_seeds.yaml, ekip onayı sonrası
   uv run ptx3 select final               # runs/selection/fd_plan.json (+ .sha256)
   ```
8. **[AYRI YETKİ] FD eğitimi** — kazanan tarif, 9.607 geliştirme görüntüsünün tamamı,
   tek seed (eğitir; EMA varsa FD ölçekli decay kullanılır). Eğitimden **önce** planın
   `winner_record` dosyası yeniden hash'lenir ve `winner_record_sha256` ile
   karşılaştırılır; planın `init_weights_sha256`/`pretrained_tag` değerleri kazananın
   kilitli `run_meta.json`'uyla ve FD modelinin başlangıç gövdesiyle eşleşmelidir. Alan
   yoksa veya uyuşmazsa açık hata verilir, çıktı dizini oluşmaz. `fd_record.json` bu
   bağları taşır. Her FD koşusu seed dizinini `<out>.inprogress` işaret dosyasıyla
   sahiplenir (pid/host/UTC/seed); başarıdan sonra işaret silinir, istisnada **kalır**.
   İşaret varken normal başlatım reddedilir. Açık `--recover-crashed` bayrağıyla yarım
   dizin `<out>.crashed-<UTC>` ve işaret `<out>.inprogress.crashed-<UTC>` adına
   taşınır, aynı seed yeniden eğitilir; taşınan deneme `fd_record.json`'daki
   `recovered_attempts` listesine (`moved_to`, `marker`, `had_final_ckpt`,
   `final_ckpt_sha256`) yazılır. `fd_record.json` varsa seed bayrakla da yeniden
   eğitilmez. Protokol §13.1 başarısız denemelerin kaydını ister ve §5.4 FD'nin tek kez
   eğitildiğini söyler; yeniden eğitim davranışını **tanımlamaz**. Bu davranış kodda
   uygulanır, protokolde açık maddedir.
   ```bash
   uv run ptx3 fd --seed 11
   ```
   Çıktı: `runs/fd/<winner>/seed_11/{final.ckpt,fd_record.json}`.
9. **[AYRI YETKİ] OOF XAI pilotu** — kazananın 5 fold checkpoint'i; her GT-pozitif
   görüntü **yalnız kendi val fold'unun** modeliyle açıklanır; B kapısı ortalama maskesi
   fold dışındakilerden hesaplanır (sızıntı yok). Çıktı `outputs/xai_oof/<winner>/`:
   `localization.csv` (her satırda `image_id`, `fold`, `threshold`), `faithfulness.csv`,
   `divergence.csv`, `identity.json`, `sanity.json`, `area_tertiles.json`, `maps/<image_id>.npz` (görüntü başına; toplu
   npz belleğe sığmadığı için tek tek yazılır). ROAD imputasyon gürültüsü
   `xai.yaml`'daki `road.seed` taban seed'i, `image_id` ve yüzdelik dilimden
   türetilir ve kullanılan taban seed `summary.json`'da `road_seed` olarak yazılır;
   `faithfulness.csv`'deki `seed` kolonu ROAD'ın seed'i DEĞİLDİR (OOF'ta bootstrap,
   finalde FD seed'i).
   ```bash
   uv run ptx3 xai oof                    # (--no-faithfulness yalnız duman testi için)
   # duyarlılık karşılaştırması: --geometry full_extent|center_aligned (adım 10)
   ```
10. **`xai.yaml`'ı doldur ve kilitle** — pilot çıktısından `selected.*`, `margins.*`,
    `divergence_min_fraction`, `area_tertiles` yazılır, `status: approved` yapılır. Null
    alan varken kilit **reddeder** ve eksik alanları adlarıyla söyler. Kilit ZORUNLU
    `--oof-dir` ister: o dizindeki `summary.json`'un `geometry` değeri ile
    `selected.geometry` eşit ve geçerli bir kural olmalıdır (`center_aligned` ↔
    `full_extent`); kilide giren OOF dizini seçilen kuralla koşulmuş olmalıdır. Kilit
    ayrıca pilotun `faithfulness` değerinin `true` olmasını, pilotun `winner` değerinin
    kilitli `fd_plan.json` kazananıyla eşit olmasını ve `selected.l_option`,
    `selected.cam_threshold` değerlerinin pilotun kaydettiği listelerde bulunmasını
    zorlar. `--fd-plan` varsayılan
    `runs/selection/fd_plan.json`'dur ve kilitli olmalıdır.
    Pilot `summary.json`'a kanonik bir `settings` bloğu yazar (road seed/yüzdelikler,
    deletion, `identity_rtol`, sanity, bootstrap, füzyon katmanları,
    `cv_record_sha256`); kilit bunları `xai.yaml` ve `fd_plan.json` ile karşılaştırır,
    `area_tertiles` değerini pilotun `area_tertiles.json` sınırlarıyla eşler. Kilit
    başarılı olduğunda `xai.yaml`'ın yanına write-once `xai_lock_record.json` yazılır
    (`pilot_summary_sha256`, `fd_plan_sha256`, `winner`, `xai_yaml_sha256` ve
    `settings`); bu kaydı taşımayan eski kilitler final XAI tarafından reddedilir.
    `G0_blur` kontrolü ve Kapı-R 30 Kasım 2026'da kaldırıldı; `xai.yaml` şeması
    `blur_sigmas_px`, `selected.blur_sigma_px` ve `margins.delta_R` gibi anahtarları
    bilinmeyen anahtar olarak reddeder. L kolunun kapıları B, S, F ve lokalizasyondur
    (AUPRC üstünlüğü, marj `δ_L`).
    Varsayılan kural, ağ aritmetiğinden türeyen **`center_aligned`**'dır
    (`configs/xai.yaml` `geometry.head_conv`; head_conv 2×2 stride-1 pad-0, merkez
    ≈ `(i+1)·32` px). `full_extent` kodda kalır ve yalnız duyarlılık karşılaştırması
    için kullanılır. `ptx3 xai oof --geometry <kural>` yalnız o koşu için config
    değerini geçersiz kılar; config dosyası değişmez ve kullanılan kural
    `summary.json`'a yazılır. İki kuralı karşılaştırma:
    ```bash
    uv run ptx3 xai oof --geometry full_extent --out-dir outputs/xai_oof/<winner>_full_extent
    uv run ptx3 xai oof --geometry center_aligned --out-dir outputs/xai_oof/<winner>
    ```
    "Fark küçük/büyük" için sayısal eşik **tanımlanmamıştır** (açık karar); fark
    küçükse türetilmiş `center_aligned` kuralında kalınır, büyükse karar ekibindir.
    **Sınırlılık:** LayerCAM kazancının basit uzamsal yumuşatmayla açıklanıp
    açıklanamayacağı bu çalışmada sınanmamıştır.
    `selected.l_option` en az bir backbone'un
    `l_candidates` listesinde kayıtlı olmalıdır; kayıtlı olmayan bir katman adı kilidi
    reddeder. Kazananın backbone'una üyelik hem `report plan` hem final XAI tarafından,
    reçetedeki backbone'a göre denetlenir:
    ```bash
    uv run ptx3 xai lock --oof-dir outputs/xai_oof/<winner> \
      [--fd-plan runs/selection/fd_plan.json]   # `ptx3 lock xai` aynı komuttur
    ```
11. **Analiz planlarını ÖN-KAYDET + insan kilidi** — planlar **hiçbir tahmin/XAI çıktısı
    yokken** yazılır: her giriş yolu adlandırma kuralından üretilir; tek girdiler
    **kilitli** `runs/selection/fd_plan.json` (kazanan + onaylı tek seed) ve **kilitli**
    `configs/xai.yaml`'dır (`selected.l_option`, `selected.cam_threshold`). Bu yüzden
    plan, adım 10'daki `xai lock`'tan **sonra**
    yazılır. Komut iki dosya yazar ve **kilitlemez**; kilitleme ayrı insan adımıdır.
    Hedef FD tahmin CSV'si veya XAI CSV'si zaten varsa plan **reddedilir** (ön-kayıt
    geçersiz olur); yalnız B baseline CSV'leri önceden var olabilir:
    ```bash
    uv run ptx3 report plan \
      --baseline-dir outputs/predictions/<B_run> \
      --fd-pred-root outputs/predictions \
      --xai-root outputs/xai_final \
      --out runs/selection/analysis_plan.json
      # -> analysis_plan.json (sınıflandırma + lokalizasyon)
      # -> analysis_plan_h.json (yalnız HiResCAM-G0 faithfulness)
    uv run python -m sharpness_matters.ptx.corrected.analysis lock runs/selection/analysis_plan.json
    uv run python -m sharpness_matters.ptx.corrected.analysis lock runs/selection/analysis_plan_h.json
    ```
    FD tahmin yolu `<fd_pred_root>/<run_id>/<cohort>pred_<run_id>_512_ids.csv` olarak
    kurulur; `run_id` varsayılan `--run-id-template "fd_{winner}_seed{seed}"` ile üretilir,
    yani 12. adımda `--run-id fd_<winner>_seed11` kullanılmalıdır (farklı bir şablon
    seçilirse `--run-id-template` de aynı olmalı). Var olmayan girdi planı engellemez;
    onları stage-2 `run_plan` reddeder (kayıtlı karşılaştırma asla düşürülmez).
    HiResCAM planının ayrı olmasının nedeni: kimlik denetimi başarısız bir seed
    `hirescam.csv` üretmez, böylece yalnız bu plan durur (H4-H "sınanmadı" olarak
    raporlanır) ve sınıflandırma/lokalizasyon aileleri etkilenmez.
    E2 resmî test ailesi (`e2_official_test_subset`) ayrı bir tahmin dosyası okumaz:
    `e2_main` (`label`) / `e2_label_any` (`label_any`) ile **aynı**
    `vindr_widepred_*.csv` dosyalarını `cohort.where: {"split": "test"}` süzgeciyle
    kullanır; süzgeç iki tarafa da uygulanır ve ayrı bir `vindr_test` çıkarımı yoktur.
    Eski aile adları (`e2wide_main`, `e2wide_sensitivity`, `e2_classification`) yalnız
    tarihçede kalır.
12. **[AYRI YETKİ] Kilitli değerlendirme satırları (E1–E4)** — tek model (FD seed).
    Kohort açılmadan ve checkpoint yüklenmeden **önce** kilitli ana analiz planı,
    `_h` kardeşi ve kilitli `configs/xai.yaml` doğrulanır (`--analysis-plan` /
    `--xai-config` yalnız varsayılan yolu değiştirir); sınıflandırma kohortunda ana plan
    bu koşunun tam CSV yolunu kaydetmiş olmalıdır. `run_id`, `fd_record.json`'daki
    kazanan/seed ile `format_run_id(run_id_template, winner, seed)` sonucuna **eşit**
    olmalıdır. Holdout için `--seen-by` zorunludur; exposure log'a modelden önce
    `event: "start"`, koşu bitince CSV/metrics hash'leriyle `event: "complete"` satırı
    yazılır. Tahmin CSV'si ve `metrics.json` **bir kez** yazılır ve kilitlenir; her
    kohort ayrıca write-once `<kohort>_prediction_record_<run_id>_<img_size>.json`
    bırakır (checkpoint,
    `fd_record`, reçete, kohort manifesti, CSV/metrics hash'leri, pipeline/stage2
    commit'leri ve ortam bilgisi). Aynı `run_id` altında her kohort kendi dosyalarını
    yazar; o kohortun CSV, metrics veya kayıt dosyalarından biri ya da `.sha256`
    kardeşi zaten varsa koşu kohort açılmadan ve `start` satırı yazılmadan reddedilir:
    ```bash
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort holdout --run-id fd_<winner>_seed11 --seen-by "AD SOYAD"
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort vindr_wide --run-id fd_<winner>_seed11   # E2: 18.000 görüntü
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort chexlocalize --run-id fd_<winner>_seed11
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort ptx498 --run-id fd_<winner>_seed11
    ```
    Cohortlar: `holdout` (E1), `vindr_wide` (E2; resmî test görünümü aynı CSV'den
    `split == "test"` ile türetilir), `chexlocalize` (E4), `ptx498` (E3). E5 bu
    hattın değerlendirme satırı değildir (A kaydı). `fd_record.json` checkpoint ile
    aynı dizinde **ve kilitli** olmalıdır (`fd_record.json.sha256` eşleşmeli; kayıt
    yalnız checkpoint'in dizininden okunur, argümanla değiştirilemez). Kayıt
    checkpoint'i adlandırmıyorsa, `checkpoint_sha256` dosyanın özetiyle,
    `recipe_sha256` kullanılan reçeteyle, `winner`/`tau` ise eğitim kaydıyla
    uyuşmuyorsa tahmin cohort kurulmadan reddedilir. Holdout'ta CV kaydı bir kez
    baytlarıyla okunur ve kilitli `fd_record["winner_record_sha256"]` ile
    eşleşmezse tahmin reddedilir; bu alanları taşımayan eski plan/kayıt kabul edilmez.
    Sınıflandırma loader'ı stage-2
    `classification_collate`'ini kullanır; VinDr'nin tensör maskesi ile PTX-498'ün
    yerel ızgara maskesi aynı batch'e girmez. Her tahmin koşusu
    `<cohort>_metrics_<run_id>_<img_size>.json` yazar: iki-sınıflı kohortlarda tau
    eşiğinde `tp, fp, fn, tn`, Clopper–Pearson %95 `sensitivity_ci`/`specificity_ci`
    ve ikinci çalışma noktası `threshold_0_5`; `ptx498`'de yalnız pozitif sınıf
    (`threshold, tp, fn, sensitivity, sensitivity_ci`); `vindr_wide`'da ayrıca
    `label_any` bloğu. Aynı koşu dizinine kohort başına write-once
    `<cohort>_prediction_record_<run_id>_<img_size>.json` de yazılır. Kalibrasyon ve
    çıkarım/XAI süre-bellek alanları henüz yoktur.
13. **[AYRI YETKİ] Final XAI** — kohort, maske veya checkpoint okunmadan önce kilitli
    ana analiz planı, `_h` kardeşi ve kilitli `configs/xai.yaml` (yanında
    `xai_lock_record.json` ile) doğrulanır. Kilitli `fd_plan.json` ve seed'in kilitli
    `fd_record.json`'u zorunludur; seed kaydının `winner_record_sha256` değeri planınkiyle,
    kilit kaydının `fd_plan_sha256` değeri kullanılan planla, `xai_yaml_sha256` değeri
    kilitli `xai.yaml` ile, `winner` değeri de planın kazananıyla eşleşmelidir. `--seed`/`--seeds`
    yinelenen değerler ayıklandıktan sonra **tek** seed olmalı ve planın onaylı seed'i
    olmalıdır; çok seed'li liste reddedilir. `--plan` varsayılan
    `<fd-root>/../selection/fd_plan.json`'dur. `summary.json`, kullanılan `xai.yaml`'ın
    SHA-256'sını (`xai_sha256`) ve planın SHA-256'sını taşır. `--no-faithfulness` yalnız
    kilitli planın kaydettiği XAI köklerinin (varsayılan `outputs/xai_final` dahil)
    **dışında** açık bir `--out-dir` verilirse
    kabul edilir; HiResCAM planını koşacaksanız kullanılmaz, çünkü boş kolonları stage-2
    `_numeric_column` reddeder. Kimlik denetimi
    başarısız olan seed `h_identity: not_tested` olarak kaydedilir ve koşu durmaz (o
    seed'in HiResCAM CSV'si yazılmaz). `selected.l_option` yalnız
    `l_candidates.<backbone>` içinde kayıtlı bir aday olabilir; kayıtlı olmayan bir
    katman adı (ör. ağda var olan `features.denseblock4`) cohort veya checkpoint
    yüklenmeden reddedilir. `selected.geometry` de plan, cohort, maske veya checkpoint
    okunmadan önce geçerli bir kural olarak doğrulanır. Çıktılar **write-once**:
    `seed_<s>/summary.json` varsa koşu reddeder, her CSV'nin yanına `.sha256` yazılır.
    ```bash
    uv run ptx3 xai final --seed 11    # outputs/xai_final/seed_11/
    ```
14. **Stage-2 analizi** — planlar ve girdileri hazır olduktan sonra iki plan ayrı ayrı
    koşulur:
    ```bash
    uv run python -m sharpness_matters.ptx.corrected.analysis run runs/selection/analysis_plan.json \
      --out-dir outputs/analysis
    uv run python -m sharpness_matters.ptx.corrected.analysis run runs/selection/analysis_plan_h.json \
      --out-dir outputs/analysis_h
    ```
    `ptx3 report seeds` komutu mevcuttur ama tek seed'de stage-2 planının eşli ΔAUC'sini
    tekrarladığı için iş akışında gereksizdir.
    Stage-2 her aile için bir CSV yazar ve CSV'de **karşılaştırma başına bir satır**
    bulunur; bu bir tahmin dosyası değil, sonuç tablosudur (`comparison_id`, `n`,
    `estimate`, `ci_low`, `ci_high`, `p_raw`, `p_bh`, `reject` vb.).
    `outputs/analysis/e2_official_test_subset.csv` tek satırlık sonuç tablosudur ve
    `n` değeri 3.000 resmî test görüntüsüdür; `e2_main.csv` ve `e2_label_any.csv`
    aynı geniş kohortun 18.000 görüntüsünü kullanır. E2 ailelerinde `p_raw`/`p_bh`/
    `reject` kolonları **betimseldir**; stage-2 şemasında karar-dışı kip olmadığından
    E2 için "anlamlı/anlamsız" dili kurulmaz (protokol §11.2). BH her ailede tek
    karşılaştırma için çalışır (`m = 1`, `p_bh = p_raw`).

## 3. Notlar

- Testler ağ kullanmaz: `tests/conftest.py`'deki `timm.create_model` yaması **oturum
  kapsamlıdır** (`autouse`, session scope) ve her modeli `pretrained=False` ile kurar;
  bu kapsamı `tests/test_conftest_guard.py` korur. `@pytest.mark.real_data` kapısı
  yalnız SIIM kökünü (`cfg.ptx.siim_acr.root_dir`) kontrol eder; stage2 `config.yaml`
  macOS yolu gösterdiğinden bu makinede 6 `real_data` testinin hepsi atlanır. SIIM
  mevcut ama PTX-498/CheXlocalize yoksa testler atlanmaz, **başarısız olur**;
  `pyproject.toml` marker açıklamasındaki "skipped when absent" bu kapsamı tam
  yansıtmaz. Bu belge güncel ağacın test sonucunu bildirmez; burada anılan
  tarihsel `206 passed` kaydı stage2 `bda734d` ağacındayken alınmıştır ve 26, 29 ve 30 Kasım
  değişikliklerinden sonraki güncel ağacın sonucu değildir (bkz.
  `docs/uygulama-raporu.md` §1).
- Kilitler `<dosya>.sha256` konvansiyonunu kullanır (stage-2 ile aynı); kilitli ayar
  değişirse `require_locked` hata verir, sessiz yeniden koşu yoktur. `write_once_json`
  boş bir `.sha256` dosyasını ve kaydı silinmiş sarkık bir `.sha256`'yı reddeder;
  aynı içerik yeniden yazılırsa yalnız eksik hash tamamlanır.
- `cv` her `run_meta.json`'a `cv_record.json`'un bayt özetini (`cv_record_sha256`) ve
  kullandığı fold manifestini (`fold_manifest_sha256`, `fold_manifest_path`) yazar.
  `select round1` sıralamadan önce bu bağı ve bütün adayların aynı fold manifestini
  kullandığını doğrular, aday→`cv_record_sha256` eşlemesini `round1.json`'a yazar.
  `select final` kayıtları yeniden okuyup round1'deki hash'lerle eşitliği zorlar ve
  `fd_plan.json`'a kazanan için `winner_record_sha256`, tüm adaylar için
  `cv_runs_sha256` eşlemesini yazar; ayrıca `round1.json`'un kilitli olmasını ve açılan
  adayların yalnız D11–D13'ten gelmesini ister. `ptx3 fd` eğitimden önce planın
  `winner_record` dosyasını yeniden hash'leyip `winner_record_sha256` ile karşılaştırır
  (uyuşmazlık/eksiklik açık hata; çıktı dizini oluşmaz), planın
  `init_weights_sha256`/`pretrained_tag` değerlerini kazananın kilitli
  `run_meta.json`'uyla ve FD modelinin başlangıç gövdesiyle eşler ve `fd_record.json`'a
  yazar; `ptx3 predict` holdout'ta CV kaydını bir kez baytlarıyla okuyup kilitli
  `winner_record_sha256` ile karşılaştırır. Kayıt sonradan düzenlenmişse, fold
  manifesti değişmişse veya alanları taşımayan eski bir plan/kayıt verilmişse işlem
  reddedilir. `init_weights_sha256` yalnız ImageNet gövdesini hash'ler; baş rastgele
  başlatıldığı için hash'e girmez. `init_weights_sha256`/`pretrained_tag` taşımayan eski
  bir CV `run_meta.json`'u (bu alanlar eklenmeden önce koşulmuş) FD tarafından
  reddedilir; kazanan adayın CV'si yeniden koşulmalıdır (henüz hiç koşu yok).
- `xai lock` yalnız `status: approved` **ve** bütün OOF-sonrası alanlar doluyken çalışır;
  zorunlu `--oof-dir` altındaki `summary.json`'un `geometry` değeri
  `selected.geometry` ile eşleşmeli ve geçerli bir kural olmalıdır; `selected.l_option`
  en az bir `l_candidates` listesinde kayıtlı olmalıdır. Kilit ayrıca pilotun
  `faithfulness` değerini, pilot/kazanan eşitliğini ve seçilen eşik/L değerlerinin
  pilotta kayıtlı olmasını zorlar; pilotun `settings` bloğunu ve
  `area_tertiles.json` sınırlarını `xai.yaml`/`fd_plan.json` ile karşılaştırır.
  Başarılı kilit `xai_lock_record.json`'ı write-once yazar; kaydı olmayan eski
  kilitler final XAI tarafından reddedilir.
- `report plan` çıktısı yalnız adlandırma kurallarına dayanır: plan, E1-E4 ve final-XAI
  çıktıları üretilmeden önce yazılıp kilitlenir (ön-kayıt); `--cam-threshold` gibi bir
  geçersiz kılma yoktur, eşik kilitli `xai.yaml`'dan gelir. Plan, hedef FD/XAI
  CSV'lerinden biri zaten varsa yazılmaz.
- `random_pair_ssim` tembel bir indeks üzerinden yalnız örneklenen çiftleri okur; OOF
  pilotunda tüm GT-ızgara haritalarını bellekte tutan ~8,4 GiB'lik liste kalktı.
  Gerçek pilotun tepe belleği **ölçülmedi**.
- **Veri durumu (26 Kasım 2026):** VinDr DICOM'ları bu makinede mevcut (15.000 train +
  3.000 test, `../datasets/vinbigdata-chest-xray-abnormalities-detection`); train/test
  anotasyonları ve `image_labels_test.csv` de
  `../datasets/AP-20261124T092159Z-1-004/AP/vindr-cxr/annotations` altında mevcut.
  Ancak E2'nin tek girdisi olan `vindr_wide.csv` manifesti (`.sha256` ve `.record.json`
  eşlikleriyle) henüz donmamıştır ve stage2 `config.yaml` veri yolları yazarın macOS
  yollarıdır; bu yüzden E2 çıkarımı hâlâ koşulamaz. Gerçek koşudan önce manifest
  donmalı ve veri kökleri yerelleştirilmelidir.
