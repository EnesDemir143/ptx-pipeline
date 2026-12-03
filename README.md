# ptx3 — PTX Aşama 3a / FD / 3b hattı

**Belgenin amacı:** `ptx-pipeline` hattının kurulumunu, çalıştırma sırasını ve her
adımın yetki durumunu tanımlamak.

**Güncelleme amacı (3 Aralık 2026):** 3 Aralık 2026'da uygulanan inceleme
düzeltmelerinin (`cohort-audit`/`verify-cohort-audit`, `oof_completion.json` zinciri,
XAI maliyet kaydı, `p_adjusted`/`correction_applied`, E3↔E4 H koşulları, bootstrap
ön denetimi, eğitim tahmin tanısı, rastgele-sıra ROAD serisi ve
`ptx3.report.publication.publish_run`) kod durumunu belgelemek (§4). Açık kararlar
(A3, A4, A6, A8–A12) ve M §17 dosya adı düzeni kapatılmaz; kod hâlâ gerçek veriyle
uçtan uca koşulmadığı için hiçbir madde "doğrulandı" diye yazılmaz. Değişiklik öncesi
kopya: `README-yedek2-2026-12-03.md`.

**Güncel durum:** B/Aşama-3 E5'i değerlendirmez; E5 yalnız A/stage-1 tarihsel kaydındadır. E2 18.000
görüntülük `vindr_wide` kohortudur ve resmî-test görünümü aynı tahminlerin `split == "test"` alt
kümesidir (ayrı `vindr_test` çıkarımı yoktur). FD checkpoint kimliği, CV kaydı/fold bağı ve hash zinciri,
sınıflandırma collate'i ve LayerCAM L adayı denetimleri bu belgede kayıtlıdır. E1–E4 tahmini artık
kilitli analiz planlarını ve kilitli `configs/xai.yaml`'ı ister; her tahmin kohortuna ait write-once
`<kohort>_prediction_record_<run_id>_<img_size>.json` ve kilitli `metrics.json` bırakır. **Bu belge güncel ağacın
test, build, eğitim veya çıkarım sonucunu bildirmez; burada anılan `206 passed` kaydı tarihseldir**
(stage2 `bda734d` ağacı; `docs/uygulama-raporu.md` §1) ve güncel ağacın doğrulaması bu belgenin kapsamı
dışındadır.

**3 Aralık 2026 durumu (ayrıntı §4):** `configs/xai.yaml` CAM eşiklerini `{0,25; 0,50; 0,75}`
olarak sabitler (A7); `selected.cam_threshold` ve `divergence_min_fraction` alanları
kaldırılmıştır. Kod okumasıyla A5 (ROAD/deletion/insertion parametreleri), B1 (G0–HiResCAM
ayrışma özeti), B4 (ham CAM `.npz` kaydı), A1/A2 (kapı ailelerinin plan ön-kaydı) ve #9
(`cost_total` = gözlenen eğitim görüntüsü × 3 × F_fwd; `ptx3.cost` ölçüm aracı) için kod
bulundu. 3 Aralık'ta eklenen denetimler de kod okumasıyla belgelendi: kohort denetimi
(`cohort-audit`/`verify-cohort-audit`) ve `predict` öncesi `verify_existing_cohort_audit`;
OOF tamamlanma kaydı `oof_completion.json`; XAI süre/bellek kaydı; analiz çıktısında
`p_adjusted`+`correction_applied`; XAI maliyet alt kümesinin manifest hash'i ve ayrı
`id_digest`'i; rastgele-sıra ROAD serisi. Bunların **hiçbirinin test/çalışma sonucu bu
belgede bildirilmez** ve XAI entegrasyonu tamamlandı diye **iddia edilmez**. S kapısı (A3),
marjlar (A4), K4 (A6), geometri/L tensörü (A8), kalibrasyon (A9), vaka seçimi (A10), E1
karar kuralı (A11) ve E2 ikinci etiket seti (A12) açıktır; ayrıntı §4.3–§4.4'tedir.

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

**Bu makinedeki stage2 yolu `../sharpness-matters-stage2`'dir** (dizin mevcut, dal
`stage2-corrected`; çalışma ağacında commit edilmemiş değişiklikler var, ör. `analysis.py`).
`pyproject.toml` ve `uv.lock` editable kaynağını bu çalışma ağacında
`../sharpness-matters-stage2` olarak gösterir (2 Aralık 2026 itibarıyla; eski değer
`../../ref-source-code/sharpness-matters` idi ve çözülmüyordu). Bu değişiklik
commit edilmemiştir. `uv sync`/`uv run` bu belge için **çalıştırılmadı**; son komutun
`manifests` dizinini yazdığı doğrulanmadı.

Kilit dosyası `uv.lock`'un bu ağaçtaki kurulumu kanıtlamadığı ve kurulu paket
sürümlerinin birebir aynı olduğu **doğrulanmadığı** için pin yükseltme kararı ekip
onayına bağlıdır. 3 Aralık 2026'da `../sharpness-matters-stage2/.venv` dizini artık
**mevcuttur** (önceki "yok" kaydı bayatlamıştır); bu, kurulumun bu ağaçla uyumlu
olduğunu kanıtlamaz ve `uv sync` bu belge için yine çalıştırılmamıştır.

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
   OOF çıktısı son olarak write-once `oof_completion.json` (+ `.sha256`) yazar; bu kayıt
   `oof_predictions.csv`, τ ızgarası ve OOF özetinin SHA-256'larını ve kilitli τ'yu bağlar.
   `select.load_run` ve stage-2 baseline değerlendirmesi `verify_oof_artifacts` ile kaydı
   ve artefakt baytlarını yeniden doğrular; eksik/kilitsiz/değişmiş kayıt sıralamaya
   girmez. `run_meta.json` ayrıca M §15.6 tanı kaydını taşır: her fold'un geri yüklenen
   en iyi checkpoint'inin artırmasız fold-train tahminleri
   `trainpred_<id>_512_ids.csv` (`image_id,label,prob,fold,checkpoint`), τ ve 0,5
   eşiklerinde eğitim metrik blokları. Bu tanı seçime, eşiğe ve erken durdurmaya girmez;
   tanı adımı başarısız olursa CV kaydı ayakta kalır ve `run_meta.json` durumu açıkça
   `failed` yazar.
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
   Çıktı: `runs/fd/<winner>/seed_11/{final.ckpt,fd_record.json}`. FD, son checkpoint
   üzerinde aynı artırmasız geliştirme bölmesinden M §15.6 tanısını da yazar:
   `trainpred_fd_<winner>_seed_<s>_512_ids.csv` (`image_id,label,prob,fold,checkpoint`;
   FD'de `fold` yoktur) ve `fd_record.json` içinde kilitli τ ile 0,5 eşiğinde eğitim
   metrik blokları. Bu tanı seçime girmez; τ burada yalnız tanı olarak raporlanır.
9. **[AYRI YETKİ] OOF XAI pilotu** — kazananın 5 fold checkpoint'i; her GT-pozitif
   görüntü **yalnız kendi val fold'unun** modeliyle açıklanır; B kapısı ortalama maskesi
   fold dışındakilerden hesaplanır (sızıntı yok). Çıktı `outputs/xai_oof/<winner>/`:
   `localization.csv` (her satırda `image_id`, `fold`, `threshold`), `faithfulness.csv`,
   `divergence.csv`, `identity.json`, `sanity.json`, `area_tertiles.json`, `maps/<image_id>.npz` (görüntü başına; toplu
   npz belleğe sığmadığı için tek tek yazılır). ROAD imputasyon gürültüsü
   `xai.yaml`'daki `road.seed` taban seed'i, `image_id` ve yüzdelik dilimden
   türetilir ve kullanılan taban seed `summary.json`'da `road_seed` olarak yazılır;
   `faithfulness.csv`'deki `seed` kolonu ROAD'ın seed'i DEĞİLDİR (OOF'ta bootstrap,
   finalde FD seed'i). Tam (faithfulness'lı) pilot `outputs/xai_oof/<winner>/xai_cost.json`
   (+ `.sha256`) yazar; ölçüm, referans ve `status: "partial"` kuralları adım 13'teki
   final kaydıyla aynıdır; alt küme OOF'ta fold manifestinin, finalde kohort
   manifestinin gerçek dosya SHA-256'sı + sabit seed + `image_id`'den türetilir.
   ROAD'ın kendi rastgele-sıra kontrolü ayrı bir `random_road_*`
   serisidir (`random_road_morf`, `random_road_lerf` ve `*_full`/`*_curve`/`*_repeats`
   sütunları); A5/M §15.13 gereği en az 5 tekrar zorunludur ve 5'ten az tekrar
   reddedilir. Bu seri, deletion/insertion için korunan rastgele-sıra kontrollerinden
   ayrıdır ve karıştırılmaz.
   ```bash
   uv run ptx3 xai oof                    # (--no-faithfulness yalnız duman testi için)
   # duyarlılık karşılaştırması: --geometry full_extent|center_aligned (adım 10)
   ```
10. **`xai.yaml`'ı doldur ve kilitle** — pilot çıktısından `selected.l_option`,
    `selected.geometry`, `margins.*` ve `area_tertiles` yazılır (CAM eşiği seçilmez:
    eşikler A7 gereği sabittir; `selected.cam_threshold` ve `divergence_min_fraction`
    kaldırıldı), `status: approved` yapılır. Null
    alan varken kilit **reddeder** ve eksik alanları adlarıyla söyler. Kilit ZORUNLU
    `--oof-dir` ister: o dizindeki `summary.json`'un `geometry` değeri ile
    `selected.geometry` eşit ve geçerli bir kural olmalıdır (`center_aligned` ↔
    `full_extent`); kilide giren OOF dizini seçilen kuralla koşulmuş olmalıdır. Kilit
    ayrıca pilotun `faithfulness` değerinin `true` olmasını, pilotun `winner` değerinin
    kilitli `fd_plan.json` kazananıyla eşit olmasını, `selected.l_option` değerinin
    pilotun kaydettiği listede bulunmasını ve `xai.yaml` `thresholds` değerinin sabit A7
    kümesi olup pilotun kaydettiği eşiklerle eşleşmesini zorlar. `--fd-plan` varsayılan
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
    `configs/xai.yaml`'dır (`selected.l_option`, `selected.geometry`). Bu yüzden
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
    hattın değerlendirme satırı değildir (A kaydı). Kohort stage-2'den kurulacaksa,
    `build_cohort`'tan **önce** o kohortun dondurulmuş manifesti için önceden yazılmış
    denetim kaydı `verify_existing_cohort_audit` ile doğrulanır (üretmez/onarmaz;
    kayıt yoksa veya manifest baytları kayıttaki SHA-256 ile uyuşmazsa kohort
    açılmaz). Kayıt üretimi ve doğrulaması stage-2 CLI'sindedir:
    ```bash
    uv run python -m sharpness_matters.ptx.corrected.data_checks cohort-audit \
      --input <spec.json> --out reports/cohort_audit
    uv run python -m sharpness_matters.ptx.corrected.data_checks verify-cohort-audit \
      --cohort <ad> --manifest <manifest.csv>
    ```
    Kayıtlar `<audit_dir>/cohort_audit_<kohort>_<tarih>.json` olarak yazılır (M §17
    dosya adı düzeni hâlâ açıktır; bu ad geçicidir), manifest **dosya baytlarının**
    SHA-256'sını taşır. Kısmi hasta kimliği veya bilinmeyen karşı taraf kapsamı
    yüzünden boş kesişim `doğrulanamadı` diye raporlanır, `örtüşme yok` diye
    yazılmaz; gerçek ortak ID bulunursa `örtüşme bulundu`. `predict` ayrıca
    `--audit-dir` ile varsayılan `reports/cohort_audit` dışındaki dizini gösterir.
    `fd_record.json` checkpoint ile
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
    `label_any` bloğu ve aynı tahminlerin `split == "test"` satırlarından
    `subset_test` bloğu (AUROC/AUPRC/Brier + seeded aralıklar, τ/0,5 karışıklık
    hücreleri). Aynı koşu dizinine kohort başına write-once
    `<kohort>_prediction_record_<run_id>_<img_size>.json` de yazılır. Bootstrap
    parametreleri çalıştırmadan **önce** `validate_bootstrap_policy` ile doğrulanır
    (`--boot-n`, varsayılan 2000; `--boot-seed`, varsayılan 42; geçersiz değer
    kohort açılmadan hata verir) ve `metrics.json` `bootstrap` bloğunda `n`, `seed`,
    `n_used`, birim ve `auroc_unit: "image"` istisnasını taşır. τ ve 0,5 blokları aynı
    genişletilmiş karışıklık/eşik şemasını kullanır; baseline ve FD satırları ortaktır. E4'te hasta-kümeli
    bootstrap AUPRC/Brier ve eşik oranı aralıklarını üretir; tek-model AUROC aralığı
    görüntü düzeyinde kalır. **Kalibrasyon** ölçüsü olarak yalnız Brier vardır; eğim/kesişim
    gibi Brier ötesi kalibrasyon (A9) açık karardır. `predict` çıkarım süresi/tepe
    belleği yazmaz; XAI süre/tepe bellek kaydı `xai oof` ve `xai final` tam
    koşularında (adım 9 ve 13) vardır.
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
    uv run ptx3 xai final --seed 11 \
      --baseline-cv-root <stage2-ckpt-root>   # outputs/xai_final/seed_11/
    ```
    E3 (`ptx498`) faithfulness ile skorlanırken `--baseline-cv-root` **zorunludur**
    (yalnız `--no-faithfulness` duman koşusunda atlanabilir; örn. kök
    `<repo>/results/stage2/runs/ckpt/ptx_stage2`). Kod, `densenet/densenet_512_logs/cv_record.json`
    kaydını okur, tam olarak fold 0..4 ve `k_folds = 5` ister, her fold checkpoint'inin
    SHA-256'sını kayıtla karşılaştırır (başka makinenin yolu varsa dosya adı
    `checkpoints/fold_<k>/` altında aranır) ve her E3 görüntüsünün 5 fold G0 haritasını ayrı
    `baseline_cv/` imzalı arşivine yazar; arşiv ancak `baseline_cv.json` oluşunca tamdır.
    **Gerçek baseline model üretimi bu belge için koşulmadı** (kod okuması). Seed
    dizini `summary.json` olmadan varsa (yarım önceki koşu) kod onu otomatik taşımaz veya
    silmez, açık hata verir; dizini elle kenara alın veya yeni `--out-dir` kullanın.
    Tam (faithfulness'lı) koşu ayrıca `seed_<s>/xai_cost.json` (+ `.sha256`) yazar:
    yöntem başına süre ve **ölçüm penceresinin toplam tepe belleği** (artımlı değil;
    model ve girdiler dahil), `plain_inference` referansı aynı cihazda float32 ileri
    geçiş, `peak_delta_vs_plain_inference` iki ayrı ölçümün farkıdır ve negatif
    olabilir. Hata veren yöntem `failed` olarak işaretlenir ve diğerleri koşar; plain
    referans hata verirse üst düzey `status: "partial"`, bütün yöntemler başarısızsa
    `failed` olur. HiResCAM kimliği geçmezse H "not_tested", ortalama maske
    "not_measured" olarak yazılır. Alt küme, kohortun **gerçek dondurulmuş
    manifest dosyasının SHA-256'sı** + sabit seed + `image_id`'den türetilir; manifest
    hash'i yoksa yalnız seed kullanılır ve bu eksiklik kaydedilir. Seçilen sıranın
    kendi `id_digest`'i ayrıca kaydedilir ve manifest hash'i ID'lerden sentezlenmez. Duman koşusu (`--no-faithfulness`) maliyeti `status: "skipped"`
    olarak kaydeder. Bu kayıt gerçek donanımda **ölçülmedi**.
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
    `estimate`, `ci_low`, `ci_high`, `p_raw`, `p_adjusted`, `correction_applied`,
    `reject` vb.). `p_adjusted`, ailenin kayıtlı düzeltmesinden (`bh` veya `holm`)
    sonraki değerdir ve tek karşılaştırmalı ailede `p_raw`'a eşittir;
    `correction_applied` üretilen yöntemi adlandırır (`bh`, `holm` veya düzeltme
    uygulanmayan kapı ailesi/E4-XAI için `none`). Kapı satırları ayrıca
    `p_gate`/`lower_bound`/`decision` taşır ve `reject` kapı kararını tekrarlar.
    `outputs/analysis/e2_official_test_subset.csv` tek satırlık sonuç tablosudur ve
    `n` değeri 3.000 resmî test görüntüsüdür; `e2_main.csv` ve `e2_label_any.csv`
    aynı geniş kohortun 18.000 görüntüsünü kullanır. E2 ailelerinde `p_raw`/
    `p_adjusted`/`reject` kolonları **betimseldir**; stage-2 şemasında karar-dışı kip
    olmadığından E2 için "anlamlı/anlamsız" dili kurulmaz (protokol §11.2). BH her
    ailede tek karşılaştırma için çalışır (`m = 1`, `p_adjusted = p_raw`).
15. **Yayın tabloları/figürleri** — `ptx3.report.publication.publish_run` kayıtlı
    E1/E2/E3/E4 CSV/JSON artefaktlarından tablo ve figür verisini üretir; yeniden
    eğitmez, checkpoint skorlamaz ve kayıtlı çıkarım kararını yeniden hesaplamaz.
    Eksik girdi dosyayı ve onu yazan komutu adlarıyla hata olarak söyler; HiResCAM CSV'si
    yoksa "not_tested" yazar (sıfır değil). Kapı p-değerleri/marjları (A2/A4), S kuralı
    (A3), K4 köprüsü (A6), CAM geometrisi (A8), kalibrasyon (A9), Fig. 6 vaka seçimi
    (A10), E1 karar kuralı (A11) ve E2 ikinci etiket kapsamı (A12) **üretilmez**.
    Modülün şu an ayrı bir CLI komutu **yoktur**; `publish_run(...)` Python'dan
    çağrılır (argümanlar: B tahmin dizini, FD tahmin kökü, XAI kökü, seed, run_id,
    çıktı dizini):
    ```bash
    uv run python -c "from ptx3.report.publication import publish_run; \
      publish_run('outputs/predictions/<B_run>', 'outputs/predictions', \
      'outputs/xai_final', 11, 'fd_<winner>_seed11', 'outputs/publication')"
    ```
    `matplotlib` `pyproject.toml` bağımlılıklarında **bildirilmemiştir**
    (figürler için gereken import çalışma anında yapılır); figürsüz `figures=False`
    çağrısı bu bağımlılığı istemez. Bu modül gerçek artefaktlarla uçtan uca
    **koşulmadı**.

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

## 4. 2–3 Aralık 2026 kararları: kod durumu ve açık noktalar

**Kanıt düzeyi.** Bu bölüm kodun (`git` çalışma ağacı, 2–3 Aralık 2026) okunmasına dayanır.
Aşağıdaki "kodda var" ifadeleri bir yapının yazıldığını söyler; test, build, eğitim veya
çıkarım çalıştırılmadı ve sonucu bildirilmez. XAI entegrasyonu eşzamanlı sürdüğü ve final
runner'ın protokole uygunluğu ayrıca doğrulandığı için **entegrasyonun tamamlandığı iddia
edilmez**. Karar kaynağı: `enesin_attıkları/kalan-acik-maddeler-ve-cozumler-2026-12-01.md`;
çekinceler: `research/*-20261202.md`.

### 4.1 Onaylanan kararlar (A1, A2, A5, A7, B1, B4, #9)

| Karar | Kodda ne var | Çekince (bağımsız araştırma raporu) |
|---|---|---|
| A1/A2 kapı ailesi | `report plan`, her kapıyı (B, F, lokalizasyon; H ve L kolu) ayrı `saliency_gate` ailesi olarak ön-kaydeder: `alpha = 0,025` tek yönlü, `B = 10.000`, kollar arası düzeltme yok; ikincil metrikler PTX-498'de tek Holm ailesidir; E4-XAI (hasta birimi) yalnız güven aralığı verir. Marjlar sonlu ve ≥ 0 olmalı, negatif/sonlu olmayan değer reddedilir. Stage-2 `saliency_gate` ve `arms.csv`/`arms.json` (kol başına `pmax`, `conditional_on_s`) stage2 çalışma ağacında vardır (**commit edilmemiş**; Main bildirimine göre entegre edildi, bu belge için çalıştırılmadı). | Kollar arası düzeltmesizlik birleşim sınırından gelir (FWER ≤ 0,05); co-primary analojisi yalnız **kol içi** kapılar içindir. `p = (1+#)/(B+1)` biçimi Davison–Hinkley/North vd. ile uyumludur; ancak merkezlenmemiş eşli bootstrap sıfır altında üretilmediğinden bu **geçerli null p-değeri değil, birinci mertebe yaklaşık** bir kuyruk olasılığıdır (raporun yapay simülasyonunda tip-I hata 0,009–0,070). `p ≤ 0,025 ⇔ L > m` cebirsel bir tutarlılıktır, düzey kanıtı değil. |
| A5 sadakat | ROAD: 32×32 px atom ızgarası, birincil ROAD-MoRF silinen %{10..50} AOPC'si, ikincil %{10..90} eğrisi; deletion/insertion atom ızgarasında, insertion bulanık tuvalden; ≥5 rastgele-sıra tekrarı; seed'ler SHA-256 ile türetilir. | Yöntem iskeleti (ROAD, AOPC, deletion/insertion) literatürdendir; **ızgara boyutu, %10–50 penceresi, gürültü 0,01 (grad-cam 1.5.4 varsayılanı; ROAD makalesi σ=0,1), adım sayısı, ≥5 tekrar proje tercihidir**. "Yalnız etiket=1" K1 kohort tanımıdır, literatür gerekçesi yoktur. |
| A7 lokalizasyon | `thresholds` sabit `{0,25; 0,50; 0,75}` (`config.py` başka listeyi reddeder); `mIoU_3`, `mIoU@0,50` ve Dice (`2·IoU/(1+IoU)`) betimseldir, hiçbir kapıya girmez; CAM eşiği seçen alan yoktur. | Aynı üç eşik kümesi S13 (Kulkarni vd.) ile uyumludur; CheXlocalize eşiği Otsu/doğrulamada seçer, bu yüzden **yayımlanmış CheXlocalize mIoU değerleriyle sayısal kıyas yapılmaz**. mIoU/Dice "açıklama doğruluğu" değildir; Dice/IoU eşitliği maske düzeyindedir, ortalama sıralaması farklı olabilir. |
| B1 ayrışma | `xai/cams.py`: `relu(raw)` G0 ve HiResCAM arasında görüntü başına Pearson r; kontrast yoksa (`ptp ≤ 1e-6·max(1,max|m|)`) `NaN` (0 değil); `r ≥ 1−1e-6` "özdeş"; `f = n_farklı/n_tanımlı`, tek yönlü Clopper–Pearson alt sınırı; `f_lower > 0` ise "uygulanabilir". OOF pilotu `divergence.csv` ve özet yazar. | Eşikler (`1e-6`, ReLU ön işleme, "f_lower > 0") **proje mühendisliğidir**, yayımlanmış sayısal ölçüt değildir (yalnız incelenen iki kaynakta bulunmadı). `f_lower > 0`, k > 0 olduğunda her zaman geçer: "en az bir farklı görüntü var" demektir, anlamlı bir fark oranı eşiği değildir. `n_tanımlı = 0` → `f = null`, `f_lower = 0`, "uygulanamaz". |
| B4 ham harita | OOF ve final runner görüntü başına imzalı, ReLU öncesi ham CAM'i `.npz` olarak yazar (`raw|<yöntem>` anahtarları, float32); atomik yazım ve `.sha256` eşliği; indeks CSV'leri. | Ham ara sonuç saklama Sandve vd. (2013) Kural 5/7 ile uyumludur; şema, dtype, atomik yazım proje mühendisliğidir. float16 reddedilmiştir; ">65504 → NaN" yerine doğru ifade: ≥65520 `inf`, NaN ancak sonraki `inf` işleminde oluşur. |
| #9 maliyet | `cost_total = Σ_fold gözlenen_eğitim_görüntüsü × 3 × F_fwd`, `F_fwd = 2 × MAC` (aday başına bir kez, değerlendirme çözünürlüğünde); görüntü sayısı mikro-batch başına `PTXClassifier`'da sayılır; `run_meta.json` `forward_flops`, `batch_size` ve `cost_total` taşır; `select` bu değeri eşitlik bozucu olarak kullanır (duvar saati sıralamaya girmez). `python -m ptx3.cost` süre/throughput/tepe bellek ölçüm aracıdır (`cli.py`'ye bağlı değil, çalıştırılmadı). Eğitim kaydı `train_seconds` ve CUDA'da `peak_memory_bytes` (`max_memory_allocated`) yazar. | `cost_total` **model-FLOPs vekilidir**: yalnız eğitim ileri/geri model FLOPs'u, birinci mertebe tahmin (Kaplan vd. 6ND türetimi Transformer içindir); validation, veri yükleme ve optimizer güncellemesi hariç. `FLOPs = 2×MAC` bu projede kullanılan konvansiyondur, evrensel standart değildir. `ptflops` 0.7.3 `pytorch` arka ucu yalnız conv/linear değil BN/ReLU/pool/upsample de sayar (D01/D10'da `aten`'e göre %1,2/%1,07 fark; `FlopCounterMode` ile `2×pytorch` farkı %1,19/%1,06). **`cost.py` docstring'i hâlâ "yalnız conv/linear sayar" der; bu ifade yanlıştır ve düzeltilmemiştir (kod değişikliği bu belgenin kapsamı dışındadır).** `measure_peak_memory` model + dummy girdi dahil reset sonrası toplam pencere tepesini ölçer, artımlı değildir. p90 betimseldir, güven aralığı yoktur; 50'lik blok/IQR ≤ 0,10/60 s proje tercihidir. |

### 4.2 Eğitim günlüğü ve ortam kaydı (kodda var, çalıştırılmadı)

`configs/common.yaml` `train_log` bloğu (`threshold: 0,5`, `every_n_epochs: 1`) eğitim kümesi
tanı metriklerini `run_meta.json`/`fd_record.json` içine yazar; seçimde, eşikte ve erken
durdurmada kullanılmaz. FD kaydı ayrıca son checkpoint için kilitli `tau` değerinde tanı
metriklerini taşır. Ortam kaydı GPU/CPU model, CUDA ve cuDNN sürümünü de içerir.

### 4.2a 3 Aralık 2026 uygulanan denetimler (kod okuması; çalışma sonucu yok)

| Konu | Kodda ne var | Sınır / açık nokta |
|---|---|---|
| Kohort denetimi | `data_checks.py`: `preflight_cohort_audit` tek kohort kaydı üretir, `run_cohort_audit` bir spec'ten kohort başına kayıt yazar, `verify_existing_cohort_audit` kaydı **salt okunur** doğrular. Stage-2 CLI: `python -m sharpness_matters.ptx.corrected.data_checks cohort-audit --input <spec> --out <dir>` ve `verify-cohort-audit --cohort <ad> --manifest <dosya>`. `predict`, stage-2'den kohort kurmadan önce `verify_existing_cohort_audit` çağırır; kayıt yoksa/uyuşmazsa kohort açılmaz. | Kayıt adı `<audit_dir>/cohort_audit_<kohort>_<tarih>.json` **geçicidir**: M §17 dosya adı düzeni henüz kapatılmadı. Manifest SHA-256'sı **dosya baytlarından** alınır; ID'lerden sentezlenmez. Kısmi hasta kimliği veya bilinmeyen karşı taraf kapsamı boş kesişimi `doğrulanamadı` yapar; gerçek ortak ID `örtüşme bulundu` olur. |
| OOF tamamlanma kaydı | `threshold.py` `oof_completion.json` (+ `.sha256`) yazar; `verify_oof_artifacts` kaydı, üç artefaktın baytlarını, kilitli τ'yu ve kimlik/duyarlılık alanlarını doğrular; `verify_tau` τ'yu yeniden denetler. `select.load_run` ve stage-2 baseline `evaluate_kfold` bunu çağırır. | Eksik/kilitsiz/değişmiş kayıt sıralamaya veya baseline değerlendirmesine girmez; onarım yapılmaz. |
| XAI maliyet kaydı | OOF pilotu ve final tam koşu `xai_cost.json` (+ `.sha256`) yazar: yöntem başına süre ve **pencere toplamı** tepe bellek; `plain_inference` aynı cihaz/float32 referans; `peak_delta_vs_plain_inference` iki ayrı ölçümün farkı (negatif olabilir). Hata veren yöntem `failed` işaretlenir, diğerleri koşar; plain referans hata verirse üst düzey `status: "partial"`, bütün yöntemler başarısızsa `failed`; H kimliği geçmezse H `not_tested`, ortalama maske `not_measured`. Alt küme gerçek manifest dosya SHA-256'sı + seed + `image_id`'den; seçilen sıranın `id_digest`'i ayrı. | Gerçek donanımda **ölçülmedi**. `predict` çıkarım süresi/belleği hâlâ yok. |
| `p_adjusted` | Stage-2 `analysis.py` her satırda `p_raw`, `p_adjusted`, `correction_applied` (`bh`/`holm`/`none`) yazar; `p_bh` kolonu **yok**. Kapı satırı `p_gate`/`lower_bound`/`decision` taşır ve düzeltme uygulamaz (`none`). | E2 betimselliği ve karar-dışı kip açıklığı (M §15 şeması) sürer; E2'de `p_adjusted` betimsel okunur. |
| Rastgele-sıra ROAD | `faithfulness.py` `random_order_road` ayrı seri (`random_road_morf/lerf`, `*_full`, `*_curve`, `*_repeats`); `MIN_RANDOM_REPETITIONS = 5`, 5'ten az reddedilir. | Deletion/insertion rastgele-sıra kontrolleri korunur ve bu seriden ayrıdır. ≥5 tekrar **proje tercihidir** (A5). |
| Eğitim tahmin tanısı | `cv.py` her fold'un en iyi checkpoint'inden `trainpred_<id>_512_ids.csv` (`image_id,label,prob,fold,checkpoint`) ve τ/0,5 eğitim bloklarını `run_meta.json`'a yazar; `fd.py` aynısını `trainpred_fd_<winner>_seed_<s>_512_ids.csv` ve `fd_record.json` ile yapar. Boyut/etiket/checkpoint uyuşmazlığı hata verir; tanı hatası CV kaydını düşürmez (`status: failed`). | Tanı seçime, eşiğe ve erken durdurmaya girmez. FD τ tanısıdır, karar değildir. |
| Bootstrap ön denetimi | `predict` kohort açmadan `validate_bootstrap_policy(boot_n, boot_seed)` çağırır; geçersiz değer hata verir. `metrics.json` `bootstrap` bloğu `n`, `seed`, `n_used`, birim ve `auroc_unit: "image"` istisnasını taşır. E4'te AUPRC/Brier/eşik oranları hasta-kümeli; tek-model AUROC görüntü düzeyinde. E2 `subset_test` AUROC/AUPRC/Brier + aralıklar ve τ/0,5 hücrelerini taşır. | Bootstrap yaklaşıktır; AUROC'un küme-duyarlı sürümü yoktur (protokol §11.2 istisnası). |
| Yayın modülü | `report/publication.py` `publish_run`/`publish_report`: kayıtlı E1–E4 artefaktlarından tablo/figür verisi ve `publication_manifest.json` (girdi/çıktı SHA-256'ları); HiResCAM yoksa `not_tested`; kapı p/marj, S, K4, Fig. 6 seçimi, kalibrasyon, E1 kararı, E2 ikinci etiket kapsamı üretmez. | Ayrı CLI komutu **yok**; Python'dan çağrılır. `matplotlib` `pyproject.toml`'de **bildirilmemiştir** (yalnız `figures=True` yolunda import edilir). Gerçek artefaktlarla uçtan uca **koşulmadı**. |

### 4.3 XAI entegrasyonunda açık/doğrulanmamış noktalar

- **Final XAI ayrışma özeti (kod okuması):** `ptx3 xai final` HiResCAM kimlik denetimini
  (`h_identity: ok|not_tested`) kaydeder ve kimlik geçtiyse kohort başına
  `<kohort>_divergence.csv` ile `divergence_summary` yazar (kimlik başarısızsa "sınanmadı").
  `report plan` koşulları iki ayrı kuraldır (kod okuması): **E3 (PTX-498) H** kapıları
  `h_identity == "ok"` **ve** `cohorts.ptx498.divergence.status == "uygulanabilir"`
  koşuluna bağlıdır (`uygulanamaz` → `not_applicable`, `sınanmadı`); **E4 (CheXlocalize)
  H** karşılaştırmaları betimseldir ve yalnız `h_identity == "ok"` ister, E3 ayrışma
  kararına **bağlanmaz**; kendi CheXlocalize ayrışma statüsü `summary.json`'daki
  `cohorts.chexlocalize.divergence` alanından yanında raporlanır, geçme/kalma kuralına
  çevrilmez. E4 H'nin betimsel sunum kuralı **açık karardır** ve bu belgede
  kapatılmaz. Bu bağlar kuruludur; final runner'ın protokol uygunluğunun ayrı
  doğrulaması ve gerçek koşu sonucu bu belgede yoktur.
- **S kapısı (A3) bağlı değil:** `xai/sanity.py` cascading/independent randomizasyonu
  hiçbir runner çağırmaz; OOF yalnız rastgele-çift SSIM referansını hesaplar. Geçme kuralı
  (q = 0,95 mı 0,75 mi; sınanmadı/betimsel) **kullanıcı kararıdır**; A1 metni S'yi `max`
  p-değerine sokarken A3 S'yi p-değersiz ön koşul önerir: bu tutarsızlık kapanana kadar S,
  `report plan` kapı ailelerinde yer almaz; stage-2 kol kayıtları bu yüzden `conditional_on_s: true` taşır.
- **Marjlar (A4) boş:** `margins: null`; `report plan` marj eksikse kapalı başarısız olur,
  sayı uydurmaz. Kol kararı (kapıların kesişimi, `pmax`) stage-2 `arms.csv`/`arms.json` tarafından üretilir, runner'da değil.
- **Doğrulama durumu:** XAI testleri ve gerçek-ölçek koşusu bu belgede bildirilmez;
  eşzamanlı entegrasyon bitmeden "tamamlandı" denmez.

### 4.4 Karar bekleyenler (açık kalır; hiçbir varyant kilitlenmedi)

| Madde | Konu | Durum |
|---|---|---|
| A3 | Kapı S geçme kuralı (q, kapsam, "sınanmadı" raporu) | Açık |
| A4 | Kapı B eşiği ve `δ_F`, `ε_F`, `ε_AUPRC`, `δ_L` | Açık (OOF pilotundan sonra) |
| A6 | K4 köprüsü (payda, FN, eşikler; S13 yalnız precision'ı sıfırlar) | Açık |
| A8 | CAM→GT geometrisi ve L'nin G0 tensörü | Açık (`center_aligned` taslak) |
| A9 | Brier ötesi kalibrasyon kapsamı | Açık |
| A10 | Fig. 6/hata örneği vaka seçim algoritması | Açık |
| A11 | E1 (H2) karar kuralı | Açık |
| A12 | E2 ikinci etiket kuralının zorunlu metrik seti | Açık |
| M §17 | Artefakt/dosya adı düzeni (ör. `cohort_audit_*`, `xai_cost.json`) | Açık; adlar geçici |
| E4-H | CheXlocalize H karşılaştırmalarının betimsel sunum kuralı | Açık (kod koşulu yalnız `h_identity == "ok"`) |

### 4.5 Maliyet ölçümünde ayrıca açık

Araştırma raporu üç düzeltme önerir ve bunlar **uygulanmamıştır**: (i) `ptflops` için saf MAC
gerekiyorsa `backend='aten'` kullanmak veya `pytorch` çıktısını karma sayım diye etiketlemek;
(ii) protokol metnindeki `(1, 3, 512, 512)` girdi şeklini `(1, 1, 512, 512)` yapmak (modeller
`in_chans=1`; `cv.py` ve `ptx3.cost` CLI'si `(1, img, img)` kullanır, ancak `cost.py`'deki
`INPUT_SIZE` varsayılanı `(3, 512, 512)`'dir); (iii) 2×`aten` ↔ `FlopCounterMode`
çapraz kontrolünü ham MAC ile değil FLOPs ile yapmak. Bunlar protokol/kod kararıdır.
