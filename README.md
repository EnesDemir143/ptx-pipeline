# ptx3 — PTX Aşama 3a / FD / 3b hattı

`sharpness-matters` deposunun `stage2-corrected` dalını (B = düzeltilmiş baseline)
**editable yol bağımlılığı** olarak içe aktaran kendi hattımız. Bu paket yalnız kod ve
taslak ayar üretir: **eğitim, ağırlık indirme, E1–E5 çıkarımı ve XAI koşuları bu
belgedeki komutlarla ayrı yetki verilmeden çalıştırılmaz** (protokol §13.1).

Klasörler: `configs/` (ortak + aday + seed + XAI ayarları), `src/ptx3/` (kod),
`tests/` (ağsız, `pretrained=False`), `runs/`, `outputs/`, `logs/` (kod üretir, git'e
girmez).

## 1. Kurulum

Stage-2 klonunun güncel olması gerekir (`bda734d` veya sonrası): bu hat manifestleri
(`siim_folds.csv`, `siim_holdout.csv`, `ptx498_cohort.csv`, `chexlocalize_*.csv`)
oradan okur; editable kurulum `frozen.manifest_dir()` çözümü için **zorunludur**.

```bash
cd source-code/ptx-pipeline
uv python install 3.8.20
uv sync --python 3.8.20 --extra dev     # testler için --extra dev
uv run python -c "import ptx3, sharpness_matters.ptx.corrected.frozen as f; print(f.manifest_dir())"
```

Son komut `.../ref-source-code/sharpness-matters/manifests` yazmalı. Kilit dosyası
stage-2 `uv.lock` tercih edilerek çözüldü; kurulu paket sürümleri stage-2 `.venv` ile
birebir aynıdır (`uv pip list` karşılaştırması, 25 Kasım 2026). Pin yükseltme kararı
ekip onayına bağlıdır.

## 2. Çalıştırma sırası

Her adımın **yetki** durumu yazılıdır. `[AYRI YETKİ]` = insan onayı olmadan
çalıştırılmaz (eğitim, ağırlık indirme, E1–E5 çıkarımı, XAI koşusu).

1. **Exposure log'unu aç** — CV'den *önce* zorunlu, append-only (§7.1).
   ```bash
   uv run ptx3 init-exposure-log          # logs/e1_exposure.jsonl
   ```
2. **Ayarları onayla ve kilitle** — `configs/common.yaml` içindeki TASLAK değerler ekip
   tarafından onaylanır (`status: approved`), sonra kilitlenir. Kilitli ve sonradan
   değişmemiş ayar olmadan `cv` çalışmaz.
   ```bash
   uv run ptx3 lock common
   ```
3. **[AYRI YETKİ] Aday CV'leri** — D01–D10 (onaylanan sırayla; pretrained ağırlık
   indirir ve eğitir):
   ```bash
   uv run ptx3 cv --candidate configs/candidates/D01.yaml
   # ... D10'a kadar
   ```
   Çıktı: `runs/cv/<id>/<id>_512_logs/{cv_record.json,run_meta.json,oof_predictions.csv}`.
   Tamamlanmış bir CV sessizce tekrar koşmaz (kayıt varsa hata verir).
4. **1. tur seçim** — D01–D10 sıralanır, §8.4.4 açılış kuralları D11–D13'ü üretir:
   ```bash
   uv run ptx3 select round1              # runs/selection/round1.json
   ```
5. Açılan aday(lar) varsa **[AYRI YETKİ]** onların CV'si:
   ```bash
   uv run ptx3 cv --candidate configs/candidates/generated/D11.yaml
   ```
6. **Final seçim** — `E_FD = ceil(mean(best_epoch))`, `tau` ve 3 seed kilitli
   `fd_seeds.yaml`'dan gelir; `fd_plan.json` yazılır **ve kilitlenir**:
   ```bash
   uv run ptx3 lock seeds                 # fd_seeds.yaml, ekip onayı sonrası
   uv run ptx3 select final               # runs/selection/fd_plan.json (+ .sha256)
   ```
7. **[AYRI YETKİ] FD eğitimi** — kazanan tarif, 9.607 geliştirme görüntüsünün tamamı,
   üç seed (eğitir; EMA varsa FD ölçekli decay kullanılır):
   ```bash
   uv run ptx3 fd --seed 11
   uv run ptx3 fd --seed 22
   uv run ptx3 fd --seed 33
   ```
   Çıktı: `runs/fd/<winner>/seed_<s>/{final.ckpt,fd_record.json}`.
8. **[AYRI YETKİ] OOF XAI pilotu** — kazananın 5 fold checkpoint'i; her GT-pozitif
   görüntü **yalnız kendi val fold'unun** modeliyle açıklanır; B kapısı ortalama maskesi
   fold dışındakilerden hesaplanır (sızıntı yok). Çıktı `outputs/xai_oof/<winner>/`:
   `localization.csv` (her satırda `image_id`, `fold`, `threshold`), `faithfulness.csv`,
   `divergence.csv`, `identity.json`, `sanity.json`, `area_tertiles.json`, `maps/<image_id>.npz` (görüntü başına; toplu
   npz belleğe sığmadığı için tek tek yazılır).
   ```bash
   uv run ptx3 xai oof                    # (--no-faithfulness yalnız duman testi için)
   ```
9. **`xai.yaml`'ı doldur ve kilitle** — pilot çıktısından `selected.*`, `margins.*`,
   `divergence_min_fraction`, `area_tertiles` yazılır, `status: approved` yapılır. Null
   alan varken kilit **reddeder** ve eksik alanları adlarıyla söyler:
   ```bash
   uv run ptx3 xai lock                  # `ptx3 lock xai` aynı komuttur
   ```
10. **Analiz planlarını ÖN-KAYDET + insan kilidi** — planlar **hiçbir tahmin/XAI çıktısı
    yokken** yazılır: her giriş yolu adlandırma kuralından üretilir; tek girdiler
    **kilitli** `runs/selection/fd_plan.json` (kazanan + onaylı seed'ler) ve **kilitli**
    `configs/xai.yaml`'dır (`selected.l_option`, `selected.blur_sigma_px`,
    `selected.cam_threshold`). Komut iki dosya yazar ve **kilitlemez**; kilitleme ayrı
    insan adımıdır:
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
    yani 11. adımda `--run-id fd_<winner>_seed11` kullanılmalıdır (farklı bir şablon
    seçilirse `--run-id-template` de aynı olmalı). Var olmayan girdi planı engellemez;
    onları stage-2 `run_plan` reddeder (kayıtlı karşılaştırma asla düşürülmez).
    HiResCAM planının ayrı olmasının nedeni: kimlik denetimi başarısız bir seed
    `hirescam.csv` üretmez, böylece yalnız bu plan durur (H4-H "sınanmadı" olarak
    raporlanır) ve sınıflandırma/lokalizasyon aileleri etkilenmez.
11. **[AYRI YETKİ] Kilitli değerlendirme satırları (E1–E5)** — tek model (FD seed),
    holdout için `--seen-by` zorunlu ve exposure log'a satır düşer; tahmin CSV'si
    **bir kez** yazılır ve `<csv>.sha256` üretir (run id şablona uymalı):
    ```bash
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort holdout --run-id fd_<winner>_seed11 --seen-by "AD SOYAD"
    uv run ptx3 predict --checkpoint runs/fd/<winner>/seed_11/final.ckpt \
      --cohort ptx498 --run-id fd_<winner>_seed11
    # E5 için --e5-manifest <kanonik manifest> zorunlu
    ```
12. **[AYRI YETKİ] Final XAI** — kilitli `xai.yaml` ile üç seed (HiResCAM planını
    koşacaksanız `--no-faithfulness` kullanılmaz: o kolonlar boş kalırsa stage-2
    `_numeric_column` reddeder); kimlik denetimi
    başarısız olan seed `h_identity: not_tested` olarak kaydedilir ve koşu durmaz (o
    seed'in HiResCAM CSV'si yazılmaz). Çıktılar **write-once**: `seed_<s>/summary.json`
    varsa koşu reddeder, her CSV'nin yanına `.sha256` yazılır.
    ```bash
    uv run ptx3 xai final --seeds 11,22,33    # outputs/xai_final/seed_<s>/
    ```
13. **Stage-2 analizi ve üç-seed özeti** — planlar ve girdileri hazır olduktan sonra iki
    plan ayrı ayrı koşulur; özet betimseldir (p üretmez, §11.2):
    ```bash
    uv run python -m sharpness_matters.ptx.corrected.analysis run runs/selection/analysis_plan.json \
      --out-dir outputs/analysis
    uv run python -m sharpness_matters.ptx.corrected.analysis run runs/selection/analysis_plan_h.json \
      --out-dir outputs/analysis_h
    uv run ptx3 report seeds \
      --baseline outputs/predictions/<B_run>/holdoutpred_densenet_512_ids.csv \
      --fd 11=outputs/predictions/fd_<winner>_seed11/holdoutpred_fd_<winner>_seed11_512_ids.csv \
      --fd 22=... --fd 33=... --out outputs/report/seeds_holdout.json
    ```

## 3. Notlar

- Testler ağ kullanmaz: `timm.create_model` her zaman `pretrained=False`'a zorlanır
  (`tests/conftest.py`); gerçek-veri testleri `@pytest.mark.real_data` ile işaretlidir
  ve veri yoksa atlanır.
- Kilitler `<dosya>.sha256` konvansiyonunu kullanır (stage-2 ile aynı); kilitli ayar
  değişirse `require_locked` hata verir, sessiz yeniden koşu yoktur.
- `xai lock` yalnız `status: approved` **ve** bütün OOF-sonrası alanlar doluyken çalışır.
- `report plan` çıktısı yalnız adlandırma kurallarına dayanır: plan, E1-E5 ve final-XAI
  çıktıları üretilmeden önce yazılıp kilitlenir (ön-kayıt); `--cam-threshold` gibi bir
  geçersiz kılma yoktur, eşik kilitli `xai.yaml`'dan gelir.
