# Colab'da çalıştırma (A100 + Google Drive)

Bu belge `ptx3` CV/FD koşularının Google Colab'da nasıl kurulacağını ve hangi ayarların nerede seçileceğini anlatır. Hiperparametre kararları burada değil, [`hiperparametre-karar-listesi.md`](../../../docs/optimizasyon-adaylar/hiperparametre-karar-listesi.md) §1.1'dedir. **`ptx3 cv` ve `ptx3 fd` eğitim başlatır; ayrı yetki gerekir.**

## 0. Temel ilkeler

- **Kod Colab'da değiştirilmez.** Her kayıt iki git checkout'unun commit'ini ve dirty durumunu yazar (`src/ptx3/provenance.py`). Colab'da tek bir dosya düzenlenirse kayıtlar `dirty=True` olur. Değişiklik yerelde commit edilir, kod paketi yenilenip Drive'a yeniden yüklenir.
- **Kod `.git` geçmişiyle birlikte taşınır.** Bu yüzden Drive'a düz klasör değil, `git bundle` dosyası yüklenir. Bundle tek dosyadır, geçmişi içerir ve Colab'da normal bir git deposu olarak açılır.
- **Veri yerel diskte okunur, çıktılar Drive'a yazılır.** Kod her epoch'ta DICOM'ları yeniden okur (`src/ptx3/data.py`); Drive üzerinden okumak çok yavaştır. `/content` oturum kapanınca silinir, bu yüzden `runs/` ve `logs/` Drive'a bağlanır.
- **Bütün CV adayları ve FD aynı GPU tipinde koşar: A100.**

## 1. Drive düzeni

Drive klasörü: `ptx-source` ([bağlantı](https://drive.google.com/drive/folders/1_iF0UmvzmoyxzQ2tFMpsur6DZMmNgDe7)). Colab'da Drive bağlandıktan sonra yolu `/content/drive/MyDrive/ptx-source`.

```text
ptx-source/
├── code/
│   ├── ptx-pipeline.bundle             # bu repo (git bundle)
│   └── sharpness-matters-stage2.bundle # stage2-corrected dalı (git bundle)
├── data/
│   └── siim-acr-train.tar              # siim-acr/dicom-images-train + siim-acr/train-rle.csv
├── runs/                               # ptx3 çıktıları (cv, selection, fd, ...) — pipeline yazar
└── logs/                               # e1_exposure.jsonl, konsol logları — pipeline yazar
```

`runs/` ve `logs/` boş klasör olarak oluşturulur; içini pipeline doldurur. Bu klasörlerdeki dosyalar silinmez ve elle düzenlenmez.

## 2. Yerelde hazırlık (her kod değişikliğinden sonra tekrarlanır)

Komutlar `ap_articles` kök dizininden çalıştırılır.

1. İki repoyu da temiz ve güncel hâle getir:
   - `ptx-pipeline`: değişiklikleri commit et; `git status --porcelain` boş olmalı (`.DS_Store` gibi izlenmeyen dosyalar dahil).
   - `sharpness-matters` (`stage2-corrected` dalı): `git pull` ile `origin` ile eşitle.
2. Bundle'ları oluştur:

   ```bash
   mkdir -p /tmp/ptx-colab
   git -C source-code/ptx-pipeline bundle create /tmp/ptx-colab/ptx-pipeline.bundle main
   git -C ref-source-code/sharpness-matters bundle create /tmp/ptx-colab/sharpness-matters-stage2.bundle stage2-corrected
   git -C source-code/ptx-pipeline rev-parse HEAD             # Colab'da karşılaştırmak için not al
   git -C ref-source-code/sharpness-matters rev-parse HEAD
   ```

3. Veri arşivini **bir kez** oluştur (sıkıştırmasız; DICOM pek sıkışmaz):

   ```bash
   COPYFILE_DISABLE=1 /usr/bin/tar --no-xattrs -cf /tmp/ptx-colab/siim-acr-train.tar -C data siim-acr/dicom-images-train siim-acr/train-rle.csv
   ```

   Yerelde `dicom-images-train` altında **10.712** `.dcm` dosyası var (16 Aralık 2026 sayımı); Colab'da aynı sayı görülmeli. `COPYFILE_DISABLE=1` ve `--no-xattrs` olmadan macOS tar her dosya için bir `._*` AppleDouble kopyası ekler; Colab'da `.dcm` sayısı iki katı çıkar ve bu dosyalar dataset glob'una girer.
4. `/tmp/ptx-colab` içindekileri Drive'da `ptx-source/code/` ve `ptx-source/data/` altına yükle.

### 2.1 Drive'a yükleme — not: yalnız Enes'in MacBook'u için

> Bu alt bölümdeki yollar ve rclone remote adı **Enes'in MacBook'una özgüdür**; başka cihazda geçerli değildir. Başka cihazda dosyalar Drive web arayüzünden `ptx-source/code/` ve `ptx-source/data/` altına elle yüklenir.

Bu makinede Drive'a iki yol hazır; ikisi de aynı klasörü görür (16 Aralık 2026'da doğrulandı):

| Yol | Ayrıntı |
|---|---|
| **rclone** (tercih) | Remote: `enesdemirdev:` (Google hesabı `enesdemirdev@gmail.com`). Klasör `enesdemirdev:ptx-source`, Drive ID `1_iF0UmvzmoyxzQ2tFMpsur6DZMmNgDe7` (paylaşım bağlantısındaki ID ile aynı). |
| Google Drive for Desktop | Yerel senkron yolu: `~/Library/CloudStorage/GoogleDrive-enesdemirdev@gmail.com/My Drive/ptx-source`. Buraya kopyalanan dosyayı uygulama arka planda yükler. Makinedeki diğer hesap (`omerenes520@gmail.com`) **kullanılmaz**. |

rclone ilerlemeyi gösterdiği ve yükleme sonrası boyut kontrolüne izin verdiği için büyük arşivde onu kullan:

```bash
# Klasörün doğru olduğunu kontrol et (ID 1_iF0UmvzmoyxzQ2tFMpsur6DZMmNgDe7 olmalı)
rclone lsjson enesdemirdev: --dirs-only --max-depth 1 | grep ptx-source

# Yükle (2. adımda /tmp/ptx-colab altında hazırlanan dosyalar)
rclone copy /tmp/ptx-colab/ptx-pipeline.bundle             enesdemirdev:ptx-source/code -P
rclone copy /tmp/ptx-colab/sharpness-matters-stage2.bundle enesdemirdev:ptx-source/code -P
rclone copy /tmp/ptx-colab/siim-acr-train.tar              enesdemirdev:ptx-source/data -P
rclone mkdir enesdemirdev:ptx-source/runs
rclone mkdir enesdemirdev:ptx-source/logs

# Doğrula: Drive'daki boyutlar yereldekilerle aynı olmalı
rclone ls enesdemirdev:ptx-source
ls -l /tmp/ptx-colab
```

Kod değişince yalnız bundle'lar yeniden oluşturulup aynı komutla üzerine yazılır; veri arşivi bir kez yüklenir. `runs/` ve `logs/` altındaki dosyalar bu makineden silinmez veya üzerine yazılmaz (rclone `sync` kullanılmaz, yalnız `copy`).

Alternatif: Colab'da GitHub'dan klonlamak (`EnesDemir143/ptx-pipeline`, `EnesDemir143/sharpness-matters`). Repo özelse token Colab Secrets'tan okunur. Bu durumda push edilmemiş commit Colab'a gitmez; bundle yolu bu riski taşımaz.

## 3. Çalışma ortamını açma

**Colab arayüzü:** Runtime → Change runtime type → **A100 GPU**.

**`colab` CLI** (yerel makinede; bkz. `colab-operator` skill'i):

```bash
colab usage                      # A100 compute unit ister; bakiye kontrolü
colab new -s ptx --gpu A100      # ayrılamazsa hesapta A100 hakkı yoktur
colab drivemount -s ptx          # etkileşimli; Google hesabıyla yetkiyi sen verirsin
```

Not: Bu hesapta 7 Aralık 2026'da ücretli bakiye `0.00` compute unit idi ve yalnız T4 ayrılabildi. A100 için Colab Pro veya compute unit gerekir. GPU oturumunda ilk `colab exec` "Connection was lost" verirse `colab restart-kernel -s ptx` sonra tekrar dene.

## 4. Kurulum hücreleri (her yeni oturumda, sırayla)

### 4.1 Drive ve GPU

```python
from google.colab import drive
drive.mount('/content/drive')            # CLI kullanıyorsan `colab drivemount` yaptıysan atla

import os, pathlib
DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/ptx-source')
assert (DRIVE_ROOT / 'code').is_dir(), DRIVE_ROOT
os.environ['DRIVE_ROOT'] = str(DRIVE_ROOT)
```

```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv   # "NVIDIA A100" görülmeli
!nproc                                                   # num_workers kararı için
```

### 4.2 Kod

Repo dizini adı **`sharpness-matters-stage2`** olmalı: `pyproject.toml`'daki `../sharpness-matters-stage2` yolu böylece değişmeden çalışır.

```bash
%%bash
set -euo pipefail
mkdir -p /content/src && cd /content/src
rm -rf ptx-pipeline sharpness-matters-stage2
git clone -q -b main             "$DRIVE_ROOT/code/ptx-pipeline.bundle"            ptx-pipeline
git clone -q -b stage2-corrected "$DRIVE_ROOT/code/sharpness-matters-stage2.bundle" sharpness-matters-stage2
git -C ptx-pipeline rev-parse HEAD              # yereldeki not ile aynı olmalı
git -C sharpness-matters-stage2 rev-parse HEAD
```

### 4.3 Veri

Stage2 `config.yaml` veri yolunu mutlak olarak tutar (`/Users/enesdemir/Documents/ap_articles/data/siim-acr`) ve dışarıdan değiştirilemez. Config'i düzenlemek repo'yu dirty yapacağı için aynı yol bir symlink ile oluşturulur.

```bash
%%bash
set -euo pipefail
mkdir -p /content/data
tar -xf "$DRIVE_ROOT/data/siim-acr-train.tar" -C /content/data
mkdir -p /Users/enesdemir/Documents/ap_articles
ln -sfn /content/data /Users/enesdemir/Documents/ap_articles/data
find /Users/enesdemir/Documents/ap_articles/data/siim-acr/dicom-images-train -name '*.dcm' | wc -l   # 10712
ls -l /Users/enesdemir/Documents/ap_articles/data/siim-acr/train-rle.csv
```

Fold ve holdout manifestleri (`manifests/siim_folds.csv`, `siim_holdout.csv`) stage2 reposunda izlenir; ayrıca taşınmaz. Trainer fold üyeliğini manifestle doğrular.

### 4.4 Çıktıların Drive'a bağlanması

```bash
%%bash
set -euo pipefail
mkdir -p "$DRIVE_ROOT/runs" "$DRIVE_ROOT/logs/console"
cd /content/src/ptx-pipeline
ln -sfn "$DRIVE_ROOT/runs" runs
ln -sfn "$DRIVE_ROOT/logs" logs
git status --porcelain                          # boş olmalı
git -C ../sharpness-matters-stage2 status --porcelain   # boş olmalı
```

`.gitignore`'da `runs` ve `logs` sonda `/` olmadan yazılıdır. `runs/` kalıbı yalnız gerçek dizinle eşleşir, symlink ile eşleşmez; o durumda her kayıt dirty görünürdü.

### 4.5 Python ortamı

Colab kerneli yeni bir Python kullanır; proje `~=3.8.10` ve `torch==2.1.0` ister. Ortam uv ile ayrıca kurulur; komutlar kernel'de import edilmez, `uv run` ile çalıştırılır.

```bash
%%bash
set -euo pipefail
pip install -q uv
uv python install 3.8
cd /content/src/ptx-pipeline
uv sync --frozen
uv run python -c "import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run python -c "import torch; print('cudnn.allow_tf32', torch.backends.cudnn.allow_tf32, 'matmul.allow_tf32', torch.backends.cuda.matmul.allow_tf32)"
```

`uv.lock` Linux x86_64 için `torch-2.1.0` (cp38, manylinux) ve CUDA 12 kütüphanelerini içerir. ImageNet ağırlıklarını timm ilk koşuda internetten indirir.

## 5. Colab'da seçilecek çalışma ayarları

Bu üç değer ilk oturumda, A100'ü gördükten sonra seçilir ve **bütün CV adaylarında ve FD'de aynı kalır** (karar listesi §1.1, "Donanım ve çalışma ortamı").

| Ayar | Nerede | Nasıl sabitlenir |
|---|---|---|
| **TF32** | Ortam değişkeni | Varsayılan: A100'de cuDNN konvolüsyonları TF32 (`cudnn.allow_tf32=True`). Kapatmak için her oturumda eğitimden önce `%env NVIDIA_TF32_OVERRIDE=0`. Seçim karar listesine yazılır; gerçek bayraklar `cost.py` ortam kaydına otomatik düşer. |
| **`num_workers`** | `configs/common.yaml` → `train.num_workers` | `nproc` çıktısına göre seçilir. Değer **yerelde** yazılıp commit edilir, bundle yenilenir, sonra `ptx3 lock common`. |
| **`deterministic`** | `configs/common.yaml` → `train.deterministic` | Aynı yol: yerelde yaz, commit et, bundle'ı yenile, sonra lock. |

`num_workers` modeli değiştirmez ama augmentation'ın RNG akışını değiştirir; bu yüzden kilitten sonra değiştirilmez.

## 6. Eğitim öncesi adımlar (bir kez)

Sıra: ayarları yerelde yaz ve kilitle → maruziyet günlüğü → CV.

Kilitler **yerelde** atılır ve commit edilir. `configs/common.yaml.sha256` ve `configs/candidates.lock.json` izlenen dosyalardır; Colab'da oluşturulurlarsa repo kirli olur ve her kayıt `dirty=True` yazılır.

```bash
# yerelde, ptx-pipeline içinde; ardından commit → bundle → Drive (§2)
uv run ptx3 lock common
uv run ptx3 lock candidates
```

Colab'da yalnız maruziyet günlüğü açılır:

```bash
%%bash
cd /content/src/ptx-pipeline
uv run ptx3 init-exposure-log        # logs/e1_exposure.jsonl → Drive'da kalıcı
git status --porcelain               # boş olmalı
```

CV öncesi ayrı bir duman/kontrol koşusu yapılmaz; ayarlar şimdilik olduğu gibi kullanılır (karar listesi §1.1). D10 ortak ayarlarla koşar (`deviations: []`). `E_max` tetiği (en iyi epoch = 20 veya early stopping'in 20 epoch içinde tetiklenmemesi) ve MixStyle'da teknik bir sorun CV koşuları sırasında izlenir; görülürse karar listesindeki kurala göre ele alınır.

## 7. CV koşusu

Her aday bir hücrede; konsol çıktısı Drive'a da yazılır:

```bash
%%bash
cd /content/src/ptx-pipeline
# %env NVIDIA_TF32_OVERRIDE=0   ← TF32 kapalı seçildiyse, bu hücreden önce ayrı bir hücrede
uv run ptx3 cv --candidate configs/candidates/D01.yaml 2>&1 | tee -a "$DRIVE_ROOT/logs/console/D01.log"
```

- Çıktı `runs/cv/` altına, yani Drive'a yazılır; `--out-root` / `--logs-dir` vermeye gerek yoktur.
- Tamamlanmış bir adayın `cv_record.json`'ı varsa komut reddeder (`src/ptx3/train/cv.py`); aynı aday iki kez koşulmaz.
- Bir DenseNet adayı B'de 5 fold için yaklaşık 2–3 saat sürdü (GPU modeli kayıtlı değil).

**Oturum koparsa:** Kural henüz yazılmadı; sorun yaşanırsa ele alınacak (karar listesi "Hâlâ açık"). Şu anki kodda yarım aday kaldığı yerden devam etmez; yeniden çalıştırma fold 0'dan başlar. O zamana kadar: yarım kalan aday dizinini silme, `<dizin>.interrupted-<UTC>` adıyla kenara al, konsol logunu sakla ve durumu not et.

## 8. Oturumu kapatma

- Çıktılar zaten Drive'da; ek kopya gerekmez. Kapatmadan önce `ls "$DRIVE_ROOT/runs/cv"` ile son adayın dizinini kontrol et.
- Arayüzde Runtime → Disconnect and delete runtime; CLI'da `colab stop -s ptx`. Boşta kalan A100 compute unit harcar.

## 9. Hızlı kontrol listesi

- [ ] Yerelde iki repo temiz, commit'ler not edildi, bundle'lar ve veri arşivi `ptx-source`'a yüklendi (Enes'in MacBook'unda: §2.1, rclone `enesdemirdev:`)
- [ ] Runtime A100; `nvidia-smi` doğru
- [ ] `ptx-source` bağlı; `code/`, `data/`, `runs/`, `logs/` var
- [ ] İki repo `/content/src` altında, HEAD'ler yereldekiyle aynı, `git status --porcelain` ikisinde de boş
- [ ] `.dcm` sayısı 10.712, `train-rle.csv` mevcut
- [ ] `runs` ve `logs` Drive'a symlink
- [ ] `uv sync --frozen` başarılı; torch 2.1.0, CUDA görünüyor
- [ ] TF32 seçimi uygulandı; `num_workers`/`deterministic` config'te ve kilitli
- [ ] `logs/e1_exposure.jsonl` mevcut
