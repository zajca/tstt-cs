# 🇨🇿 Čeština pro `spelabs-ai/tstt` (Google Colab Pro Fine-Tuning Kit)

| Krok | Notebook | Runtime | Spustit v Google Colabu |
| :--- | :--- | :--- | :--- |
| **1/2** | `01_priprava_dat_CPU.ipynb` | **CPU** (0 CCU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zajca/tstt-cs/blob/main/01_priprava_dat_CPU.ipynb) |
| **2/2** | `02_trenink_a_export_GPU.ipynb` | **L4 / A100 GPU** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zajca/tstt-cs/blob/main/02_trenink_a_export_GPU.ipynb) |

Kompletní pipeline na klíč pro dotrénování českého offline speech-to-text modelu kompatibilního s ultrarychlým C99 / WebAssembly enginem **[`spelabs-ai/tstt`](https://github.com/spelabs-ai/tstt)** v **Google Colabu** (Colab Compute Units + Google Drive).

Celé řešení je rozdělené do **dvou 100% soběstačných Colab notebooků**, aby se při stahování a přípravě dat **nepálila ani jediná GPU jednotka**:

1. **`01_priprava_dat_CPU.ipynb`** *(běží zdarma na CPU runtime)*
   * Streamuje veřejné české datasety z Hugging Face (*Common Voice CS*, *VoxPopuli*, *ParCzech4Speech*; na lokálním disku Colabu je vždy jen jeden shard) a rovnou je kóduje do komprimovaných **16 kHz FLAC `.tar` shardů** na tvůj Google Drive (~100 h a ~6 GB v režimu `pilot`, ~750 h a ~45 GB v režimu `full`).
   * Každý zdroj má minimální počet hodin; pokud ho nedodá (nedostupný, zamčený nebo změněný dataset), příprava skončí chybou.
   * Natrénuje český **SentencePiece BPE slovník** (`vocab_size=1024`, 100% pokrytí české abecedy a diakritiky).
   * Přenese předtrénovaný akustický enkodér z **`nvidia/parakeet-tdt_ctc-110m`** (nebo menšího **`nvidia/stt_en_conformer_ctc_small`**) a inicializuje novou českou hlavu při 100% zachování TDT `tdt_durations` dimenzí.
   * **Okamžitý C99 Smoke Test:** Ještě před zapnutím GPU naklonuje a zkompiluje `spelabs-ai/tstt`, zkonvertuje výchozí `.nemo` model přes `tools/convert.py` do `.q8.tstt` a spustí C99 binárku `build/tstt` na testovacím českém WAVu.

2. **`02_trenink_a_export_GPU.ipynb`** *(běží na L4 nebo A100 GPU)*
   * Zkopíruje FLAC `.tar` shardy z Google Drive na rychlý lokální NVMe SSD Colabu (`/content/local_data`).
   * **Fáze 1 (Head Warmup, ~1 200 kroků):** Zamrazí FastConformer enkodér a rychle zkalibruje čerstvě inicializovaný český dekodér, TDT joint síť a CTC hlavu (zabrání rozbití předtrénovaných akustických vah náhodnými gradienty na startu).
   * **Fáze 2 (Plný end-to-end fine-tuning, počet kroků podle množství dat):** Rozmrazí celý model v `bf16-mixed` s `CosineAnnealing` a **každých 30 minut ukládá `last.ckpt` přímo na Google Drive** (+ 2 nejlepší modely podle českého validačního WER). Pokud Colab session spadne, stačí znovu kliknout na *Run all* a trénink automaticky naváže!
   * Na konci automaticky vyexportuje finální **`.q8.tstt` model** (~117 MB pro Parakeet-110M, ~14 MB pro Conformer-Small), změří jeho WER na celé testovací sadě FLEURS přímo v C99 binárce `tstt` (int8 i float32 předloha) a umožní ti hned v prohlížeči **nadiktovat českou větu mikrofonem**.

---

## Rychlý start (krok za krokem)

### Krok 1: Nahrát notebooky do Google Colabu
1. Otevři [colab.research.google.com](https://colab.research.google.com/).
2. Zvol **File → Upload notebook** a nahraj soubor **`01_priprava_dat_CPU.ipynb`**. *(Nic dalšího nahrávat nemusíš, oba notebooky v sobě nesou kompletní skripty.)*
3. V menu zkontroluj **Runtime → Change runtime type → Hardware accelerator: `CPU`**.
4. V první buňce nech výchozí **`MODE = "full"`** pro produkční kvalitu (nebo zvol `"pilot"` na rychlé ověření se ~100 h dat) a **`MODEL_VARIANT = "parakeet-tdt_ctc-110m"`** (umí i velká písmena a českou interpunkci). **`RUN_TAG`** určuje příponu složek na Disku; s novou hodnotou začneš s čistými daty i tréninkem.
5. Klikni na **Runtime → Run all** a povol připojení Google Drive.

*(Volitelné: Pokud chceš mít vyšší limity stahování z Hugging Face, můžeš si v Colabu kliknout vlevo na ikonu klíčku **Secrets** a přidat `HF_TOKEN` se svým read tokenem z huggingface.co – notebook ho automaticky použije, ale veřejné zdroje fungují i bez něj.)*

### Krok 2: Spustit GPU trénink a export `.q8.tstt`
1. Po dokončení prvního notebooku nahraj do Colabu **`02_trenink_a_export_GPU.ipynb`**.
2. V menu zvol **Runtime → Change runtime type → Hardware accelerator: `L4 GPU` nebo `A100 GPU`**:
   * **L4 (24 GB VRAM):** ~3–4,5 CCU/hod – nejúspornější volba.
   * **A100 (40/80 GB VRAM):** ~8–13 CCU/hod – cca 2,5× rychlejší běh.
3. Zkontroluj, že `MODE`, `MODEL_VARIANT` a `RUN_TAG` jsou stejné jako v Kroku 1, a klikni na **Runtime → Run all** (buňky 1–3).
4. Po skončení najdeš hotový model na svém Google Drive v:
   * `MyDrive/tstt-cs/run_full_parakeet-tdt_ctc-110m_v2/parakeet-cs-110m.q8.tstt` (~117 MB)
   * *(nebo v `run_pilot_...` při režimu `MODE = "pilot"`; `v2` je hodnota `RUN_TAG`)*

---

## Jak hotový český model použít lokálně v `tstt`

```bash
git clone https://github.com/spelabs-ai/tstt.git
cd tstt
make

# Zkopíruj stažený model ze svého Google Drive do složky models/
mkdir -p models
cp ~/Downloads/parakeet-cs-110m.q8.tstt models/accurate.q8.tstt

# 1) Přepis libovolného 16kHz WAV souboru v terminálu:
build/tstt -m models/accurate.q8.tstt -t 4 nahravka_16k.wav

# 2) Nebo spuštění lokálního serveru (kompatibilního s webovým UI tstt):
build/tstt serve
```

---

## Přehled souborů v této složce

* `01_priprava_dat_CPU.ipynb` – Soběstačný Colab notebook pro CPU přípravu dat, BPE tokenizer a `tstt` smoke test.
* `02_trenink_a_export_GPU.ipynb` – Soběstačný Colab notebook pro GPU fine-tuning, auto-resume, export `.q8.tstt` a test mikrofonem.
* `scripts/prepare_cs_data.py` – Modulární CLI skript pro streaming a FLAC sharding českých datasetů.
* `scripts/init_and_smoke_test.py` – CLI skript pro český SentencePiece BPE slovník, přenos enkodéru a C99 `tstt` smoke test.
* `scripts/train_and_export.py` – CLI skript pro dvoufázový Lightning/NeMo trénink a konverzi do `.q8.tstt`.
* `scripts/build_notebooks.py` – Generátor, který sestaví oba `.ipynb` notebooky ze zdrojových skriptů ve `scripts/`.
