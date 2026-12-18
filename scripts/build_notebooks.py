#!/usr/bin/env python3
"""
Generátor dvou 100% soběstačných Google Colab notebooků (.ipynb) z ověřených Python skriptů.
Každý notebook obsahuje formulářové pole v Colabu (#@param), automaticky připojí Google Drive,
zapíše potřebné skripty do /content/scripts a spustí je v čistém podprocesu (takže po `pip install`
není potřeba ručně restartovat Colab session a funguje jediné kliknutí na "Run all").
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str, cell_View: str | None = None) -> dict:
    lines = [line + "\n" for line in code.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    meta = {}
    if cell_View:
        meta["cellView"] = cell_View
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": lines,
    }


def make_notebook(cells: List[dict], colab_name: str, use_gpu: bool) -> dict:
    colab_meta = {
        "name": colab_name,
        "provenance": [],
    }
    if use_gpu:
        colab_meta["gpuType"] = "L4"
        colab_meta["machine_shape"] = "hm"

    nb_meta = {
        "colab": colab_meta,
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
        },
    }
    if use_gpu:
        nb_meta["accelerator"] = "GPU"

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": nb_meta,
        "cells": cells,
    }


def build_notebook_01() -> dict:
    prep_src = (SCRIPTS_DIR / "prepare_cs_data.py").read_text(encoding="utf-8")
    init_src = (SCRIPTS_DIR / "init_and_smoke_test.py").read_text(encoding="utf-8")

    cells = [
        md_cell(
            """
# 🇨🇿 `tstt` Čeština – Krok 1/2: Příprava dat, BPE slovník a C99 Smoke Test (CPU)

> **DŮLEŽITÉ – Šetři své Colab Compute Units!**
> V menu nahoře zkontroluj **Runtime → Change runtime type → Hardware accelerator: `CPU`**.
> Tento notebook **nepotřebuje GPU** – stáhne a zabalí česká trénovací data do komprimovaných FLAC `.tar` shardů na tvůj **2TB Google Drive**, natrénuje český SentencePiece BPE slovník, sestaví výchozí `.nemo` model a rovnou ho zkusí zkonvertovat do C99 enginu [`spelabs-ai/tstt`](https://github.com/spelabs-ai/tstt), než zapneš placenou GPU.

### Co si zvolit v nastavení níže:
* **`MODE = "pilot"`** *(rychlé ověření pipeline)*: ~100 hodin češtiny (*Common Voice CS* + *VoxPopuli* + *ParCzech4Speech*, ~6 GB na Google Drive).
* **`MODE = "full"`** *(produkční kvalita)*: ~750 hodin unikátního českého audia (*Common Voice CS validated 2×* + *Common Voice CS other* + *VoxPopuli* + čistě filtrovaný *ParCzech4Speech*, celkem ~45 GB ve FLACu na Google Drive). Notebook se zastaví s chybou, pokud některý zdroj dodá výrazně méně hodin, než má.
* **`RUN_TAG`**: přípona složek s daty a během na Google Drive. Změň ji, kdykoli chceš začít s čistými daty a čistým tréninkem (hotová data a checkpointy ve složkách se stejnou příponou se znovu použijí).
* **`MODEL_VARIANT`**:
  * `parakeet-tdt_ctc-110m` – **doporučeno**: přesný 110M FastConformer-TDT model **včetně velkých písmen a české interpunkce** (~117 MB `.q8.tstt`).
  * `stt_en_conformer_ctc_small` – ultramalý 14M CTC model (~14 MB `.q8.tstt`, malá písmena bez interpunkce, ideální pro pomalé mobily a lehký WebAssembly).
"""
        ),
        code_cell(
            """
#@title 1. Nastavení projektu a připojení Google Drive
import os
import subprocess
import sys
from pathlib import Path
from google.colab import drive

MODE = "full" #@param ["pilot", "full"]
MODEL_VARIANT = "parakeet-tdt_ctc-110m" #@param ["parakeet-tdt_ctc-110m", "stt_en_conformer_ctc_small"]
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/tstt-cs" #@param {type:"string"}
RUN_TAG = "v2" #@param {type:"string"}

def run_checked(cmd: list[str]) -> None:
    \"\"\"Spustí podproces s živým streamováním výstupu do buňky a zastaví notebook při chybě.\"\"\"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Příkaz selhal (exit code {rc}): {' '.join(cmd)}")

# Automatické načtení volitelného HF_TOKEN z Colab Secrets (klíček v levém panelu), pokud existuje
try:
    from google.colab import userdata
    _tok = userdata.get("HF_TOKEN")
    if _tok:
        os.environ["HF_TOKEN"] = _tok.strip()
        print("[OK] Načten HF_TOKEN z Colab Secrets.")
except Exception:
    print("[INFO] HF_TOKEN v Colab Secrets není nastaven (veřejné datasety fungují i bez něj).")

drive.mount("/content/drive")

KEEP_PNC = (MODEL_VARIANT == "parakeet-tdt_ctc-110m")
PNC_TAG = "pnc" if KEEP_PNC else "lower"
DATA_DIR = f"{DRIVE_PROJECT_DIR}/data_{MODE}_{PNC_TAG}_{RUN_TAG}"
WORK_DIR = f"{DRIVE_PROJECT_DIR}/run_{MODE}_{MODEL_VARIANT}_{RUN_TAG}"

Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
Path("/content/scripts").mkdir(parents=True, exist_ok=True)

print(f"Složka dat na Drive   : {DATA_DIR}")
print(f"Pracovní složka běhu  : {WORK_DIR}")
print(f"Interpunkce & velká p.: {KEEP_PNC}")
"""
        ),
        code_cell(
            """
#@title 2. Instalace závislostí (na CPU zdarma)
!apt-get update -qq && apt-get install -y -qq sox libsndfile1 ffmpeg build-essential git
run_checked([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip", "Cython", "setuptools", "wheel"])
run_checked([
    sys.executable, "-m", "pip", "install", "-q",
    "pytorch-lightning>=2.4.0,<2.6.0",
    "datasets", "soundfile", "librosa", "scipy", "sentencepiece", "pyyaml", "nemo_toolkit[asr]",
])
print("[OK] Všechny balíčky nainstalovány.")
"""
        ),
        code_cell(
            "%%writefile /content/scripts/prepare_cs_data.py\n" + prep_src,
            cell_View="form",
        ),
        code_cell(
            "%%writefile /content/scripts/init_and_smoke_test.py\n" + init_src,
            cell_View="form",
        ),
        code_cell(
            """
#@title 3. Streaming českých datasetů a zabalení do FLAC `.tar` shardů na Google Drive
cmd_prep = [
    sys.executable, "/content/scripts/prepare_cs_data.py",
    "--output-dir", DATA_DIR,
    "--mode", MODE,
]
if KEEP_PNC:
    cmd_prep.append("--keep-pnc")
run_checked(cmd_prep)
"""
        ),
        code_cell(
            """
#@title 4. Trénink českého BPE slovníku, vytvoření `init_cs.nemo` a C99 `tstt` Smoke Test
run_checked([
    sys.executable, "/content/scripts/init_and_smoke_test.py",
    "--data-dir", DATA_DIR,
    "--work-dir", WORK_DIR,
    "--model-variant", MODEL_VARIANT,
    "--tstt-dir", "/content/tstt",
])

print("\\n==================================================================")
print("HOTOVO! Vše je uloženo na tvém Google Drive a kompatibilita s tstt je ověřena.")
print("Nyní otevři Notebook `02_trenink_a_export_GPU.ipynb`, zvol GPU (L4 nebo A100) a dej Run all!")
print("==================================================================")
"""
        ),
    ]
    return make_notebook(
        cells=cells,
        colab_name="01_tstt_cestina_priprava_CPU.ipynb",
        use_gpu=False,
    )


def build_notebook_02() -> dict:
    train_src = (SCRIPTS_DIR / "train_and_export.py").read_text(encoding="utf-8")

    cells = [
        md_cell(
            """
# 🚀 `tstt` Čeština – Krok 2/2: Dvoufázový GPU Fine-Tuning a Export `.q8.tstt`

> **Nastavení GPU v Colabu:**
> V menu nahoře zvol **Runtime → Change runtime type → Hardware accelerator: `A100 GPU` nebo `L4 GPU`**.
> * **L4 (24 GB VRAM)** spotřebovává jen ~3–4,5 CCU/hod (nejlepší poměr cena/výkon).
> * **A100 (40/80 GB VRAM)** spotřebovává ~8–13 CCU/hod, ale trénuje cca 2,5× rychleji.

### Odolnost proti odpojení Colabu (Auto-Resume)
Skript každých **30 minut** ukládá `last.ckpt` přímo na tvůj Google Drive (a zároveň drží 2 nejlepší modely podle českého validačního WER). Pokud ti Colab v noci spadne nebo vyprší session, **stačí notebook znovu otevřít a kliknout na *Run all*** – trénink automaticky naváže od poslední uložené půlhodiny!

### Délka tréninku
Počet kroků se odvodí z množství připravených dat (`MAX_STEPS_OVERRIDE = 0`): 24 průchodů daty v režimu `pilot`, 15 v režimu `full`. Skript ho vypíše na začátku Fáze 2. Na konci změří WER na celé testovací sadě FLEURS pro int8 model i jeho float32 předlohu.
"""
        ),
        code_cell(
            """
#@title 1. Nastavení běhu (stejné parametry včetně RUN_TAG jako v Notebooku 01) + připojení Google Drive
import os
import subprocess
import sys
from pathlib import Path
from google.colab import drive

MODE = "full" #@param ["pilot", "full"]
MODEL_VARIANT = "parakeet-tdt_ctc-110m" #@param ["parakeet-tdt_ctc-110m", "stt_en_conformer_ctc_small"]
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/tstt-cs" #@param {type:"string"}
RUN_TAG = "v2" #@param {type:"string"}
MAX_STEPS_OVERRIDE = 0 #@param {type:"integer"}
CHECKPOINT_EVERY_MINUTES = 30 #@param {type:"integer"}
EXPORT_ONLY = False #@param {type:"boolean"}

def run_checked(cmd: list[str]) -> None:
    \"\"\"Spustí podproces s živým streamováním výstupu do buňky a zastaví notebook při chybě.\"\"\"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Příkaz selhal (exit code {rc}): {' '.join(cmd)}")

drive.mount("/content/drive")
!nvidia-smi

KEEP_PNC = (MODEL_VARIANT == "parakeet-tdt_ctc-110m")
PNC_TAG = "pnc" if KEEP_PNC else "lower"
DATA_DIR = f"{DRIVE_PROJECT_DIR}/data_{MODE}_{PNC_TAG}_{RUN_TAG}"
WORK_DIR = f"{DRIVE_PROJECT_DIR}/run_{MODE}_{MODEL_VARIANT}_{RUN_TAG}"
Path("/content/scripts").mkdir(parents=True, exist_ok=True)

assert Path(DATA_DIR, "DONE.json").exists(), (
    f"Nenalezena připravená data v {DATA_DIR}! Spusť nejprve Notebook 01 na CPU."
)
print(f"[OK] Nalezena připravená data: {DATA_DIR}")
print(f"[OK] Pracovní složka a checkpointy: {WORK_DIR}")
"""
        ),
        code_cell(
            """
#@title 2. Instalace NeMo + CUDA kernelů pro TDT/RNN-T
!apt-get update -qq && apt-get install -y -qq sox libsndfile1 ffmpeg build-essential git
run_checked([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip", "Cython", "setuptools", "wheel"])
run_checked([
    sys.executable, "-m", "pip", "install", "-q",
    "pytorch-lightning>=2.4.0,<2.6.0",
    "cuda-python>=12.3", "numba", "numba-cuda",
    "soundfile", "librosa", "scipy", "sentencepiece", "pyyaml", "nemo_toolkit[asr]",
])
print("[OK] Prostředí připraveno (trénink běží v čistém podprocesu, není nutný ruční restart session).")
"""
        ),
        code_cell(
            "%%writefile /content/scripts/train_and_export.py\n" + train_src,
            cell_View="form",
        ),
        code_cell(
            """
#@title 3. Spustit dvoufázový fine-tuning + export do `.q8.tstt` + český C99 benchmark
cmd_train = [
    sys.executable, "/content/scripts/train_and_export.py",
    "--data-dir", DATA_DIR,
    "--work-dir", WORK_DIR,
    "--local-cache-dir", "/content/local_data",
    "--model-variant", MODEL_VARIANT,
    "--max-steps", str(MAX_STEPS_OVERRIDE),
    "--checkpoint-minutes", str(CHECKPOINT_EVERY_MINUTES),
    "--tstt-dir", "/content/tstt",
]
if EXPORT_ONLY:
    cmd_train.append("--export-only")
run_checked(cmd_train)
"""
        ),
        code_cell(
            """
#@title 4. (Volitelné) Živý test na vlastním mikrofonu nebo nahraném souboru 🎙️
# Poznámka: Prohlížeče vyžadují přímé kliknutí na tlačítko uvnitř buňky pro povolení mikrofonu
# (při automatickém "Run all" bez kliknutí prohlížeč vyhodí NotAllowedError).
import base64
import subprocess
from pathlib import Path
from IPython.display import Javascript, display
from google.colab import files, output

RECORD_SECONDS = 6 #@param {type:"integer"}

JS_BUTTON_RECORDER = \"\"\"
async function recordWithClick(seconds) {
  const wrap = document.createElement('div');
  wrap.style.margin = '8px 0';
  const btn = document.createElement('button');
  btn.textContent = '🎙️ Klikni sem pro nahrávání z mikrofonu (' + seconds + ' s)';
  btn.style.padding = '10px 16px';
  btn.style.fontSize = '15px';
  btn.style.cursor = 'pointer';
  const status = document.createElement('p');
  status.style.fontWeight = 'bold';
  wrap.appendChild(btn);
  wrap.appendChild(status);
  document.body.appendChild(wrap);

  await new Promise(resolve => { btn.onclick = resolve; });
  btn.disabled = true;
  status.textContent = '🔴 Nahrávám (' + seconds + ' s)... Mluv teď česky!';

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const recorder = new MediaRecorder(stream);
  const chunks = [];
  recorder.ondataavailable = e => chunks.push(e.data);
  recorder.start();

  await new Promise(resolve => setTimeout(resolve, seconds * 1000));
  recorder.stop();
  await new Promise(resolve => { recorder.onstop = resolve; });
  stream.getTracks().forEach(t => t.stop());
  status.textContent = '✅ Nahrávání dokončeno, přepisuji v C99 enginu tstt...';

  const blob = new Blob(chunks);
  const reader = new FileReader();
  reader.readAsDataURL(blob);
  return await new Promise(resolve => {
    reader.onloadend = () => resolve(reader.result.split(',')[1]);
  });
}
\"\"\"

tstt_name = "parakeet-cs-110m.q8.tstt" if MODEL_VARIANT == "parakeet-tdt_ctc-110m" else "conformer-cs-small.q8.tstt"
tstt_model_path = Path(WORK_DIR) / tstt_name
assert tstt_model_path.exists(), f"Model {tstt_model_path} zatím neexistuje."

raw_audio_path = None
try:
    display(Javascript(JS_BUTTON_RECORDER))
    b64_audio = output.eval_js(f"recordWithClick({RECORD_SECONDS})")
    raw_audio_path = Path("/tmp/mic_raw.webm")
    raw_audio_path.write_bytes(base64.b64decode(b64_audio))
except Exception as exc:
    print(f"[INFO] Mikrofon v prohlížeči nebyl povolen ({exc}).")
    print("Můžeš místo toho nahrát libovolný audio soubor (.wav, .mp3, .m4a, .ogg) z disku:")
    uploaded = files.upload()
    if uploaded:
        fname, data = next(iter(uploaded.items()))
        raw_audio_path = Path("/tmp") / fname
        raw_audio_path.write_bytes(data)

if raw_audio_path is not None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_audio_path), "-ar", "16000", "-ac", "1", "/tmp/mic_cs.wav"],
        check=True,
    )
    res = subprocess.run(
        ["/content/tstt/build/tstt", "-m", str(tstt_model_path), "-t", "4", "/tmp/mic_cs.wav"],
        capture_output=True,
        text=True,
    )
    print("\\n📝 Přepis z C99 enginu tstt:")
    print("--------------------------------------------------")
    print(res.stdout.strip())
    print("--------------------------------------------------")
    if res.stderr.strip():
        print("Rychlost / engine info:", res.stderr.strip())
"""
        ),
        code_cell(
            """
#@title 5. (Volitelné) Stáhnout hotový `.q8.tstt` soubor přímo do počítače
from pathlib import Path
from google.colab import files

tstt_name = "parakeet-cs-110m.q8.tstt" if MODEL_VARIANT == "parakeet-tdt_ctc-110m" else "conformer-cs-small.q8.tstt"
tstt_model_path = Path(WORK_DIR) / tstt_name
print(f"Model je trvale uložen na tvém Google Drive: {tstt_model_path}")
files.download(str(tstt_model_path))
"""
        ),
    ]
    return make_notebook(
        cells=cells,
        colab_name="02_tstt_cestina_trenink_GPU.ipynb",
        use_gpu=True,
    )


def main() -> None:
    nb1 = build_notebook_01()
    nb2 = build_notebook_02()

    out1 = ROOT / "01_priprava_dat_CPU.ipynb"
    out2 = ROOT / "02_trenink_a_export_GPU.ipynb"

    out1.write_text(json.dumps(nb1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out2.write_text(json.dumps(nb2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Vygenerován {out1}")
    print(f"[OK] Vygenerován {out2}")


if __name__ == "__main__":
    main()
