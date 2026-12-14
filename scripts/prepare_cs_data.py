#!/usr/bin/env python3
"""
Příprava českých ASR datasetů pro fine-tuning modelů kompatibilních s tstt.

Funkce skriptu (určeno pro spuštění na bezplatném CPU runtime v Google Colabu):
1. Streamuje veřejné české datasety z Hugging Face (streaming=True -> nežere lokální disk).
2. Čistí a normalizuje české přepisy:
   - Režim PnC (pro Parakeet-TDT 110M): zachovává velká písmena a českou interpunkci.
   - Režim lowercase (pro Conformer-CTC Small 14M): převádí na malá písmena bez interpunkce.
3. Resampluje audio na 16 kHz mono, volitelně aplikuje lehkou speed-perturbaci u upsamplovaných
   vzorků Common Voice a ukládá přímo do komprimovaných FLAC .tar shardů (NeMo WebDataset formát).
   - Důležité: názvy souborů uvnitř .tar obsahují tečku výhradně před příponou `.flac`
     (kvůli parsování klíčů ve WebDatasetu).
4. Vytváří validační sadu a čistý testovací benchmark (FLEURS cs_cz) jako samostatné FLAC soubory.
5. Ukládá čistý textový korpus (`train_corpus.txt`) pro natrénování českého SentencePiece BPE slovníku.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import tarfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf


# Povolené znaky pro češtinu (písmena s diakritikou, číslice, základní interpunkce pro PnC)
CS_LETTERS = (
    "abcdefghijklmnopqrstuvwxyz"
    "áčďéěíňóřšťúůýž"
    "äöüß"  # občasná jména v přepisech, sjednocujeme níže pokud chceme čistou češtinu
)
ALLOWED_LOWER_RE = re.compile(r"[^a-záčďéěíňóřšťúůýž0-9\s]")
ALLOWED_PNC_RE = re.compile(r"[^a-zA-ZáčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9\s.,?!:\-]")
MULTI_SPACE_RE = re.compile(r"\s+")

QUOTE_MAP = str.maketrans(
    {
        "„": '"',
        "“": '"',
        "”": '"',
        "‚": "'",
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "−": "-",
        "\u00a0": " ",
    }
)


def normalize_czech_text(text: str, keep_pnc: bool = True) -> str:
    """Vyčistí přepis pro český BPE tokenizer."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.strip()).translate(QUOTE_MAP)
    # Odstraníme uvozovky a závorky, které v mluvené řeči nejsou akusticky slyšet
    text = re.sub(r'["\'()\[\]{}<>«»„“”]', " ", text)
    # Středník zjednodušíme na čárku
    text = text.replace(";", ",")
    text = text.replace("…", ".")

    if keep_pnc:
        text = ALLOWED_PNC_RE.sub(" ", text)
        # Oprava mezer před interpunkcí ("Dobrý den , pane ." -> "Dobrý den, pane.")
        text = re.sub(r"\s+([.,?!:])", r"\1", text)
        # Zamezení vícenásobné interpunkci
        text = re.sub(r"([.,?!:])\1+", r"\1", text)
    else:
        text = text.lower()
        text = ALLOWED_LOWER_RE.sub(" ", text)

    text = MULTI_SPACE_RE.sub(" ", text).strip()
    # Odstranění osiřelé pomlčky na začátku/konci
    text = text.strip("- ").strip()
    return text


def is_valid_utterance(
    text: str,
    duration: float,
    min_dur: float = 1.0,
    max_dur: float = 20.0,
) -> bool:
    """Základní kontroly kvality zarovnání audia a textu."""
    if duration < min_dur or duration > max_dur:
        return False
    if len(text) < 2:
        return False
    # Musí obsahovat alespoň jedno písmeno
    if not any(ch.isalpha() for ch in text):
        return False
    # Kontrola rychlosti řeči (znaků za sekundu) - odfiltruje ustřižené audio i halucinace
    cps = len(text) / max(duration, 0.1)
    if cps < 2.0 or cps > 32.0:
        return False
    return True


def speed_perturb_1d(waveform: np.ndarray, factor: float) -> np.ndarray:
    """Rychlá lineární interpolace pro jemnou speed perturbaci (0.95x / 1.05x) na CPU."""
    if abs(factor - 1.0) < 1e-4 or waveform.size < 160:
        return waveform
    new_len = int(round(waveform.shape[0] / factor))
    if new_len < 160:
        return waveform
    old_idx = np.linspace(0.0, 1.0, num=waveform.shape[0], endpoint=False)
    new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(new_idx, old_idx, waveform).astype(np.float32)


def encode_flac_bytes(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Zakóduje mono float32 pole do 16-bit FLAC bajtů v paměti."""
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=-1)
    waveform = np.clip(waveform, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, waveform, sample_rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


class ShardedTarWriter:
    """
    Zapisuje audio vzorky přímo do N paralelně otevřených .tar shardů v náhodném pořadí.
    Každý shard tak obsahuje rovnoměrně promíchaný mix všech zdrojových korpusů
    bez nutnosti ukládat stovky GB rozbalených souborů na dočasný disk.
    """

    def __init__(self, output_dir: Path, num_shards: int, seed: int = 42) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sharded_manifests_dir = self.output_dir / "sharded_manifests"
        self.sharded_manifests_dir.mkdir(parents=True, exist_ok=True)

        self.num_shards = num_shards
        self.rng = random.Random(seed)
        self.tars: List[tarfile.TarFile] = [
            tarfile.open(self.output_dir / f"audio_{i}.tar", mode="w")
            for i in range(num_shards)
        ]
        self.shard_entries: List[List[dict]] = [[] for _ in range(num_shards)]
        self.total_hours = 0.0
        self.total_samples = 0

    def add_sample(
        self,
        safe_stem: str,
        flac_bytes: bytes,
        duration: float,
        text: str,
    ) -> None:
        # WebDataset dělí jméno souboru podle PRVNÍ tečky! Kmen nesmí obsahovat '.' ani '/'.
        clean_stem = re.sub(r"[^a-zA-Z0-9_]", "_", safe_stem)
        arcname = f"{clean_stem}.flac"
        shard_id = self.rng.randrange(self.num_shards)

        info = tarfile.TarInfo(name=arcname)
        info.size = len(flac_bytes)
        self.tars[shard_id].addfile(info, io.BytesIO(flac_bytes))

        entry = {
            "audio_filepath": arcname,
            "duration": round(float(duration), 3),
            "text": text,
            "shard_id": shard_id,
        }
        self.shard_entries[shard_id].append(entry)
        self.total_hours += duration / 3600.0
        self.total_samples += 1

    def close_and_write_manifests(self) -> Tuple[Path, Path]:
        for tf in self.tars:
            tf.close()

        global_manifest_path = self.output_dir / "tarred_audio_manifest.json"
        corpus_txt_path = self.output_dir / "train_corpus.txt"

        with (
            open(global_manifest_path, "w", encoding="utf-8") as g_out,
            open(corpus_txt_path, "w", encoding="utf-8") as txt_out,
        ):
            for shard_id, entries in enumerate(self.shard_entries):
                shard_manifest_path = (
                    self.sharded_manifests_dir / f"manifest_{shard_id}.json"
                )
                with open(shard_manifest_path, "w", encoding="utf-8") as s_out:
                    for item in entries:
                        line = json.dumps(item, ensure_ascii=False)
                        g_out.write(line + "\n")
                        s_out.write(line + "\n")
                        txt_out.write(item["text"] + "\n")

        return global_manifest_path, corpus_txt_path


def write_flat_split(
    samples: Iterable[Tuple[str, np.ndarray, str]],
    out_dir: Path,
    manifest_path: Path,
    keep_pnc: bool,
    max_hours: float,
) -> Tuple[int, float]:
    """Zapíše netarovaný validační nebo testovací split (jednotlivé FLAC soubory + JSONL manifest)."""
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    hours = 0.0
    with open(manifest_path, "w", encoding="utf-8") as f_out:
        for stem, audio_arr, raw_text in samples:
            dur = float(len(audio_arr)) / 16000.0
            norm_text = normalize_czech_text(raw_text, keep_pnc=keep_pnc)
            if not is_valid_utterance(norm_text, dur, min_dur=0.8, max_dur=25.0):
                continue

            clean_stem = re.sub(r"[^a-zA-Z0-9_]", "_", stem)
            flac_path = (audio_dir / f"{clean_stem}.flac").resolve()
            flac_bytes = encode_flac_bytes(audio_arr, 16000)
            flac_path.write_bytes(flac_bytes)

            entry = {
                "audio_filepath": str(flac_path),
                "duration": round(dur, 3),
                "text": norm_text,
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1
            hours += dur / 3600.0
            if hours >= max_hours:
                break

    return count, hours


def resample_1d_to_16k(waveform: np.ndarray, orig_sr: int) -> np.ndarray:
    """Kvalitní polyfázový anti-aliased resampling na 16 kHz (s fallbackem na lineární interpolaci)."""
    if orig_sr == 16000 or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(16000, int(orig_sr))
        up = 16000 // g
        down = int(orig_sr) // g
        return resample_poly(waveform, up, down).astype(np.float32)
    except Exception:
        new_len = max(1, int(round(waveform.shape[0] * 16000.0 / float(orig_sr))))
        old_idx = np.linspace(0.0, 1.0, num=waveform.shape[0], endpoint=False)
        new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(new_idx, old_idx, waveform).astype(np.float32)


def _to_mono_1d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # soundfile vrací (frames, channels), torchcodec/torchaudio (channels, frames)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            return arr.mean(axis=0, dtype=np.float32)
        return arr.mean(axis=-1, dtype=np.float32)
    return arr.reshape(-1).astype(np.float32)


def decode_audio_to_16k_mono(audio_obj) -> Optional[np.ndarray]:
    """
    Univerzální dekodér pro Hugging Face `datasets` v2 / v3 / v4:
    1) `Audio(decode=False)` -> dict `{"bytes": ..., "path": ...}` (nejrychlejší, obchází torchcodec)
    2) `datasets` v4 `torchcodec.decoders.AudioDecoder` (má `.get_all_samples()`, není subscriptable!)
    3) Klasický dict `{"array": ..., "sampling_rate": ...}`
    """
    if audio_obj is None:
        return None

    # Případ A: datasets v4 torchcodec AudioDecoder (nelze na něj volat `"array" in audio_obj`!)
    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        raw_data = samples.data
        if hasattr(raw_data, "detach"):
            raw_data = raw_data.detach().cpu().float().numpy()
        sr = int(getattr(samples, "sample_rate", 16000))
        return resample_1d_to_16k(_to_mono_1d(raw_data), sr)

    # Případ B: klasický slovník z Audio(decode=False) nebo staršího Audio(sampling_rate=16000)
    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None:
            sr = int(audio_obj.get("sampling_rate") or 16000)
            return resample_1d_to_16k(_to_mono_1d(audio_obj["array"]), sr)

        raw_bytes = audio_obj.get("bytes")
        raw_path = audio_obj.get("path")

        if raw_bytes:
            try:
                data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                return resample_1d_to_16k(_to_mono_1d(data), int(sr))
            except Exception:
                import librosa

                data, _ = librosa.load(io.BytesIO(raw_bytes), sr=16000, mono=True)
                return np.asarray(data, dtype=np.float32)

        if raw_path and os.path.exists(raw_path):
            try:
                data, sr = sf.read(raw_path, dtype="float32", always_2d=False)
                return resample_1d_to_16k(_to_mono_1d(data), int(sr))
            except Exception:
                import librosa

                data, _ = librosa.load(raw_path, sr=16000, mono=True)
                return np.asarray(data, dtype=np.float32)

    return None


def safe_iter_hf_dataset(
    repo_candidates: List[Tuple[str, Optional[str], Optional[str]]],
    split: str,
    text_columns: List[str],
    hf_token: Optional[str] = None,
    filter_fn=None,
) -> Iterator[Tuple[np.ndarray, str]]:
    """
    Odolný streaming iterátor přes Hugging Face audio dataset.
    Používá `Audio(decode=False)` (takže v datasets v4 na Pythonu 3.13 nenaráží na torchcodec AudioDecoder)
    a přeskakuje jednotlivé poškozené audio soubory bez pádu celého běhu.
    """
    from datasets import Audio, load_dataset

    ds = None
    chosen_repo = None
    for repo_id, subset, revision in repo_candidates:
        try:
            kwargs = {"split": split, "streaming": True}
            if hf_token:
                kwargs["token"] = hf_token
            if revision:
                kwargs["revision"] = revision
            if subset:
                ds = load_dataset(repo_id, subset, **kwargs)
            else:
                ds = load_dataset(repo_id, **kwargs)
            # decode=False vrátí surové MP3/FLAC/WAV bajty přímo z Parquetu bez torchcodec wrapperu
            try:
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception:
                ds = ds.cast_column("audio", Audio(sampling_rate=16000))
            chosen_repo = f"{repo_id} ({subset or 'default'}, split={split})"
            print(f"[OK] Připojen stream: {chosen_repo}")
            break
        except Exception as exc:
            print(f"[INFO] Přeskakuji {repo_id} ({subset}, rev={revision}, split={split}): {exc}")
            ds = None

    if ds is None:
        print(f"[VAROVÁNÍ] Žádný z kandidátů pro split '{split}' se nepodařilo otevřít: {repo_candidates}")
        return

    it = iter(ds)
    consecutive_errors = 0
    while True:
        try:
            row = next(it)
            if filter_fn is not None and not filter_fn(row):
                continue

            text_val = ""
            for col in text_columns:
                val = row.get(col)
                if isinstance(val, str) and val.strip():
                    text_val = val
                    break
            if not text_val:
                continue

            arr = decode_audio_to_16k_mono(row.get("audio"))
            if arr is None or arr.size == 0:
                continue
            consecutive_errors = 0
        except StopIteration:
            break
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors <= 5:
                print(f"[VAROVÁNÍ] Chyba dekódování vzorku v {chosen_repo}: {exc}")
            if consecutive_errors >= 50:
                print(f"[VAROVÁNÍ] Příliš mnoho poškozených vzorků za sebou v {chosen_repo}, ukončuji zdroj.")
                break
            continue

        yield arr, text_val


@dataclass
class SourceBudget:
    name: str
    prefix: str
    candidates: List[Tuple[str, Optional[str], Optional[str]]]
    split: str
    text_cols: List[str]
    max_hours: float
    upsample_reps: int = 1
    filter_fn: Optional[ object ] = None


def parczech_clean_filter(row: dict) -> bool:
    """
    ParCzech4Speech obsahuje jak přesné přepisy, tak volnější stenografické záznamy.
    Vybíráme pouze věty, kde oficiální stenozáznam (true_text) velmi těsně odpovídá
    skutečně vyřčeným slovům (nízká editační vzdálenost vůči Whisper zarovnání).
    """
    seg_dist = row.get("seg_edit_dist")
    n_words = row.get("n_true_words")
    if seg_dist is not None and n_words:
        # Max ~10 % odchylka znaků / slov mezi mluveným projevem a stenozáznamem
        if seg_dist > max(2, int(n_words * 0.6)):
            return False
    return True


def build_training_budgets(mode: str, keep_pnc: bool) -> List[SourceBudget]:
    cv_candidates = [
        ("deepdml/common_voice_26_0", "cs", None),
        ("fsicoli/common_voice_22_0", "cs", None),
        ("fixie-ai/common_voice_17_0", "cs", None),
    ]
    voxpopuli_cols = ["raw_text", "normalized_text"] if keep_pnc else ["normalized_text", "raw_text"]

    if mode == "pilot":
        # ~90-110 hodin: rychlé stažení (~5 GB ve FLACu), ideální na první 2h test v Colabu
        return [
            SourceBudget(
                name="Common Voice CS",
                prefix="cv",
                candidates=cv_candidates,
                split="train",
                text_cols=["sentence", "text"],
                max_hours=75.0,
                upsample_reps=1,
            ),
            SourceBudget(
                name="VoxPopuli CS",
                prefix="vp",
                candidates=[
                    ("facebook/voxpopuli", "cs", None),
                    ("facebook/voxpopuli", "cs", "refs/convert/parquet"),
                ],
                split="train",
                text_cols=voxpopuli_cols,
                max_hours=35.0,
                upsample_reps=1,
            ),
        ]

    # Režim "full": ~450 hodin vyváženého českého mixu (~22 GB ve FLACu)
    # Vejde se pohodlně jak na Google Drive, tak na lokální NVMe v Colabu a do rozpočtu ~200 CCU.
    return [
        SourceBudget(
            name="Common Voice CS (2x s akustickou perturbací)",
            prefix="cv",
            candidates=cv_candidates,
            split="train",
            text_cols=["sentence", "text"],
            max_hours=100.0,  # 100h * 2 = ~200 efektivních hodin domácích mikrofonů
            upsample_reps=2,
        ),
        SourceBudget(
            name="VoxPopuli CS",
            prefix="vp",
            candidates=[
                ("facebook/voxpopuli", "cs", None),
                ("facebook/voxpopuli", "cs", "refs/convert/parquet"),
            ],
            split="train",
            text_cols=voxpopuli_cols,
            max_hours=65.0,
            upsample_reps=1,
        ),
        SourceBudget(
            name="YodaLingua Czech",
            prefix="yl",
            candidates=[("Thomcles/YodaLingua-Czech", None, None)],
            split="train",
            text_cols=["text", "sentence"],
            max_hours=85.0,
            upsample_reps=1,
        ),
        SourceBudget(
            name="ParCzech4Speech (čistě filtrované věty)",
            prefix="pc",
            candidates=[("ufal/parczech4speech-segmented", None, None)],
            split="train",
            text_cols=["true_text", "rec_text"],
            max_hours=150.0,
            upsample_reps=1,
            filter_fn=parczech_clean_filter,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Příprava českých dat do NeMo FLAC tar shardů")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Cílová složka (např. /content/drive/MyDrive/tstt-cs/data_pilot)",
    )
    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
        help="'pilot' (~100 h, ~5 GB) pro rychlé ověření, 'full' (~450-500 h, ~22 GB) pro produkční kvalitu",
    )
    parser.add_argument(
        "--keep-pnc",
        action="store_true",
        default=False,
        help="Zachovat velká písmena a interpunkci (zapnout pro Parakeet-TDT 110M, vypnout pro malý CTC 14M)",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help="Počet .tar shardů (0 = automaticky 16 pro pilot, 48 pro full)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    num_shards = args.num_shards or (16 if args.mode == "pilot" else 48)

    done_marker = args.output_dir / "DONE.json"
    if done_marker.exists():
        print(f"[HOTOVO] Data v {args.output_dir} už jsou připravena ({done_marker}). Přeskakuji stahování.")
        return

    print(
        f"=== Spouštím přípravu českých dat (mode={args.mode}, keep_pnc={args.keep_pnc}, shards={num_shards}) ==="
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_shards_dir = args.output_dir / "train_shards"
    writer = ShardedTarWriter(train_shards_dir, num_shards=num_shards, seed=args.seed)
    rng = random.Random(args.seed)

    budgets = build_training_budgets(args.mode, keep_pnc=args.keep_pnc)
    source_stats: Dict[str, float] = {}

    for src in budgets:
        print(f"\n--- Zpracovávám zdroj: {src.name} (cíl: max {src.max_hours:.1f} h unikátního audia) ---")
        src_unique_hours = 0.0
        src_idx = 0
        stream = safe_iter_hf_dataset(
            repo_candidates=src.candidates,
            split=src.split,
            text_columns=src.text_cols,
            hf_token=hf_token,
            filter_fn=src.filter_fn,
        )

        for audio_arr, raw_text in stream:
            dur = float(len(audio_arr)) / 16000.0
            norm_text = normalize_czech_text(raw_text, keep_pnc=args.keep_pnc)
            if not is_valid_utterance(norm_text, dur):
                continue

            # Zápis originálu
            flac_bytes = encode_flac_bytes(audio_arr, 16000)
            writer.add_sample(f"{src.prefix}_{src_idx:07d}_r0", flac_bytes, dur, norm_text)

            # Případný upsampling s jemnou speed perturbací (0.95x nebo 1.05x)
            for rep in range(1, src.upsample_reps):
                factor = rng.choice([0.95, 1.05])
                pert_arr = speed_perturb_1d(audio_arr, factor)
                pert_dur = float(len(pert_arr)) / 16000.0
                if is_valid_utterance(norm_text, pert_dur):
                    pert_bytes = encode_flac_bytes(pert_arr, 16000)
                    writer.add_sample(
                        f"{src.prefix}_{src_idx:07d}_r{rep}",
                        pert_bytes,
                        pert_dur,
                        norm_text,
                    )

            src_unique_hours += dur / 3600.0
            src_idx += 1
            if src_idx % 2000 == 0:
                print(
                    f"  [{src.prefix}] {src_idx} vět | unikátně {src_unique_hours:.2f} h | "
                    f"celkem v shardech {writer.total_hours:.2f} h"
                )
            if src_unique_hours >= src.max_hours:
                break

        source_stats[src.name] = round(src_unique_hours, 2)
        print(f"--- Hotovo {src.name}: načteno {src_unique_hours:.2f} unikátních hodin ({src_idx} vět) ---")

    if writer.total_samples < 100:
        raise RuntimeError(
            "Nepodařilo se stáhnout dostatek trénovacích vzorků! Zkontroluj připojení nebo nastav HF_TOKEN."
        )

    global_manifest, corpus_txt = writer.close_and_write_manifests()
    print(f"\n[OK] Trénovací shardy zapsány: {writer.total_samples} vzorků ({writer.total_hours:.2f} h)")

    # 2. Validační split (Common Voice validation/test nebo VoxPopuli dev)
    print("\n--- Připravuji validační sadu (cca 2 hodiny) ---")
    cv_val_candidates = [
        ("deepdml/common_voice_26_0", "cs", None),
        ("fsicoli/common_voice_22_0", "cs", None),
        ("fixie-ai/common_voice_17_0", "cs", None),
        ("facebook/voxpopuli", "cs", None),
    ]

    def iter_val_samples() -> Iterator[Tuple[str, np.ndarray, str]]:
        idx = 0
        for split_name in ["validation", "dev"]:
            for arr, txt in safe_iter_hf_dataset(
                cv_val_candidates,
                split=split_name,
                text_columns=["sentence", "raw_text", "text", "normalized_text"],
                hf_token=hf_token,
            ):
                yield f"val_{idx:06d}", arr, txt
                idx += 1

    val_manifest = args.output_dir / "val" / "val_manifest.json"
    val_count, val_hours = write_flat_split(
        iter_val_samples(),
        out_dir=args.output_dir / "val",
        manifest_path=val_manifest,
        keep_pnc=args.keep_pnc,
        max_hours=2.0,
    )
    print(f"[OK] Validační sada: {val_count} vět ({val_hours:.2f} h) -> {val_manifest}")

    # 3. Nezávislý český benchmark FLEURS (test)
    print("\n--- Připravuji nezávislý testovací benchmark FLEURS cs_cz ---")
    fleurs_candidates = [
        ("google/fleurs", "cs_cz", "refs/convert/parquet"),
        ("google/fleurs", "cs_cz", None),
    ]

    def iter_test_samples() -> Iterator[Tuple[str, np.ndarray, str]]:
        idx = 0
        for arr, txt in safe_iter_hf_dataset(
            fleurs_candidates,
            split="test",
            text_columns=["raw_transcription", "transcription", "sentence", "text"],
            hf_token=hf_token,
        ):
            yield f"fleurs_{idx:06d}", arr, txt
            idx += 1

    test_manifest = args.output_dir / "test_fleurs" / "test_manifest.json"
    test_count, test_hours = write_flat_split(
        iter_test_samples(),
        out_dir=args.output_dir / "test_fleurs",
        manifest_path=test_manifest,
        keep_pnc=args.keep_pnc,
        max_hours=3.0,
    )
    if test_count == 0:
        print("[INFO] FLEURS nebyl dostupný, použiji validační sadu i pro finální test.")
        test_manifest = val_manifest

    meta = {
        "mode": args.mode,
        "keep_pnc": args.keep_pnc,
        "num_shards": num_shards,
        "total_train_samples": writer.total_samples,
        "total_train_hours": round(writer.total_hours, 2),
        "source_unique_hours": source_stats,
        "train_tarred_manifest": str(global_manifest),
        "train_tarred_glob": str(train_shards_dir / f"audio_{{0..{num_shards - 1}}}.tar"),
        "train_corpus_txt": str(corpus_txt),
        "val_manifest": str(val_manifest),
        "val_samples": val_count,
        "test_manifest": str(test_manifest),
        "test_samples": test_count,
    }
    done_marker.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Příprava českých dat kompletní! ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
