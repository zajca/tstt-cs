#!/usr/bin/env python3
"""
Příprava českých ASR datasetů pro fine-tuning modelů kompatibilních s tstt.

Funkce skriptu (určeno pro spuštění na bezplatném CPU runtime v Google Colabu):
1. Streamuje veřejné české datasety z Hugging Face (streaming=True -> nežere lokální disk);
   ParCzech4Speech čte přímo z jeho WebDataset .tar shardů (vždy jen jeden shard na lokálním disku).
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
import shutil
import tarfile
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Tuple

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


def contains_digit(text: str) -> bool:
    """True when the transcript writes a number with digits instead of spelling it out."""
    return any(ch.isdigit() for ch in text)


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


RepoCandidate = Tuple[str, Optional[str], Optional[str]]  # (repo_id, subset, revision)


def open_first_available_stream(
    repo_candidates: List[RepoCandidate],
    split: str,
    hf_token: Optional[str] = None,
):
    """Opens the first candidate that loads; returns (dataset, label, candidate) or None when none does."""
    from datasets import load_dataset

    for candidate in repo_candidates:
        repo_id, subset, revision = candidate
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
        except Exception as exc:
            print(f"[INFO] Přeskakuji {repo_id} ({subset}, rev={revision}, split={split}): {exc}")
            continue
        return ds, f"{repo_id} ({subset or 'default'}, split={split})", candidate
    return None


def pin_available_candidate(
    repo_candidates: List[RepoCandidate],
    split: str,
    hf_token: Optional[str] = None,
) -> RepoCandidate:
    """
    Picks the one candidate every split of a corpus is read from. Training and held-out splits must come from
    the same release, otherwise the held-out clips of one release leak into the training data of another.
    """
    opened = open_first_available_stream(repo_candidates, split, hf_token)
    if opened is None:
        raise RuntimeError(f"Žádný z kandidátů se nepodařilo otevřít (split '{split}'): {repo_candidates}")
    return opened[2]


def safe_iter_hf_dataset(
    repo_candidates: List[RepoCandidate],
    split: str,
    text_columns: List[str],
    hf_token: Optional[str] = None,
    filter_fn=None,
    on_yield: Optional[Callable[[dict], None]] = None,
) -> Iterator[Tuple[np.ndarray, str]]:
    """
    Odolný streaming iterátor přes Hugging Face audio dataset.
    Používá `Audio(decode=False)` (takže v datasets v4 na Pythonu 3.13 nenaráží na torchcodec AudioDecoder)
    a přeskakuje jednotlivé poškozené audio soubory bez pádu celého běhu.
    `on_yield` dostane celý řádek datasetu každého vráceného vzorku.
    """
    from datasets import Audio

    opened = open_first_available_stream(repo_candidates, split, hf_token)
    if opened is None:
        print(f"[VAROVÁNÍ] Žádný z kandidátů pro split '{split}' se nepodařilo otevřít: {repo_candidates}")
        return
    ds, chosen_repo, _ = opened
    # decode=False vrátí surové MP3/FLAC/WAV bajty přímo z Parquetu bez torchcodec wrapperu
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
    print(f"[OK] Připojen stream: {chosen_repo}")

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

        if on_yield is not None:
            on_yield(row)
        yield arr, text_val


@dataclass
class SourceBudget:
    name: str
    prefix: str
    # Called as open_stream(hf_token=...); yields (16 kHz mono audio, raw transcript).
    open_stream: Callable[..., Iterator[Tuple[np.ndarray, str]]]
    max_hours: float
    # The run fails when the source delivers less: it is unreachable, gated or its layout changed.
    # 0 marks an optional source (needs an HF_TOKEN with access granted on the Hub).
    min_hours: float
    upsample_reps: int = 1


def parczech_clean_filter(row: dict) -> bool:
    """
    ParCzech4Speech obsahuje jak přesné přepisy, tak volnější stenografické záznamy.
    Vybíráme pouze věty, kde oficiální stenozáznam (true_text) velmi těsně odpovídá
    skutečně vyřčeným slovům (nízká editační vzdálenost vůči Whisper zarovnání).
    `row` jsou metadata jednoho segmentu (obsah jeho `<klíč>.json`).
    """
    seg_dist = row.get("seg_edit_dist")
    n_words = row.get("n_true_words")
    if seg_dist is not None and n_words:
        # seg_edit_dist je znaková vzdálenost: 0,6 znaku na slovo odpovídá ~10 % odchylce znaků
        # mezi mluveným projevem a stenozáznamem
        if seg_dist > max(2, int(n_words * 0.6)):
            return False
    return True


@dataclass(frozen=True)
class HeldOutClips:
    """Common Voice clips reserved for validation/testing, by file, by sentence and by speaker."""

    clip_names: FrozenSet[str]
    sentences: FrozenSet[str]
    speakers: FrozenSet[str]


def cv_clip_name(path: Optional[str]) -> str:
    return os.path.basename(path or "")


def cv_sentence_key(sentence: Optional[str]) -> str:
    return " ".join((sentence or "").lower().split())


def collect_cv_heldout(
    candidate: RepoCandidate,
    splits: List[str],
    hf_token: Optional[str] = None,
) -> HeldOutClips:
    """
    Reads the clip names and sentences of the held-out Common Voice splits (no audio is decoded).
    Speakers are left empty: only the speakers of the clips written to the validation set are held out.
    """
    clip_names, sentences = set(), set()
    for split in splits:
        opened = open_first_available_stream([candidate], split, hf_token)
        if opened is None:
            raise RuntimeError(f"Nelze načíst split '{split}' z {candidate[0]} pro vyřazení validačních nahrávek.")
        ds, label, _ = opened
        for row in ds.select_columns(["path", "sentence"]):
            clip_names.add(cv_clip_name(row.get("path")))
            sentences.add(cv_sentence_key(row.get("sentence")))
        print(f"[OK] Vyřazovací seznam z {label}: celkem {len(clip_names)} nahrávek, {len(sentences)} vět")
    return HeldOutClips(frozenset(clip_names), frozenset(sentences), frozenset())


def is_cv_training_clip(row: dict, heldout: HeldOutClips) -> bool:
    """
    The `validated` and `other` splits repeat held-out clips, their sentences (read by other people) and their
    speakers (reading other sentences). All three are dropped so the validation WER measures unseen text and voices.
    """
    if cv_clip_name(row.get("path")) in heldout.clip_names:
        return False
    if cv_sentence_key(row.get("sentence")) in heldout.sentences:
        return False
    return (row.get("client_id") or "") not in heldout.speakers


def is_unflagged_cv_training_clip(row: dict, heldout: HeldOutClips) -> bool:
    """For the unreviewed `other` split: a training clip no listener has voted down."""
    return is_cv_training_clip(row, heldout) and not (row.get("down_votes") or 0)


def iter_webdataset_pairs(tar_path: Path) -> Iterator[Tuple[dict, bytes]]:
    """Yields (metadata, FLAC bytes) per sample of a WebDataset tar: adjacent `<key>.json` + `<key>.flac` members."""
    with tarfile.open(tar_path, mode="r|") as tf:
        current_key: Optional[str] = None
        meta: Optional[dict] = None
        audio: Optional[bytes] = None
        for member in tf:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            if key != current_key:
                current_key, meta, audio = key, None, None
            payload = tf.extractfile(member).read()
            if ext == "json":
                meta = json.loads(payload)
            elif ext == "flac":
                audio = payload
            if meta is not None and audio is not None:
                yield meta, audio
                meta, audio = None, None


def download_shard(repo_id: str, filename: str, scratch_dir: Path, hf_token: Optional[str], attempts: int) -> Path:
    """Downloads one dataset file to the scratch directory, retrying transient failures."""
    from huggingface_hub import hf_hub_download

    for attempt in range(1, attempts + 1):
        try:
            return Path(
                hf_hub_download(repo_id, filename, repo_type="dataset", token=hf_token, local_dir=str(scratch_dir))
            )
        # The HTTP client (and so the exception types) differs between huggingface_hub major versions.
        except Exception as exc:
            print(f"[VAROVÁNÍ] Stažení {filename} selhalo (pokus {attempt}/{attempts}): {exc}")
            if attempt == attempts:
                raise
    raise ValueError(f"attempts must be >= 1, got {attempts}")


def iter_parczech_shards(
    repo_id: str,
    shard_prefix: str,
    seed: int,
    max_repeats_per_speaker_text: int,
    download_attempts: int,
    max_consecutive_decode_errors: int,
    filter_fn: Optional[Callable[[dict], bool]] = None,
    hf_token: Optional[str] = None,
) -> Iterator[Tuple[np.ndarray, str]]:
    """
    Yields (16 kHz mono audio, official transcript) from the WebDataset shards of ParCzech4Speech.

    The shards are read with `tarfile`, not `datasets`: the latter needs torchcodec to stream audio members of
    a tar. Shards are visited in a seeded random order because they are chronological, so a partial budget
    still spans many sittings and speakers. Formulaic sentences ("Děkuji.", "Prosím, máte slovo.") are capped
    per speaker so they do not dominate the parliamentary data.
    """
    from huggingface_hub import HfApi

    shard_files = sorted(
        name
        for name in HfApi().list_repo_files(repo_id, repo_type="dataset", token=hf_token)
        if name.startswith(shard_prefix) and name.endswith(".tar")
    )
    if not shard_files:
        raise RuntimeError(f"V {repo_id} nejsou žádné soubory {shard_prefix}*.tar - změnila se struktura datasetu?")
    random.Random(seed).shuffle(shard_files)
    print(f"[OK] Připojen zdroj: {repo_id} ({len(shard_files)} shardů {shard_prefix}*.tar)")

    repeats: Counter = Counter()
    consecutive_errors = 0
    scratch_dir = Path(tempfile.mkdtemp(prefix="parczech_shard_"))
    try:
        for shard_name in shard_files:
            local_path = download_shard(repo_id, shard_name, scratch_dir, hf_token, download_attempts)
            try:
                for meta, flac_bytes in iter_webdataset_pairs(local_path):
                    text = meta.get("true_text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    if filter_fn is not None and not filter_fn(meta):
                        continue
                    if (meta.get("speaker_text_cnt") or 1) > 1:
                        repeat_key = (meta.get("speaker"), text)
                        if repeats[repeat_key] >= max_repeats_per_speaker_text:
                            continue
                        repeats[repeat_key] += 1
                    try:
                        arr = decode_audio_to_16k_mono({"bytes": flac_bytes})
                    except (RuntimeError, ValueError, OSError) as exc:
                        consecutive_errors += 1
                        print(f"[VAROVÁNÍ] Poškozené audio v {shard_name}: {exc}")
                        if consecutive_errors >= max_consecutive_decode_errors:
                            raise RuntimeError(
                                f"{consecutive_errors} poškozených nahrávek za sebou v {shard_name}, končím."
                            ) from exc
                        continue
                    consecutive_errors = 0
                    if arr is None or arr.size == 0:
                        continue
                    yield arr, text
            finally:
                local_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def ensure_source_floor(src: SourceBudget, delivered_hours: float) -> None:
    """Stops the run when a source delivered less than its floor, so nobody trains on a fraction of the data."""
    if delivered_hours < src.min_hours:
        raise RuntimeError(
            f"Zdroj '{src.name}' dodal jen {delivered_hours:.1f} h, očekáváno alespoň {src.min_hours:.1f} h. "
            "Zdroj je nedostupný, zamčený nebo změnil strukturu - příprava dat se zastavuje, "
            "aby se netrénovalo na zlomku dat."
        )


def build_training_budgets(
    mode: str,
    keep_pnc: bool,
    cv_candidate: RepoCandidate,
    cv_heldout: HeldOutClips,
    seed: int,
) -> List[SourceBudget]:
    cv_filter = partial(is_cv_training_clip, heldout=cv_heldout)
    # `validated` holds every clip confirmed by listeners; the official `train` split is a third of it
    # (one recording per sentence).
    cv_validated = partial(
        safe_iter_hf_dataset,
        repo_candidates=[cv_candidate],
        split="validated",
        text_columns=["sentence", "text"],
        filter_fn=cv_filter,
    )
    # `other` are clips still waiting for a second listener; about 96 % of the reviewed Czech clips pass.
    cv_other = partial(
        safe_iter_hf_dataset,
        repo_candidates=[cv_candidate],
        split="other",
        text_columns=["sentence", "text"],
        filter_fn=partial(is_unflagged_cv_training_clip, heldout=cv_heldout),
    )
    # With punctuation only `raw_text` qualifies: `normalized_text` is lowercase without punctuation and would
    # teach the model both styles.
    voxpopuli = partial(
        safe_iter_hf_dataset,
        repo_candidates=[
            ("facebook/voxpopuli", "cs", None),
            ("facebook/voxpopuli", "cs", "refs/convert/parquet"),
        ],
        split="train",
        text_columns=["raw_text"] if keep_pnc else ["normalized_text"],
    )
    parczech = partial(
        iter_parczech_shards,
        repo_id="ufal/parczech4speech-segmented",
        shard_prefix="data/train-",
        seed=seed,
        max_repeats_per_speaker_text=3,
        download_attempts=5,
        max_consecutive_decode_errors=50,
        filter_fn=parczech_clean_filter,
    )

    if mode == "pilot":
        # ~100 hodin (~6 GB ve FLACu): rychlé ověření celé pipeline před plným během
        return [
            SourceBudget(
                name="Common Voice CS (validated)",
                prefix="cv",
                open_stream=cv_validated,
                max_hours=30.0,
                min_hours=15.0,
            ),
            SourceBudget(
                name="VoxPopuli CS",
                prefix="vp",
                open_stream=voxpopuli,
                max_hours=20.0,
                min_hours=15.0,
            ),
            SourceBudget(
                name="ParCzech4Speech (čistě filtrované věty)",
                prefix="pc",
                open_stream=parczech,
                max_hours=50.0,
                min_hours=45.0,
            ),
        ]

    # Režim "full": ~750 hodin unikátního audia (~45 GB ve FLACu). Čtená řeč z domácích mikrofonů
    # (Common Voice) tvoří zhruba třetinu, zbytek jsou parlamentní projevy.
    return [
        SourceBudget(
            name="Common Voice CS (validated, 2x s akustickou perturbací)",
            prefix="cv",
            open_stream=cv_validated,
            max_hours=100.0,
            min_hours=15.0,
            upsample_reps=2,
        ),
        SourceBudget(
            name="Common Voice CS (other)",
            prefix="cvo",
            open_stream=cv_other,
            max_hours=250.0,
            min_hours=90.0,
        ),
        SourceBudget(
            name="VoxPopuli CS",
            prefix="vp",
            open_stream=voxpopuli,
            max_hours=65.0,
            min_hours=20.0,
        ),
        SourceBudget(
            name="YodaLingua Czech (volitelný, vyžaduje schválený přístup na Hugging Face)",
            prefix="yl",
            open_stream=partial(
                safe_iter_hf_dataset,
                repo_candidates=[("Thomcles/YodaLingua-Czech", None, None)],
                split="train",
                text_columns=["text", "sentence"],
            ),
            max_hours=85.0,
            min_hours=0.0,
        ),
        SourceBudget(
            name="ParCzech4Speech (čistě filtrované věty)",
            prefix="pc",
            open_stream=parczech,
            max_hours=500.0,
            min_hours=450.0,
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
        help="'pilot' (~100 h, ~6 GB) pro rychlé ověření, 'full' (~750 h, ~45 GB) pro produkční kvalitu",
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
        help="Počet .tar shardů (0 = automaticky 16 pro pilot, 64 pro full)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-digit-utterances",
        action="store_true",
        default=False,
        help="Ponechat v tréninku i věty, jejichž přepis píše čísla číslicemi (výchozí: vyřadit je)",
    )
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    num_shards = args.num_shards or (16 if args.mode == "pilot" else 64)

    done_marker = args.output_dir / "DONE.json"
    if done_marker.exists():
        print(f"[HOTOVO] Data v {args.output_dir} už jsou připravena ({done_marker}). Přeskakuji stahování.")
        return

    print(
        f"=== Spouštím přípravu českých dat (mode={args.mode}, keep_pnc={args.keep_pnc}, shards={num_shards}) ==="
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cv_candidates: List[RepoCandidate] = [
        ("deepdml/common_voice_26_0", "cs", None),
        ("fsicoli/common_voice_22_0", "cs", None),
        ("fixie-ai/common_voice_17_0", "cs", None),
    ]
    cv_candidate = pin_available_candidate(cv_candidates, split="validation", hf_token=hf_token)
    print(f"[OK] Common Voice se čte z {cv_candidate[0]}")
    cv_heldout = collect_cv_heldout(cv_candidate, splits=["validation", "test"], hf_token=hf_token)

    # 1. Validační sada: začátek splitu `validation` z Common Voice. Vzniká před trénovacími daty,
    # protože mluvčí jejích nahrávek se z tréninku vyřazují.
    print("\n--- Připravuji validační sadu (cca 2 hodiny) ---")
    val_speakers = set()

    def iter_val_samples() -> Iterator[Tuple[str, np.ndarray, str]]:
        stream = safe_iter_hf_dataset(
            [cv_candidate],
            split="validation",
            text_columns=["sentence", "text"],
            hf_token=hf_token,
            on_yield=lambda row: val_speakers.add(row.get("client_id") or ""),
        )
        for idx, (arr, txt) in enumerate(stream):
            yield f"val_{idx:06d}", arr, txt

    val_manifest = args.output_dir / "val" / "val_manifest.json"
    val_count, val_hours = write_flat_split(
        iter_val_samples(),
        out_dir=args.output_dir / "val",
        manifest_path=val_manifest,
        keep_pnc=args.keep_pnc,
        max_hours=2.0,
    )
    print(f"[OK] Validační sada: {val_count} vět ({val_hours:.2f} h, {len(val_speakers)} mluvčích) -> {val_manifest}")
    if val_count == 0:
        raise RuntimeError(f"Validační sada z {cv_candidate[0]} je prázdná - bez ní nelze vybírat nejlepší checkpoint.")
    # Only the speakers of the validation set are kept out of training: the full `validation` and `test`
    # splits hold most Czech speakers, including the ones with tens of thousands of clips.
    cv_heldout = replace(cv_heldout, speakers=frozenset(val_speakers))

    # 2. Trénovací data
    budgets = build_training_budgets(
        args.mode,
        keep_pnc=args.keep_pnc,
        cv_candidate=cv_candidate,
        cv_heldout=cv_heldout,
        seed=args.seed,
    )
    source_stats: Dict[str, float] = {}
    train_shards_dir = args.output_dir / "train_shards"
    writer = ShardedTarWriter(train_shards_dir, num_shards=num_shards, seed=args.seed)
    rng = random.Random(args.seed)

    for src in budgets:
        print(f"\n--- Zpracovávám zdroj: {src.name} (cíl: max {src.max_hours:.1f} h unikátního audia) ---")
        src_unique_hours = 0.0
        src_idx = 0
        stream = src.open_stream(hf_token=hf_token)

        for audio_arr, raw_text in stream:
            dur = float(len(audio_arr)) / 16000.0
            norm_text = normalize_czech_text(raw_text, keep_pnc=args.keep_pnc)
            if not is_valid_utterance(norm_text, dur):
                continue
            # Common Voice spells numbers out; digits in the other corpora would teach the model two
            # spellings of the same spoken words.
            if not args.keep_digit_utterances and contains_digit(norm_text):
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

        # Releases the source (the ParCzech reader deletes its downloaded shard) once the budget is filled.
        stream.close()
        source_stats[src.name] = round(src_unique_hours, 2)
        print(f"--- Hotovo {src.name}: načteno {src_unique_hours:.2f} unikátních hodin ({src_idx} vět) ---")
        ensure_source_floor(src, src_unique_hours)

    if writer.total_samples < 100:
        raise RuntimeError(
            "Nepodařilo se stáhnout dostatek trénovacích vzorků! Zkontroluj připojení nebo nastav HF_TOKEN."
        )

    global_manifest, corpus_txt = writer.close_and_write_manifests()
    print(f"\n[OK] Trénovací shardy zapsány: {writer.total_samples} vzorků ({writer.total_hours:.2f} h)")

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
