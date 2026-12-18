#!/usr/bin/env python3
"""
Dvoufázový GPU fine-tuning českého modelu v NeMo + automatický export do C99 formátu `.q8.tstt`.

Klíčové vlastnosti pro Google Colab (Google AI Pro - 200 CCU):
1. Rychlé zkopírování FLAC `.tar` shardů z Google Drive na lokální NVMe SSD (`/content/local_data`),
   aby čtení přes FUSE mount nebrzdilo A100 / L4 GPU.
2. Automatická detekce GPU (A100 / L4 / T4) a volba optimální přesnosti (`bf16-mixed` / `16-mixed`),
   `batch_size` a `accumulate_grad_batches` (efektivní batch ~128).
3. Fáze 1 (Head Warmup, ~1 200 kroků): zamrazený FastConformer enkodér, rychle se zkalibruje
   nově inicializovaný český BPE dekodér, TDT joint síť a CTC hlava bez rozbití akustických vah.
4. Fáze 2 (Plný end-to-end fine-tuning): rozmrazený celý model, CosineAnnealing LR, SpecAugment,
   ukládání `last.ckpt` každých 30 minut přímo na Google Drive + automatický resume po výpadku Colabu.
5. Po dokončení (nebo při přepnutí `--export-only`) vyexportuje `.nemo`, zkompiluje C99 `tstt`,
   vytvoří finální `.q8.tstt` na Google Drive a na celé testovací sadě změří WER int8 modelu
   i jeho float32 předlohy přímo v C99 binárce `tstt`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import wave
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf


# Passes over the training data in Stage 2 when --max-steps is 0. The small pilot set needs more passes
# for the freshly initialised Czech decoder to converge.
STAGE2_EPOCHS = {"pilot": 24, "full": 15}
# Optimizer-step batch (micro-batch x gradient accumulation) every GPU profile is tuned to.
TARGET_EFFECTIVE_BATCH = 128

MODEL_PRESETS = {
    "parakeet-tdt_ctc-110m": {
        "is_tdt": True,
        "out_tstt_name": "parakeet-cs-110m.q8.tstt",
        "stage2_lr": 1.2e-4,
    },
    "stt_en_conformer_ctc_small": {
        "is_tdt": False,
        "out_tstt_name": "conformer-cs-small.q8.tstt",
        "stage2_lr": 2.0e-4,
    },
}


def get_lightning_module_for_model(asr_model):
    """Vrátí stejný Lightning namespace (`lightning.pytorch` vs `pytorch_lightning`), jaký používá NeMo."""
    mro_modules = " ".join(cls.__module__ for cls in type(asr_model).__mro__)
    if "lightning.pytorch" in mro_modules:
        import lightning.pytorch as pl

        return pl
    import pytorch_lightning as pl

    return pl


def stage_data_to_local_ssd(drive_data_dir: Path, local_data_dir: Path) -> dict:
    """
    Zkopíruje FLAC .tar shardy a validační/testovací data z Google Drive na rychlý lokální SSD
    a přepíše cesty ve validačním/testovacím manifestu na lokální `/content/local_data/...`.
    """
    meta = json.loads((drive_data_dir / "DONE.json").read_text(encoding="utf-8"))
    local_done = local_data_dir / "LOCAL_READY.json"

    if local_done.exists():
        print(f"[OK] Data už jsou připravena na lokálním SSD: {local_data_dir}")
        return json.loads(local_done.read_text(encoding="utf-8"))

    print(f"=== Kopíruji FLAC shardy z {drive_data_dir} na rychlý lokální disk {local_data_dir} ===")
    local_data_dir.mkdir(parents=True, exist_ok=True)

    for sub in ["train_shards", "val", "test_fleurs"]:
        src_sub = drive_data_dir / sub
        dst_sub = local_data_dir / sub
        if src_sub.exists() and not dst_sub.exists():
            shutil.copytree(src_sub, dst_sub)

    def rewrite_flat_manifest(src_manifest: Path, local_split_dir: Path) -> Path:
        dst_manifest = local_split_dir / src_manifest.name
        audio_dir = local_split_dir / "audio"
        lines_out = []
        with open(src_manifest, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if not line.strip():
                    continue
                item = json.loads(line)
                fname = Path(item["audio_filepath"]).name
                item["audio_filepath"] = str((audio_dir / fname).resolve())
                lines_out.append(json.dumps(item, ensure_ascii=False))
        dst_manifest.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
        return dst_manifest

    num_shards = int(meta["num_shards"])
    local_train_dir = local_data_dir / "train_shards"
    local_val_manifest = rewrite_flat_manifest(Path(meta["val_manifest"]), local_data_dir / "val")

    if (local_data_dir / "test_fleurs" / "test_manifest.json").exists():
        local_test_manifest = rewrite_flat_manifest(
            Path(meta["test_manifest"]), local_data_dir / "test_fleurs"
        )
    else:
        local_test_manifest = local_val_manifest

    local_meta = dict(meta)
    local_meta["train_tarred_manifest"] = str((local_train_dir / "tarred_audio_manifest.json").resolve())
    local_meta["train_tarred_glob"] = str((local_train_dir / f"audio_{{0..{num_shards - 1}}}.tar").resolve())
    local_meta["val_manifest"] = str(local_val_manifest.resolve())
    local_meta["test_manifest"] = str(local_test_manifest.resolve())

    local_done.write_text(json.dumps(local_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Kopírování na lokální SSD hotovo ({meta['total_train_hours']} h trénovacích dat).")
    return local_meta


def detect_gpu_profile(is_tdt: bool, override_batch_size: int = 0) -> Dict[str, object]:
    """Zvolí optimální batch_size, grad accumulation a mixed precision podle připojené GPU v Colabu."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Nebyla detekována žádná CUDA GPU! V Google Colabu přepni Runtime -> Change runtime type -> A100 nebo L4 GPU."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    gpu_name = props.name
    bf16_ok = torch.cuda.is_bf16_supported()
    precision = "bf16-mixed" if bf16_ok else "16-mixed"

    if vram_gb >= 38.0:  # A100 40GB / 80GB, H100
        bs = 32 if is_tdt else 64
    elif vram_gb >= 21.0:  # NVIDIA L4 24GB, RTX 3090/4090
        bs = 16 if is_tdt else 32
    else:  # NVIDIA T4 16GB
        bs = 8 if is_tdt else 24

    if override_batch_size > 0:
        bs = override_batch_size

    accum = max(1, round(TARGET_EFFECTIVE_BATCH / bs))

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    profile = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "precision": precision,
        "batch_size": bs,
        "accumulate_grad_batches": accum,
        "num_workers": min(4, os.cpu_count() or 2),
    }
    print(f"=== Detekovaný GPU profil: {profile} ===")
    return profile


def configure_model_dataloaders_and_optim(
    asr_model,
    local_meta: dict,
    batch_size: int,
    num_workers: int,
    lr: float,
    warmup_steps: int,
) -> None:
    """Nastaví tarred trénovací DataLoader, validační DataLoader a AdamW + CosineAnnealing."""
    from omegaconf import OmegaConf, open_dict

    train_cfg = {
        "manifest_filepath": local_meta["train_tarred_manifest"],
        "tarred_audio_filepaths": local_meta["train_tarred_glob"],
        "is_tarred": True,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": True,
        "shuffle_n": 2048,
        "shard_strategy": "scatter",
        "num_workers": num_workers,
        "pin_memory": True,
        "min_duration": 1.0,
        "max_duration": 20.0,
        "trim_silence": False,
    }

    val_cfg = {
        "manifest_filepath": local_meta["val_manifest"],
        "is_tarred": False,
        "sample_rate": 16000,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
    }

    optim_cfg = {
        "name": "adamw",
        "lr": lr,
        "betas": [0.9, 0.98],
        "weight_decay": 1e-3,
        "sched": {
            "name": "CosineAnnealing",
            "warmup_steps": warmup_steps,
            "min_lr": 1e-6,
        },
    }

    with open_dict(asr_model.cfg):
        asr_model.cfg.train_ds = OmegaConf.create(train_cfg)
        asr_model.cfg.validation_ds = OmegaConf.create(val_cfg)
        asr_model.cfg.optim = OmegaConf.create(optim_cfg)

    asr_model.setup_training_data(asr_model.cfg.train_ds)
    asr_model.setup_validation_data(asr_model.cfg.validation_ds)
    asr_model.setup_optimization(asr_model.cfg.optim)


def auto_stage2_steps(total_train_samples: int, epochs: int, effective_batch: int) -> int:
    """Optimizer steps needed for `epochs` passes over the training set."""
    if total_train_samples <= 0 or epochs <= 0 or effective_batch <= 0:
        raise ValueError(
            f"Cannot derive the step count from samples={total_train_samples}, epochs={epochs}, "
            f"effective_batch={effective_batch}"
        )
    return math.ceil(total_train_samples * epochs / effective_batch)


def normalize_for_wer(text: str) -> str:
    """Lowercase without punctuation: the usual ASR scoring, independent of capitalisation and commas."""
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def compute_simple_wer(refs: List[str], hyps: List[str]) -> float:
    """Výpočet Word Error Rate (WER) bez závislosti na externích balíčcích."""
    total_words = 0
    total_edits = 0
    for ref, hyp in zip(refs, hyps):
        r_words = ref.strip().split()
        h_words = hyp.strip().split()
        if not r_words:
            continue
        # Wagner-Fischer Levenshtein na úrovni slov
        dp = list(range(len(h_words) + 1))
        for i, rw in enumerate(r_words, start=1):
            prev = dp[0]
            dp[0] = i
            for j, hw in enumerate(h_words, start=1):
                temp = dp[j]
                cost = 0 if rw == hw else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = temp
        total_edits += dp[-1]
        total_words += len(r_words)
    return (total_edits / max(total_words, 1)) * 100.0


def convert_nemo_to_tstt(nemo_dir: str, out_path: Path, tstt_repo_dir: Path, quant: str, is_tdt: bool) -> None:
    """Runs tools/convert.py of the tstt repository on an extracted `.nemo` directory."""
    cmd = [
        sys.executable,
        str(tstt_repo_dir / "tools" / "convert.py"),
        nemo_dir,
        str(out_path),
        "--quant",
        quant,
        "--fold-ln",
    ]
    if is_tdt:
        cmd.append("--tdt")
    subprocess.run(cmd, cwd=str(tstt_repo_dir), check=True)


def write_eval_wavs(entries: List[dict], wav_dir: Path) -> List[Tuple[str, Path, str]]:
    """Converts the manifest audio to the 16-bit WAV the C99 binary reads; returns (id, wav path, reference)."""
    items: List[Tuple[str, Path, str]] = []
    for idx, item in enumerate(entries):
        flac_path = Path(item["audio_filepath"])
        if not flac_path.exists():
            raise FileNotFoundError(f"Testovací nahrávka z manifestu neexistuje: {flac_path}")
        data, sr = sf.read(str(flac_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=-1)
        utt_id = f"eval_{idx:05d}"
        wav_path = wav_dir / f"{utt_id}.wav"
        pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        items.append((utt_id, wav_path, item["text"].strip()))
    return items


def transcribe_with_tstt(tstt_bin: Path, model_path: Path, items: List[Tuple[str, Path, str]], threads: int) -> List[str]:
    """Transcribes all items in one run of the C99 binary (list mode: `id<TAB>wav` in, `id<TAB>text` out)."""
    with tempfile.TemporaryDirectory(prefix="tstt_eval_list_") as list_dir:
        list_path = Path(list_dir) / "list.tsv"
        list_path.write_text("".join(f"{utt_id}\t{wav_path}\n" for utt_id, wav_path, _ in items), encoding="utf-8")
        res = subprocess.run(
            [str(tstt_bin), "-m", str(model_path), "-t", str(threads), "-l", str(list_path)],
            capture_output=True,
            text=True,
        )
    if res.returncode != 0:
        raise RuntimeError(f"`tstt` selhal na {model_path.name} (exit code {res.returncode}): {res.stderr.strip()[-2000:]}")
    hyps_by_id: Dict[str, str] = {}
    for line in res.stdout.splitlines():
        utt_id, _, hyp = line.partition("\t")
        hyps_by_id[utt_id] = hyp.strip()
    missing = [utt_id for utt_id, _, _ in items if utt_id not in hyps_by_id]
    if missing:
        raise RuntimeError(f"`tstt` nevrátil přepis pro {len(missing)} nahrávek (např. {missing[0]}).")
    return [hyps_by_id[utt_id] for utt_id, _, _ in items]


def export_to_tstt_and_benchmark(
    nemo_path: Path,
    out_tstt_path: Path,
    tstt_repo_dir: Path,
    is_tdt: bool,
    test_manifest_path: Path,
    num_preview_samples: int = 12,
    eval_threads: int = 4,
) -> None:
    """
    Převede natrénovaný `.nemo` model na `.q8.tstt` a přímo v C99 binárce `build/tstt` změří WER
    na celé testovací sadě - pro int8 soubor i pro float32 konverzi téhož modelu, takže je vidět,
    kolik chyb přidává kvantizace a kolik jich má model sám.
    """
    if not (tstt_repo_dir / "Makefile").exists():
        tstt_repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/spelabs-ai/tstt.git", str(tstt_repo_dir)],
            check=True,
        )

    subprocess.run(["make"], cwd=str(tstt_repo_dir), check=True)
    tstt_bin = tstt_repo_dir / "build" / "tstt"

    entries = []
    with open(test_manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    out_tstt_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="final_nemo_extract_") as tmp_extract:
        print(f"\n=== Exportuji {nemo_path.name} -> {out_tstt_path.name} (int8 kvantizace + fold-ln) ===")
        with tarfile.open(nemo_path, mode="r:*") as tf:
            tf.extractall(tmp_extract)
        convert_nemo_to_tstt(tmp_extract, out_tstt_path, tstt_repo_dir, quant="q8", is_tdt=is_tdt)
        size_mb = out_tstt_path.stat().st_size / (1024 * 1024)
        print(f"[HOTOVO] Finální C99/Wasm model uložen na Google Drive: {out_tstt_path} ({size_mb:.1f} MB)")

        if not entries:
            print("[INFO] Testovací manifest je prázdný, vyhodnocení přeskočeno.")
            return

        print(f"\n=== Vyhodnocení v C99 enginu `tstt` na {len(entries)} větách z {test_manifest_path} ===")
        with tempfile.TemporaryDirectory(prefix="tstt_eval_") as eval_dir:
            items = write_eval_wavs(entries, Path(eval_dir))
            refs = [ref for _, _, ref in items]
            hyps_q8 = transcribe_with_tstt(tstt_bin, out_tstt_path, items, eval_threads)

            f32_path = Path(eval_dir) / "reference.f32.tstt"
            convert_nemo_to_tstt(tmp_extract, f32_path, tstt_repo_dir, quant="f32", is_tdt=is_tdt)
            hyps_f32 = transcribe_with_tstt(tstt_bin, f32_path, items, eval_threads)

    for idx in range(min(num_preview_samples, len(refs))):
        print(f"\n[{idx + 1:02d}] REF : {refs[idx]}")
        print(f"     TSTT: {hyps_q8[idx]}")

    norm_refs = [normalize_for_wer(r) for r in refs]
    print(f"\n>>> WER na {len(refs)} testovacích větách (malá písmena, bez interpunkce) <<<")
    for label, hyps in (("int8 (.q8.tstt)", hyps_q8), ("float32 předloha", hyps_f32)):
        wer_norm = compute_simple_wer(norm_refs, [normalize_for_wer(h) for h in hyps])
        wer_verbatim = compute_simple_wer(refs, hyps)
        print(f"    {label:<18}: {wer_norm:6.2f} %   (doslovně včetně velkých písmen a interpunkce: {wer_verbatim:.2f} %)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dvoufázový GPU fine-tuning českého modelu pro tstt")
    parser.add_argument("--data-dir", type=Path, required=True, help="Složka s připravenými daty na Google Drive")
    parser.add_argument("--work-dir", type=Path, required=True, help="Pracovní složka běhu na Google Drive")
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=Path("/content/local_data"),
        help="Rychlý lokální NVMe adresář v Colabu pro kopii FLAC shardů",
    )
    parser.add_argument(
        "--model-variant",
        choices=list(MODEL_PRESETS.keys()),
        default="parakeet-tdt_ctc-110m",
    )
    parser.add_argument(
        "--warmup-head-steps",
        type=int,
        default=1200,
        help="Počet kroků Fáze 1 (adaptace nové české hlavy se zamrznutým enkodérem)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Počet trénovacích kroků Fáze 2 (0 = automaticky podle množství dat: "
        f"{STAGE2_EPOCHS['pilot']} průchodů daty pro pilot, {STAGE2_EPOCHS['full']} pro full)",
    )
    parser.add_argument("--batch-size", type=int, default=0, help="Ruční přepsání micro-batch size")
    parser.add_argument(
        "--checkpoint-minutes",
        type=int,
        default=30,
        help="Jak často ukládat průběžný last.ckpt na Google Drive (ochrana proti odpojení Colabu)",
    )
    parser.add_argument("--tstt-dir", type=Path, default=Path("/content/tstt"))
    parser.add_argument(
        "--export-only",
        action="store_true",
        default=False,
        help="Přeskočit trénink a rovnou vyexportovat poslední/nejlepší checkpoint do .q8.tstt",
    )
    args = parser.parse_args()

    import torch

    # Kompatibilita s PyTorch 2.16+ (odstraněný torch.jit.script) a pytorch-lightning 2.6+ (odstraněný NeptuneLogger)
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn=None, *a, **kw: (fn if fn is not None else (lambda f: f))
    try:
        import pytorch_lightning.loggers as _pll

        if not hasattr(_pll, "NeptuneLogger"):
            _pll.NeptuneLogger = object
    except Exception:
        pass

    import nemo.collections.asr as nemo_asr

    preset = MODEL_PRESETS[args.model_variant]
    init_nemo_path = args.work_dir / f"init_cs_{args.model_variant}.nemo"
    stage1_nemo_path = args.work_dir / f"stage1_head_warmed_{args.model_variant}.nemo"
    ckpt_dir = args.work_dir / f"checkpoints_stage2_{args.model_variant}"
    final_nemo_path = args.work_dir / f"final_cs_{args.model_variant}.nemo"
    final_tstt_path = args.work_dir / preset["out_tstt_name"]

    if not init_nemo_path.exists():
        raise FileNotFoundError(
            f"Nenalezen výchozí model {init_nemo_path}! Spusť nejprve Notebook 01 (CPU příprava dat a inicializace)."
        )

    local_meta = stage_data_to_local_ssd(args.data_dir, args.local_cache_dir)
    mode = local_meta["mode"]
    stage2_max_steps = args.max_steps or auto_stage2_steps(
        total_train_samples=int(local_meta["total_train_samples"]),
        epochs=STAGE2_EPOCHS[mode],
        effective_batch=TARGET_EFFECTIVE_BATCH,
    )
    print(
        f"[INFO] Fáze 2: {stage2_max_steps} kroků "
        f"({local_meta['total_train_samples']} vět, {local_meta['total_train_hours']} h trénovacích dat)"
    )

    if not args.export_only:
        gpu_prof = detect_gpu_profile(is_tdt=preset["is_tdt"], override_batch_size=args.batch_size)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        last_ckpt = ckpt_dir / "last.ckpt"

        # ------------------------------------------------------------------
        # FÁZE 1: Rychlé zahřátí nové české hlavy se zamrznutým enkodérem
        # ------------------------------------------------------------------
        if not stage1_nemo_path.exists() and not last_ckpt.exists() and args.warmup_head_steps > 0:
            print(
                f"\n=== FÁZE 1: Zahřívání české výstupní hlavy ({args.warmup_head_steps} kroků, enkodér zamrazen) ==="
            )
            model_s1 = nemo_asr.models.ASRModel.restore_from(
                restore_path=str(init_nemo_path),
                map_location=torch.device("cpu"),
            )
            pl = get_lightning_module_for_model(model_s1)

            trainer_s1 = pl.Trainer(
                accelerator="gpu",
                devices=1,
                precision=gpu_prof["precision"],
                max_steps=args.warmup_head_steps,
                accumulate_grad_batches=gpu_prof["accumulate_grad_batches"],
                gradient_clip_val=1.0,
                log_every_n_steps=25,
                limit_val_batches=0.0,
                enable_checkpointing=False,
            )
            model_s1.set_trainer(trainer_s1)
            configure_model_dataloaders_and_optim(
                asr_model=model_s1,
                local_meta=local_meta,
                batch_size=gpu_prof["batch_size"],
                num_workers=gpu_prof["num_workers"],
                lr=3.0e-4,
                warmup_steps=min(200, max(50, args.warmup_head_steps // 5)),
            )

            # Zamrazit akustický frontend a FastConformer enkodér
            model_s1.preprocessor.freeze()
            model_s1.encoder.freeze()

            trainer_s1.fit(model_s1)
            model_s1.encoder.unfreeze()
            model_s1.save_to(str(stage1_nemo_path))
            print(f"[OK] Fáze 1 dokončena a uložena do {stage1_nemo_path}")

            del trainer_s1, model_s1
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # FÁZE 2: Plný end-to-end fine-tuning s auto-resume z Google Drive
        # ------------------------------------------------------------------
        base_for_stage2 = stage1_nemo_path if stage1_nemo_path.exists() else init_nemo_path
        print(f"\n=== FÁZE 2: Plný end-to-end fine-tuning ({stage2_max_steps} kroků) ===")
        model_s2 = nemo_asr.models.ASRModel.restore_from(
            restore_path=str(base_for_stage2),
            map_location=torch.device("cpu"),
        )
        model_s2.encoder.unfreeze()
        pl = get_lightning_module_for_model(model_s2)

        # Dva oddělené checkpoint callbacky (best-practice v Lightningu):
        # 1) Nejlepší 2 modely podle `val_wer` vždy po validaci
        ckpt_cb_best = pl.callbacks.ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="best-step-{step:06d}-wer-{val_wer:.4f}",
            monitor="val_wer",
            mode="min",
            save_top_k=2,
            save_last=False,
        )
        # 2) Průběžný `last.ckpt` každých N minut přímo na Google Drive (pro auto-resume po výpadku Colabu)
        ckpt_cb_last = pl.callbacks.ModelCheckpoint(
            dirpath=str(ckpt_dir),
            save_top_k=0,
            save_last=True,
            train_time_interval=timedelta(minutes=args.checkpoint_minutes),
        )
        lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval="step")

        # V Lightningu se `val_check_interval` počítá v micro-batchích, násobíme accumulate_grad_batches
        val_every_n_batches = 500 * int(gpu_prof["accumulate_grad_batches"])

        trainer_s2 = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision=gpu_prof["precision"],
            max_steps=stage2_max_steps,
            accumulate_grad_batches=gpu_prof["accumulate_grad_batches"],
            gradient_clip_val=1.0,
            val_check_interval=val_every_n_batches,
            check_val_every_n_epoch=None,
            log_every_n_steps=25,
            callbacks=[ckpt_cb_best, ckpt_cb_last, lr_monitor],
            default_root_dir=str(args.work_dir / "lightning_logs"),
        )
        model_s2.set_trainer(trainer_s2)
        configure_model_dataloaders_and_optim(
            asr_model=model_s2,
            local_meta=local_meta,
            batch_size=gpu_prof["batch_size"],
            num_workers=gpu_prof["num_workers"],
            lr=preset["stage2_lr"],
            warmup_steps=min(1000, max(200, stage2_max_steps // 10)),
        )

        resume_path = str(last_ckpt) if last_ckpt.exists() else None
        if resume_path:
            print(f"[AUTO-RESUME] Nalezen existující checkpoint na Google Drive, navazuji z: {resume_path}")

        trainer_s2.fit(model_s2, ckpt_path=resume_path)

        # Načíst nejlepší checkpoint podle val_wer (pokud existuje), jinak aktuální váhy
        best_ckpt_path = ckpt_cb_best.best_model_path
        if best_ckpt_path and Path(best_ckpt_path).exists():
            print(f"[INFO] Načítám nejlepší dosažený checkpoint podle val_wer: {best_ckpt_path}")
            ckpt_state = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            if "state_dict" in ckpt_state:
                model_s2.load_state_dict(ckpt_state["state_dict"], strict=True)

        model_s2.eval()
        model_s2.save_to(str(final_nemo_path))
        print(f"[OK] Finální český NeMo model uložen: {final_nemo_path}")

        del trainer_s2, model_s2
        torch.cuda.empty_cache()

    else:
        # --export-only: pokud ještě neexistuje final_nemo_path, sestavíme ho z best/last .ckpt
        if not final_nemo_path.exists():
            candidates = sorted(
                ckpt_dir.glob("best-step-*.ckpt"),
                key=lambda p: float(p.stem.split("-wer-")[-1]) if "-wer-" in p.stem else 999.0,
            )
            chosen_ckpt = candidates[0] if candidates else (ckpt_dir / "last.ckpt")
            if not chosen_ckpt.exists():
                raise FileNotFoundError(f"Nenalezen ani {final_nemo_path}, ani checkpoint v {ckpt_dir}")
            print(f"[EXPORT-ONLY] Rekonstruuji .nemo model z checkpointu {chosen_ckpt}")
            base_nemo = stage1_nemo_path if stage1_nemo_path.exists() else init_nemo_path
            model_exp = nemo_asr.models.ASRModel.restore_from(
                restore_path=str(base_nemo),
                map_location=torch.device("cpu"),
            )
            ckpt_state = torch.load(str(chosen_ckpt), map_location="cpu", weights_only=False)
            model_exp.load_state_dict(ckpt_state["state_dict"], strict=True)
            model_exp.eval()
            model_exp.save_to(str(final_nemo_path))

    # Finální konverze do C99/Wasm `.q8.tstt` + živý český benchmark
    export_to_tstt_and_benchmark(
        nemo_path=final_nemo_path,
        out_tstt_path=final_tstt_path,
        tstt_repo_dir=args.tstt_dir,
        is_tdt=preset["is_tdt"],
        test_manifest_path=Path(local_meta["test_manifest"]),
    )


if __name__ == "__main__":
    main()
