#!/usr/bin/env python3
"""
Natrénování českého BPE slovníku, bezpečná výměna hlavy modelu v NeMo (se zachováním TDT duration výstupů)
a okamžitý end-to-end smoke test konverze do C99 enginu `spelabs-ai/tstt` ještě na bezplatném CPU.

Díky tomuto kroku máš 100% jistotu, že výsledný .nemo model půjde zkonvertovat do `.q8.tstt`
a spustit v C99 binárce `tstt` s českým UTF-8 slovníkem dřív, než utratíš jedinou GPU jednotku.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path
from typing import Optional

import numpy as np


MODEL_PRESETS = {
    "parakeet-tdt_ctc-110m": {
        "hf_name": "nvidia/parakeet-tdt_ctc-110m",
        "is_tdt": True,
        "keep_pnc_default": True,
    },
    "stt_en_conformer_ctc_small": {
        "hf_name": "nvidia/stt_en_conformer_ctc_small",
        "is_tdt": False,
        "keep_pnc_default": False,
    },
}


CZECH_ALPHABET_SEED_PNC = (
    "Příliš žluťoučký kůň úpěl ďábelské ódy. "
    "PŘÍLIŠ ŽLUŤOUČKÝ KŮŇ ÚPĚL ĎÁBELSKÉ ÓDY? "
    "A B C Č D Ď E É Ě F G H CH I Í J K L M N Ň O Ó P Q R Ř S Š T Ť U Ú Ů V W X Y Ý Z Ž "
    "a b c č d ď e é ě f g h ch i í j k l m n ň o ó p q r ř s š t ť u ú ů v w x y ý z ž "
    "0 1 2 3 4 5 6 7 8 9 , . ? ! : -"
)

CZECH_ALPHABET_SEED_LOWER = (
    "příliš žluťoučký kůň úpěl ďábelské ódy "
    "a b c č d ď e é ě f g h ch i í j k l m n ň o ó p q r ř s š t ť u ú ů v w x y ý z ž "
    "0 1 2 3 4 5 6 7 8 9"
)


def train_czech_bpe_tokenizer(
    corpus_txt: Path,
    tokenizer_dir: Path,
    vocab_size: int,
    keep_pnc: bool,
) -> Path:
    """
    Natrénuje český SentencePiece BPE slovník přes nativní NeMo `create_spt_model`
    (s fallbackem na přímý `sentencepiece`), včetně garance pokrytí celé české abecedy.
    """
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tok_model = tokenizer_dir / "tokenizer.model"
    tok_vocab = tokenizer_dir / "tokenizer.vocab"
    vocab_txt = tokenizer_dir / "vocab.txt"

    if tok_model.exists() and (tok_vocab.exists() or vocab_txt.exists()):
        print(f"[INFO] Český tokenizer už existuje v {tokenizer_dir}, přeskakuji přetrénování.")
        return tokenizer_dir

    # Přidáme garantovaný seed všech českých znaků, aby žádná hláska nespadla do <unk>
    seeded_corpus = tokenizer_dir / "seeded_corpus.txt"
    seed_line = CZECH_ALPHABET_SEED_PNC if keep_pnc else CZECH_ALPHABET_SEED_LOWER
    with (
        open(corpus_txt, "r", encoding="utf-8") as src,
        open(seeded_corpus, "w", encoding="utf-8") as dst,
    ):
        for _ in range(25):
            dst.write(seed_line + "\n")
        shutil.copyfileobj(src, dst)

    print(f"=== Trénuji český SentencePiece BPE tokenizer (vocab_size={vocab_size}, keep_pnc={keep_pnc}) ===")
    try:
        from nemo.collections.common.tokenizers.sentencepiece_tokenizer import create_spt_model

        create_spt_model(
            data_file=str(seeded_corpus),
            vocab_size=vocab_size,
            sample_size=-1,
            do_lower_case=not keep_pnc,
            tokenizer_type="bpe",
            output_dir=str(tokenizer_dir),
            character_coverage=1.0,
            bos=False,
            eos=False,
            pad=False,
            byte_fallback=False,
        )
    except Exception as exc:
        print(f"[INFO] Fallback na přímý sentencepiece trainer ({exc})")
        import sentencepiece as spm

        prefix = str(tokenizer_dir / "tokenizer")
        spm.SentencePieceTrainer.Train(
            input=str(seeded_corpus),
            model_prefix=prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
            byte_fallback=False,
            normalization_rule_name="identity",
        )
        sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
        # NeMo vocab.txt konvence: tokeny od indexu 1 (bez <unk> na indexu 0) nebo celý seznam
        # Zkontrolujeme přes SentencePieceTokenizer v NeMo níže; standardně 1 token na řádek bez <unk>:
        pieces = []
        for idx in range(1, sp.get_piece_size()):
            piece = sp.id_to_piece(idx)
            pieces.append(piece)
        vocab_txt.write_text("\n".join(pieces) + "\n", encoding="utf-8")

    seeded_corpus.unlink(missing_ok=True)
    assert tok_model.exists(), f"Chybí {tok_model}!"
    print(f"[OK] Tokenizer uložen do {tokenizer_dir}")
    return tokenizer_dir


def build_initial_czech_nemo(
    model_variant: str,
    corpus_txt: Path,
    tokenizer_dir: Path,
    output_nemo: Path,
    keep_pnc: bool,
) -> Path:
    """
    Načte anglický předtrénovaný model z Hugging Face, zachová 100 % architektury
    (včetně TDT `tdt_durations` a `num_extra_outputs`), vymění tokenizer za český
    o identické velikosti slovníku a přenese váhy `preprocessor` + `encoder`.
    """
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
    from omegaconf import open_dict

    preset = MODEL_PRESETS[model_variant]
    print(f"=== Stahuji výchozí model {preset['hf_name']} na CPU ===")
    base_model = nemo_asr.models.ASRModel.from_pretrained(
        model_name=preset["hf_name"],
        map_location=torch.device("cpu"),
    )
    base_model.eval()

    orig_vocab_size = int(base_model.tokenizer.vocab_size)
    print(f"[INFO] Původní model: třída={type(base_model).__name__}, vocab_size={orig_vocab_size}")

    # Natrénujeme český BPE slovník na PŘESNĚ stejnou velikost (např. 1024),
    # takže všechny dimenzionální zarovnání v tstt (int8 SIMD matice) zůstanou 1:1.
    train_czech_bpe_tokenizer(
        corpus_txt=corpus_txt,
        tokenizer_dir=tokenizer_dir,
        vocab_size=orig_vocab_size,
        keep_pnc=keep_pnc,
    )

    cfg = copy.deepcopy(base_model.cfg)
    with open_dict(cfg):
        # Odstraníme staré interní cesty k anglickým artefaktům tokenizeru
        cfg.tokenizer.dir = str(tokenizer_dir.resolve())
        cfg.tokenizer.type = "bpe"
        for stale_key in ["model_path", "vocab_path", "spe_tokenizer_vocab"]:
            if stale_key in cfg.tokenizer:
                del cfg.tokenizer[stale_key]

        # Vypneme případné neexistující interní NVIDIA cesty k datasetům při konstrukci
        for ds_key in ["train_ds", "validation_ds", "test_ds"]:
            if ds_key in cfg and cfg[ds_key] is not None:
                cfg[ds_key].manifest_filepath = None
                if "tarred_audio_filepaths" in cfg[ds_key]:
                    cfg[ds_key].tarred_audio_filepaths = None
                if "is_tarred" in cfg[ds_key]:
                    cfg[ds_key].is_tarred = False

    print("=== Konstruuji český model se zachováním plné TDT/CTC konfigurace ===")
    model_cls = type(base_model)
    cs_model = model_cls(cfg=cfg)

    # Přenést předtrénovaný akustický frontend a FastConformer/Conformer enkodér
    cs_model.preprocessor.load_state_dict(base_model.preprocessor.state_dict(), strict=True)
    cs_model.encoder.load_state_dict(base_model.encoder.state_dict(), strict=True)

    # Kontroly konzistence dimenzí a české diakritiky
    assert cs_model.tokenizer.vocab_size == orig_vocab_size, (
        f"Nesedí velikost slovníku: {cs_model.tokenizer.vocab_size} != {orig_vocab_size}"
    )

    if preset["is_tdt"]:
        orig_joint_out = int(base_model.joint.num_classes_with_blank)
        new_joint_out = int(cs_model.joint.num_classes_with_blank)
        assert new_joint_out == orig_joint_out, (
            f"Chyba TDT dimenze joint sítě: {new_joint_out} != {orig_joint_out} "
            "(zkontroluj num_extra_outputs / tdt_durations)!"
        )
        print(
            f"[OK] TDT Joint výstupy zachovány: {new_joint_out} "
            f"(vocab={orig_vocab_size} + blank=1 + tdt_durations={new_joint_out - orig_vocab_size - 1})"
        )

    pangram = (
        "Příliš žluťoučký kůň úpěl ďábelské ódy."
        if keep_pnc
        else "příliš žluťoučký kůň úpěl ďábelské ódy"
    )
    ids = cs_model.tokenizer.text_to_ids(pangram)
    unk_id = getattr(cs_model.tokenizer, "unk_id", 0)
    # V SentencePiece je <unk> id=0; v NeMo wrapperu zkontrolujeme zpětný dekód
    decoded = cs_model.tokenizer.ids_to_text(ids)
    print(f"[TEST TOKENIZERU] '{pangram}' -> {len(ids)} BPE tokenů -> '{decoded}'")
    assert decoded == pangram, f"Chyba round-trip dekódování češtiny: '{decoded}' != '{pangram}' (unk_id={unk_id})"

    output_nemo.parent.mkdir(parents=True, exist_ok=True)
    cs_model.save_to(str(output_nemo))
    size_mb = output_nemo.stat().st_size / (1024 * 1024)
    print(f"[OK] Výchozí český model uložen: {output_nemo} ({size_mb:.1f} MB)")
    return output_nemo


def write_test_wav(wav_path: Path, sample_flac: Optional[Path] = None) -> Path:
    """Vytvoří 16kHz 16-bit mono WAV pro kouřový test C99 binárky tstt."""
    import soundfile as sf

    if sample_flac and sample_flac.exists():
        data, sr = sf.read(str(sample_flac), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=-1)
        assert sr == 16000, f"Očekáváno 16kHz audio, nalezeno {sr} Hz"
    else:
        # Syntetický 2s signál s jemným šumem + tónem
        t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
        data = 0.1 * np.sin(2.0 * np.pi * 220.0 * t) + 0.02 * np.random.randn(32000).astype(np.float32)

    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return wav_path


def run_tstt_smoke_test(
    nemo_path: Path,
    tstt_repo_dir: Path,
    out_tstt_path: Path,
    is_tdt: bool,
    sample_flac: Optional[Path] = None,
) -> Path:
    """
    Naklonuje a zkompiluje `spelabs-ai/tstt`, převede `.nemo` checkpoint na `.q8.tstt`
    a spustí C99 binárku `build/tstt` na testovacím WAV souboru.
    """
    if not (tstt_repo_dir / "Makefile").exists():
        print(f"=== Klonuji spelabs-ai/tstt do {tstt_repo_dir} ===")
        tstt_repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/spelabs-ai/tstt.git", str(tstt_repo_dir)],
            check=True,
        )

    print("=== Kompiluji C99 engine tstt (`make`) ===")
    subprocess.run(["make"], cwd=str(tstt_repo_dir), check=True)
    tstt_bin = tstt_repo_dir / "build" / "tstt"
    assert tstt_bin.exists(), f"Nenalezena zkompilovaná binárka {tstt_bin}"

    out_tstt_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nemo_extract_") as tmp_extract:
        print(f"=== Rozbaluji {nemo_path.name} a spouštím tools/convert.py ===")
        with tarfile.open(nemo_path, mode="r:*") as tf:
            tf.extractall(tmp_extract)

        cmd = [
            sys.executable,
            str(tstt_repo_dir / "tools" / "convert.py"),
            tmp_extract,
            str(out_tstt_path),
            "--quant",
            "q8",
            "--fold-ln",
        ]
        if is_tdt:
            cmd.append("--tdt")

        subprocess.run(cmd, cwd=str(tstt_repo_dir), check=True)

    tstt_mb = out_tstt_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Kvantizovaný .tstt soubor vytvořen: {out_tstt_path} ({tstt_mb:.1f} MB)")

    # Ověření načtení modelu a běhu inference v C99 binárce
    with tempfile.TemporaryDirectory(prefix="tstt_wav_") as tmp_wav_dir:
        wav_file = write_test_wav(Path(tmp_wav_dir) / "test_cs.wav", sample_flac=sample_flac)
        help_res = subprocess.run(
            [str(tstt_bin), "--help"],
            capture_output=True,
            text=True,
        )
        help_out = (help_res.stdout or "") + (help_res.stderr or "")

        # Nativní tvar CLI v spelabs-ai/tstt: `build/tstt -m model.q8.tstt audio.wav`
        candidate_cmds = [
            [str(tstt_bin), "-m", str(out_tstt_path), str(wav_file)],
            [str(tstt_bin), "transcribe", str(out_tstt_path), str(wav_file)],
            [str(tstt_bin), str(out_tstt_path), str(wav_file)],
        ]
        ran_ok = False
        for cli_cmd in candidate_cmds:
            res = subprocess.run(cli_cmd, capture_output=True, text=True)
            if res.returncode == 0:
                print(f"[OK] C99 binárka `tstt` úspěšně proběhla ({' '.join(cli_cmd[1:])}):")
                if res.stderr.strip():
                    print(f"     Engine info: {res.stderr.strip()}")
                print(f"     Výstup (zatím nenatrénované hlavy): {res.stdout.strip()!r}")
                ran_ok = True
                break

        if not ran_ok:
            print("[INFO] Výpis `build/tstt --help` pro kontrolu CLI argumentů:")
            print(help_out)
            raise RuntimeError(
                "Konverze do .tstt proběhla, ale nepodařilo se automaticky trefit CLI argumenty `build/tstt`."
            )

    return out_tstt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inicializace českého NeMo modelu a tstt C99 smoke test")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Složka vytvořená skriptem prepare_cs_data.py",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Pracovní složka projektu na Google Drive (např. /content/drive/MyDrive/tstt-cs/run_pilot)",
    )
    parser.add_argument(
        "--model-variant",
        choices=list(MODEL_PRESETS.keys()),
        default="parakeet-tdt_ctc-110m",
    )
    parser.add_argument(
        "--tstt-dir",
        type=Path,
        default=Path("/content/tstt"),
        help="Kam naklonovat a zkompilovat spelabs-ai/tstt",
    )
    parser.add_argument("--skip-smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    import json

    done_meta = json.loads((args.data_dir / "DONE.json").read_text(encoding="utf-8"))
    keep_pnc = bool(done_meta["keep_pnc"])
    corpus_txt = Path(done_meta["train_corpus_txt"])

    preset = MODEL_PRESETS[args.model_variant]
    tokenizer_dir = args.work_dir / f"tokenizer_{args.model_variant}"
    init_nemo_path = args.work_dir / f"init_cs_{args.model_variant}.nemo"

    if not init_nemo_path.exists():
        build_initial_czech_nemo(
            model_variant=args.model_variant,
            corpus_txt=corpus_txt,
            tokenizer_dir=tokenizer_dir,
            output_nemo=init_nemo_path,
            keep_pnc=keep_pnc,
        )
    else:
        print(f"[INFO] Výchozí {init_nemo_path} již existuje, přeskakuji reinicializaci.")

    if not args.skip_smoke_test:
        # Zkusíme vzít první reálný FLAC z validační sady
        val_audio_dir = args.data_dir / "val" / "audio"
        sample_flacs = sorted(val_audio_dir.glob("*.flac")) if val_audio_dir.exists() else []
        sample_flac = sample_flacs[0] if sample_flacs else None

        smoke_tstt = args.work_dir / f"smoke_untrained_{args.model_variant}.q8.tstt"
        run_tstt_smoke_test(
            nemo_path=init_nemo_path,
            tstt_repo_dir=args.tstt_dir,
            out_tstt_path=smoke_tstt,
            is_tdt=preset["is_tdt"],
            sample_flac=sample_flac,
        )
        # Nepotřebujeme držet 117MB netrénovaný smoke soubor na Drivu, uvolníme místo
        smoke_tstt.unlink(missing_ok=True)
        print("\n=== SMOKE TEST KOMPLETNÍ: Pipeline NeMo -> convert.py -> C99 tstt je 100% funkční! ===")


if __name__ == "__main__":
    main()
