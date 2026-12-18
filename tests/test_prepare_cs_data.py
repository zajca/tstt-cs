import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import prepare_cs_data as prep


def flac_bytes(seconds: float, sample_rate: int) -> bytes:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    buf = io.BytesIO()
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 220.0 * t), sample_rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def add_member(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def parczech_meta(text: str, **overrides) -> dict:
    meta = {
        "true_text": text,
        "speaker": "JanNovak.1970",
        "dur": 2.0,
        "n_true_words": len(text.split()),
        "seg_edit_dist": 0.0,
        "speaker_text_cnt": 1,
    }
    meta.update(overrides)
    return meta


def write_shard(path: Path, samples: list) -> None:
    with tarfile.open(path, mode="w") as tf:
        for idx, (meta, audio) in enumerate(samples):
            add_member(tf, f"{idx:010d}.json", json.dumps(meta).encode())
            add_member(tf, f"{idx:010d}.flac", audio)


def test_contains_digit():
    assert prep.contains_digit("Bylo jich 15.")
    assert not prep.contains_digit("Bylo jich patnáct.")


def test_parczech_filter_reads_segment_metadata():
    assert prep.parczech_clean_filter({"seg_edit_dist": 2.0, "n_true_words": 3})
    assert prep.parczech_clean_filter({"seg_edit_dist": 6.0, "n_true_words": 10})
    assert not prep.parczech_clean_filter({"seg_edit_dist": 7.0, "n_true_words": 10})


def test_cv_training_clip_drops_heldout_file_sentence_and_speaker():
    heldout = prep.HeldOutClips(
        clip_names=frozenset({"common_voice_cs_1.mp3"}),
        sentences=frozenset({"dobrý den."}),
        speakers=frozenset({"speaker-test"}),
    )
    keep = {"path": "/x/cs_validated_0/common_voice_cs_9.mp3", "sentence": "Jiná věta.", "client_id": "speaker-a"}
    assert prep.is_cv_training_clip(keep, heldout)
    assert not prep.is_cv_training_clip({**keep, "path": "/other/dir/common_voice_cs_1.mp3"}, heldout)
    assert not prep.is_cv_training_clip({**keep, "sentence": "  Dobrý   den. "}, heldout)
    assert not prep.is_cv_training_clip({**keep, "client_id": "speaker-test"}, heldout)


def test_collect_cv_heldout_reads_clips_and_sentences_of_every_split(monkeypatch):
    class FakeSplit:
        def __init__(self, rows):
            self.rows = rows

        def select_columns(self, columns):
            return [{key: row[key] for key in columns} for row in self.rows]

    splits = {
        "validation": [{"client_id": "val-speaker", "path": "/a/clip_1.mp3", "sentence": "První věta."}],
        "test": [{"client_id": "test-speaker", "path": "/a/clip_2.mp3", "sentence": "Druhá věta."}],
    }
    monkeypatch.setattr(
        prep,
        "open_first_available_stream",
        lambda candidates, split, hf_token=None: (FakeSplit(splits[split]), split, candidates[0]),
    )

    heldout = prep.collect_cv_heldout(("repo", "cs", None), splits=["validation", "test"])

    assert heldout.clip_names == {"clip_1.mp3", "clip_2.mp3"}
    assert heldout.sentences == {"první věta.", "druhá věta."}
    assert heldout.speakers == frozenset()
    assert prep.is_cv_training_clip({"path": "/b/clip_9.mp3", "sentence": "Třetí věta.", "client_id": "test-speaker"}, heldout)


def test_unreviewed_clip_with_a_down_vote_is_not_used():
    heldout = prep.HeldOutClips(frozenset(), frozenset(), frozenset())
    clip = {"path": "/a/clip_3.mp3", "sentence": "Věta.", "client_id": "speaker-a", "down_votes": 0}
    assert prep.is_unflagged_cv_training_clip(clip, heldout)
    assert not prep.is_unflagged_cv_training_clip({**clip, "down_votes": 1}, heldout)


def test_iter_webdataset_pairs_matches_members_by_key(tmp_path):
    shard = tmp_path / "shard.tar"
    audio = flac_bytes(1.0, 16000)
    with tarfile.open(shard, mode="w") as tf:
        add_member(tf, "0000000000.json", json.dumps({"true_text": "první"}).encode())
        add_member(tf, "0000000000.flac", audio)
        add_member(tf, "0000000001.json", json.dumps({"true_text": "bez zvuku"}).encode())
        add_member(tf, "0000000002.flac", audio)
        add_member(tf, "0000000002.json", json.dumps({"true_text": "zvuk před metadaty"}).encode())
    pairs = list(prep.iter_webdataset_pairs(shard))
    assert [meta["true_text"] for meta, _ in pairs] == ["první", "zvuk před metadaty"]
    assert all(payload == audio for _, payload in pairs)


@pytest.fixture
def fake_parczech_hub(tmp_path, monkeypatch):
    """Serves local tar files in place of the Hugging Face Hub; returns the directory the shards go to."""
    import huggingface_hub

    hub_dir = tmp_path / "hub"
    (hub_dir / "data").mkdir(parents=True)
    downloads = []

    class FakeApi:
        def list_repo_files(self, repo_id, repo_type=None, token=None):
            return sorted(f"data/{p.name}" for p in (hub_dir / "data").iterdir()) + ["README.md"]

    def fake_download(repo_id, filename, scratch_dir, hf_token, attempts):
        target = Path(scratch_dir) / Path(filename).name
        target.write_bytes((hub_dir / filename).read_bytes())
        downloads.append(target)
        return target

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(prep, "download_shard", fake_download)
    return hub_dir, downloads


def read_parczech(**overrides):
    options = {
        "repo_id": "ufal/parczech4speech-segmented",
        "shard_prefix": "data/train-",
        "seed": 1,
        "max_repeats_per_speaker_text": 2,
        "download_attempts": 1,
        "max_consecutive_decode_errors": 2,
        "filter_fn": prep.parczech_clean_filter,
    }
    options.update(overrides)
    return list(prep.iter_parczech_shards(**options))


def test_parczech_reader_resamples_filters_and_caps_repeats(fake_parczech_hub):
    hub_dir, downloads = fake_parczech_hub
    audio_48k = flac_bytes(2.0, 48000)
    write_shard(
        hub_dir / "data" / "train-0000.tar",
        [
            (parczech_meta("Vážené kolegyně, vážení kolegové."), audio_48k),
            (parczech_meta("Stenozáznam se od řeči liší.", seg_edit_dist=30.0), audio_48k),
            (parczech_meta("   "), audio_48k),
        ]
        + [(parczech_meta("Děkuji.", speaker_text_cnt=5), audio_48k)] * 5,
    )
    write_shard(hub_dir / "data" / "dev-0000.tar", [(parczech_meta("Validační věta."), audio_48k)])

    samples = read_parczech()

    assert sorted(text for _, text in samples) == ["Děkuji.", "Děkuji.", "Vážené kolegyně, vážení kolegové."]
    assert all(arr.dtype == np.float32 and len(arr) == 32000 for arr, _ in samples)
    assert len(downloads) == 1 and not downloads[0].exists() and not downloads[0].parent.exists()


def test_parczech_reader_fails_without_shards(fake_parczech_hub):
    with pytest.raises(RuntimeError, match="nejsou žádné soubory"):
        read_parczech()


def test_parczech_reader_stops_on_repeated_corrupt_audio(fake_parczech_hub):
    hub_dir, _ = fake_parczech_hub
    write_shard(
        hub_dir / "data" / "train-0000.tar",
        [(parczech_meta(f"Věta číslo {word}."), b"not a flac file") for word in ("jedna", "dva", "tři")],
    )
    with pytest.raises(RuntimeError, match="poškozených nahrávek za sebou"):
        read_parczech()


def test_source_floor_stops_the_run():
    src = prep.SourceBudget(name="Zdroj", prefix="x", open_stream=lambda hf_token=None: iter(()), max_hours=10.0, min_hours=5.0)
    prep.ensure_source_floor(src, 5.0)
    with pytest.raises(RuntimeError, match="dodal jen 4.9 h"):
        prep.ensure_source_floor(src, 4.9)


@pytest.mark.parametrize("mode", ["pilot", "full"])
def test_budgets_are_consistent(mode):
    heldout = prep.HeldOutClips(frozenset(), frozenset(), frozenset())
    budgets = prep.build_training_budgets(
        mode, keep_pnc=True, cv_candidate=("fixie-ai/common_voice_17_0", "cs", None), cv_heldout=heldout, seed=42
    )
    prefixes = [b.prefix for b in budgets]
    assert len(prefixes) == len(set(prefixes))
    assert {"cv", "vp", "pc"} <= set(prefixes)
    assert all(0.0 <= b.min_hours <= b.max_hours for b in budgets)
