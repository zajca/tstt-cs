import stat

import pytest

import train_and_export as tr


def test_auto_stage2_steps_scales_with_data():
    assert tr.auto_stage2_steps(total_train_samples=1280, epochs=10, effective_batch=128) == 100
    assert tr.auto_stage2_steps(total_train_samples=1281, epochs=10, effective_batch=128) == 101


@pytest.mark.parametrize("samples,epochs,batch", [(0, 10, 128), (100, 0, 128), (100, 10, 0)])
def test_auto_stage2_steps_rejects_empty_inputs(samples, epochs, batch):
    with pytest.raises(ValueError):
        tr.auto_stage2_steps(samples, epochs, batch)


def test_normalize_for_wer_ignores_case_and_punctuation():
    assert tr.normalize_for_wer("Dobrý den, pane  Nováku!") == "dobrý den pane nováku"
    assert tr.compute_simple_wer(
        [tr.normalize_for_wer("Dobrý den, pane Nováku.")], [tr.normalize_for_wer("dobrý den pane nováku")]
    ) == 0.0


def test_compute_simple_wer_counts_word_edits():
    assert tr.compute_simple_wer(["a b c d"], ["a x c"]) == 50.0


def fake_tstt(tmp_path, body: str):
    binary = tmp_path / "tstt"
    binary.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    return binary


def test_transcribe_with_tstt_orders_hypotheses_by_item(tmp_path):
    binary = fake_tstt(tmp_path, 'printf "eval_00001\\tdruhá věta\\neval_00000\\tprvní věta\\n"\n')
    items = [("eval_00000", tmp_path / "a.wav", "ref a"), ("eval_00001", tmp_path / "b.wav", "ref b")]
    assert tr.transcribe_with_tstt(binary, tmp_path / "m.tstt", items, threads=1) == ["první věta", "druhá věta"]


def test_transcribe_with_tstt_reports_missing_and_failed_runs(tmp_path):
    items = [("eval_00000", tmp_path / "a.wav", "ref a"), ("eval_00001", tmp_path / "b.wav", "ref b")]
    partial = fake_tstt(tmp_path, 'printf "eval_00000\\tprvní věta\\n"\n')
    with pytest.raises(RuntimeError, match="nevrátil přepis pro 1"):
        tr.transcribe_with_tstt(partial, tmp_path / "m.tstt", items, threads=1)
    failing = fake_tstt(tmp_path, "echo boom >&2; exit 3\n")
    with pytest.raises(RuntimeError, match="exit code 3"):
        tr.transcribe_with_tstt(failing, tmp_path / "m.tstt", items, threads=1)
