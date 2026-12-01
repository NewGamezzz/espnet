"""LibriSpeech-PC evaluation of one frozen checkpoint on NCSA Delta.

``conf/inference_f5_ls_pc_delta.yaml`` synthesizes the F5-TTS paper's
LibriSpeech-PC cross-sentence test (1,127 pinned prompt/target pairs) with a
checkpoint named through the environment, and
``local/delta/eval_ls_pc.sbatch`` runs it on one GPU and scores the audio
with the official F5-TTS scripts, which is what the earlier rows of this
series were scored with.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from egs3.emilia.tts.tests.test_delta_scripts import (
    DELTA,
    RECIPE,
    _code,
    _sbatch_option,
)
from espnet3.utils.config_utils import load_and_merge_config

CONF = RECIPE / "conf" / "inference_f5_ls_pc_delta.yaml"
SEEDTTS_CONF = RECIPE / "conf" / "inference_f5_seedtts.yaml"
JOB = DELTA / "eval_ls_pc.sbatch"


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("EMILIA_EVAL_CKPT", "/frozen/step42.ckpt")
    monkeypatch.setenv("EMILIA_EVAL_NAME", "step42")
    return load_and_merge_config(CONF, config_name="inference.yaml")


def test_config_takes_the_checkpoint_from_the_environment(cfg):
    """One config serves every checkpoint, so no site path is committed."""
    raw = OmegaConf.to_container(OmegaConf.load(CONF), resolve=False)
    assert raw["model"]["ckpt_path"] == "${oc.env:EMILIA_EVAL_CKPT}"
    assert cfg.model.ckpt_path == "/frozen/step42.ckpt"
    assert "last.ckpt" not in CONF.read_text(encoding="utf-8").split("model:")[1]


def test_every_checkpoint_gets_its_own_output_directory(cfg):
    """The infer stage clears its output directory before it writes."""
    assert cfg.exp_tag == "eval_ls_pc_step42"
    assert Path(cfg.inference_dir) == Path(
        cfg.recipe_dir, "exp", "eval_ls_pc_step42", CONF.stem
    )


def test_config_fails_without_a_checkpoint(monkeypatch):
    monkeypatch.delenv("EMILIA_EVAL_CKPT", raising=False)
    monkeypatch.setenv("EMILIA_EVAL_NAME", "step42")
    with pytest.raises(Exception, match="EMILIA_EVAL_CKPT"):
        OmegaConf.load(CONF).model.ckpt_path


def test_config_builds_the_model_of_the_delta_training_config(cfg):
    raw = OmegaConf.to_container(OmegaConf.load(CONF), resolve=False)
    assert (
        raw["model"]["train_config"]
        == "${recipe_dir}/conf/training_f5_tts_base_delta.yaml"
    )
    assert (RECIPE / "conf" / "training_f5_tts_base_delta.yaml").is_file()
    assert cfg.device == "cuda"


def test_config_samples_as_the_seedtts_config_does_but_with_a_fixed_seed(cfg):
    """Paper sampling settings; a fixed seed makes two runs comparable."""
    seedtts = OmegaConf.load(SEEDTTS_CONF)
    for key in (
        "_target_",
        "use_ema",
        "vocoder_name",
        "vocoder_path",
        "nfe_step",
        "cfg_strength",
        "sway_sampling_coef",
        "speed",
    ):
        assert cfg.model[key] == seedtts.model[key], key
    assert cfg.model.seed == 0
    assert list(cfg.input_key) == list(seedtts.input_key)
    assert cfg.output_fn == seedtts.output_fn


def test_config_reads_the_pinned_librispeech_pc_pairs(cfg):
    from egs3.libritts.tts.dataset import librispeech_pc

    (entry,) = cfg.dataset.test
    assert entry.name == "librispeech_pc"
    assert entry.data_src == librispeech_pc.__name__
    assert Path(entry.data_src_args.manifest_path) == Path(
        cfg.data_dir, "eval", "librispeech_pc", "manifest.tsv"
    )
    assert entry.data_src_args.fs == 24000


def test_job_asks_for_one_gpu_for_a_short_time():
    """Evaluation arms are short single-GPU jobs, never a training-size node."""
    text = JOB.read_text(encoding="utf-8")
    assert _sbatch_option(text, "gpus") == "1"
    assert _sbatch_option(text, "nodes") == "1"
    hours = int(_sbatch_option(text, "time").split(":")[0])
    assert hours <= 4
    assert "srun --overlap" not in _code(text)


class _Eval:
    """eval_ls_pc.sbatch in a throwaway recipe dir with both pythons stubbed."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.repo = tmp_path / "repo"
        self.recipe = self.repo / "egs3" / "emilia" / "tts"
        delta = self.recipe / "local" / "delta"
        delta.mkdir(parents=True)
        for name in ("env.sh", "eval_ls_pc.sbatch"):
            (delta / name).write_text((DELTA / name).read_text("utf-8"), "utf-8")
        self.calls = tmp_path / "calls"
        self.py = self._stub("py", make_wavs=True)
        self.score_py = self._stub("score_py")
        self.f5 = tmp_path / "f5tts"
        (self.f5 / "data").mkdir(parents=True)
        self.score_home = tmp_path / "score_home"
        self.ckpt = tmp_path / "keep" / "step42.ckpt"
        self.ckpt.parent.mkdir()
        self.ckpt.write_bytes(b"x")

    def _stub(self, name, make_wavs=False):
        """Write a stand-in python that records its call; ``run.py`` leaves a wav."""
        stub = self.tmp / name
        record = f"{name} cwd=$PWD pythonpath=${{PYTHONPATH:-}} $*"
        body = f'#!/bin/bash\necho "{record}" >> "{self.calls}"\n'
        if make_wavs:
            body += (
                'case "$*" in *"run.py --stages infer"*)\n'
                "  out=exp/eval_ls_pc_$EMILIA_EVAL_NAME/inference_f5_ls_pc_delta\n"
                '  mkdir -p "$out/librispeech_pc/wav"\n'
                '  : > "$out/librispeech_pc/wav/utt1.wav";;\n'
                "esac\n"
            )
        body += f"exit ${{STUB_{name.upper()}_RC:-0}}\n"
        stub.write_text(body, "utf-8")
        stub.chmod(0o755)
        return stub

    def run(self, *args, **env):
        if self.calls.exists():
            self.calls.unlink()
        result = subprocess.run(
            ["bash", str(self.recipe / "local" / "delta" / "eval_ls_pc.sbatch"), *args],
            capture_output=True,
            text=True,
            cwd=self.tmp,
            env={
                "PATH": os.environ["PATH"],
                "HOME": os.environ["HOME"],
                "EMILIA_PY": str(self.py),
                "EMILIA_CORPUS_ROOT": "/site/corpus",
                "EMILIA_SITE_ENV": str(self.tmp / "absent_site_env.sh"),
                "EMILIA_F5TTS_REPO": str(self.f5),
                "EMILIA_LS_TEST_CLEAN": "/site/test-clean",
                "EMILIA_SCORE_PY": str(self.score_py),
                "EMILIA_SCORE_HOME": str(self.score_home),
                "SLURM_SUBMIT_DIR": str(self.recipe),
                "SLURM_JOB_ID": "100",
                **env,
            },
        )
        lines = (
            self.calls.read_text("utf-8").splitlines() if self.calls.exists() else []
        )
        return result, lines


@pytest.fixture
def job(tmp_path):
    return _Eval(tmp_path)


def test_job_prepares_synthesizes_then_scores(job):
    result, calls = job.run(str(job.ckpt))
    assert result.returncode == 0, result.stderr
    kinds = [
        next(
            (
                k
                for k in (
                    "prepare_librispeech_pc",
                    "check_imports",
                    "check_ckpt",
                    "run.py",
                    "-e wer",
                    "-e sim",
                    "eval_utmos",
                    "pooled_wer",
                )
                if k in c
            ),
            "?",
        )
        for c in calls
    ]
    assert kinds == [
        "prepare_librispeech_pc",
        "check_imports",
        "check_ckpt",
        "run.py",
        "-e wer",
        "-e sim",
        "eval_utmos",
        "pooled_wer",
    ]
    infer = calls[3]
    assert (
        "--stages infer --inference_config conf/inference_f5_ls_pc_delta.yaml" in infer
    )
    assert "EVAL_DONE" in result.stdout


def test_job_names_the_run_after_the_checkpoint_file(job):
    result, calls = job.run(str(job.ckpt))
    flat = job.recipe / "exp/eval_ls_pc_step42/inference_f5_ls_pc_delta/wavs"
    assert (flat / "utt1.wav").is_symlink()
    assert f"-g {flat}" in calls[4]
    result, calls = job.run(str(job.ckpt), "second")
    assert (job.recipe / "exp/eval_ls_pc_second").is_dir()


def test_job_refuses_a_checkpoint_that_can_change_under_it(job):
    """last.ckpt is a link that training repoints, and deletes its target."""
    last = job.ckpt.parent / "last.ckpt"
    os.symlink(job.ckpt.name, last)
    result, calls = job.run(str(last))
    assert result.returncode != 0 and not calls
    assert "frozen" in result.stderr
    result, calls = job.run(str(job.ckpt.parent / "missing.ckpt"))
    assert result.returncode != 0 and not calls


def test_job_scores_with_the_official_scripts_in_their_own_environment(job):
    """The scorer's python never sees the recipe's PYTHONPATH.

    It runs from a directory next to ``checkpoints/``, which is where the
    official scripts look for the speaker-similarity weights, and imports
    ``f5_tts`` from the repository checkout so that its test list resolves.
    """
    result, calls = job.run(str(job.ckpt), EMILIA_SCORE_PYLIBS="/site/score_libs")
    scored = [c for c in calls if c.startswith("score_py ")]
    assert len(scored) == 4
    for call in scored:
        assert f"cwd={job.score_home}/run " in call
        assert f"pythonpath={job.f5}/src:/site/score_libs " in call
    assert (
        f"{job.f5}/src/f5_tts/eval/eval_librispeech_test_clean.py -e wer" in scored[0]
    )
    assert "-p /site/test-clean -n 1" in scored[0]
    assert all(str(job.repo) not in c.split(" ")[2] for c in scored)


def test_job_can_score_the_ground_truth_audio_too(job):
    """The scorer is trusted only once it reproduces the real audio's row."""
    result, calls = job.run(str(job.ckpt), SCORE_GT="1", STAGES="score")
    assert result.returncode == 0, result.stderr
    wer = [c for c in calls if "-e wer" in c]
    assert len(wer) == 2
    assert f"-g {job.recipe}/data/eval/librispeech_pc/gt_wavs" in wer[0]


def test_job_runs_only_the_stages_asked_for(job):
    result, calls = job.run(str(job.ckpt), STAGES="prepare")
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and "prepare_librispeech_pc.py" in calls[0]
    assert (
        f"--lst {job.f5}/data/librispeech_pc_test_clean_cross_sentence.lst" in calls[0]
    )
    assert "--test_clean_root /site/test-clean" in calls[0]


def test_job_stops_when_synthesis_fails(job):
    result, calls = job.run(str(job.ckpt), STUB_PY_RC="1", STAGES="infer")
    assert result.returncode != 0
    assert not any(c.startswith("score_py ") for c in calls)


@pytest.mark.parametrize(
    "missing",
    [
        "EMILIA_F5TTS_REPO",
        "EMILIA_LS_TEST_CLEAN",
        "EMILIA_SCORE_PY",
        "EMILIA_SCORE_HOME",
    ],
)
def test_job_fails_loudly_without_its_site_settings(job, missing):
    result, calls = job.run(str(job.ckpt), **{missing: ""})
    assert result.returncode != 0 and not calls
    assert missing in result.stderr


def test_job_keeps_large_outputs_in_the_site_store_when_one_is_set(job):
    store = job.tmp / "store"
    result, _ = job.run(str(job.ckpt), EMILIA_EXP_STORE=str(store))
    assert result.returncode == 0, result.stderr
    link = job.recipe / "exp" / "eval_ls_pc_step42"
    assert link.is_symlink() and link.resolve() == (store / "eval_ls_pc_step42")


def _checkpoint(path, step, ema_step):
    torch.save(
        {
            "global_step": step,
            "epoch": 3,
            "state_dict": {"w": torch.zeros(1)},
            "ema_model_state_dict": {
                "step": torch.tensor(ema_step),
                "ema_model.w": torch.zeros(1),
            },
        },
        path,
    )


def test_check_ckpt_reports_the_step_and_the_ema_step(tmp_path):
    from egs3.emilia.tts.local.delta.check_ckpt import describe

    _checkpoint(tmp_path / "a.ckpt", 42, 42)
    info = describe(tmp_path / "a.ckpt")
    assert (info["global_step"], info["ema_step"], info["epoch"]) == (42, 42, 3)


def test_check_ckpt_fails_when_the_ema_weights_lag_or_are_absent(tmp_path):
    """Inference loads the EMA weights; stale ones would be scored silently."""
    script = DELTA / "check_ckpt.py"
    _checkpoint(tmp_path / "ok.ckpt", 42, 42)
    _checkpoint(tmp_path / "lag.ckpt", 42, 30)
    torch.save({"global_step": 42, "state_dict": {}}, tmp_path / "raw.ckpt")
    codes = {
        name: subprocess.run(
            [sys.executable, str(script), str(tmp_path / f"{name}.ckpt")],
            capture_output=True,
            text=True,
        )
        for name in ("ok", "lag", "raw")
    }
    assert codes["ok"].returncode == 0 and "global_step 42" in codes["ok"].stdout
    assert codes["lag"].returncode != 0 and "30" in codes["lag"].stderr
    assert codes["raw"].returncode != 0
