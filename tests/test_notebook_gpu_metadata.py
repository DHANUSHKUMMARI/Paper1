"""Colab asks for the right GPU when a notebook is opened from GitHub (Dhanush, 27 Nov).

Without `accelerator` / `colab.gpuType` in the metadata, Colab reuses the last runtime type."""

import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.parametrize(
    ("name", "gpu"),
    [
        ("17_phase_c_evaluation", "L4"),
        ("17d_p3b_postfreeze", "L4"),
        ("17e_p2p3_rescore", "L4"),
        ("23_detection_seeds", "L4"),
        ("24_baselines_detection", "L4"),
        ("24b_trufor", "L4"),
        ("26_ablation_semantic_only", "L4"),
        ("17b_t4_parity", "T4"),
        ("17c_t4_fp32_check", "T4"),
        ("18_cp6_reports", "T4"),
        ("19_cp8_generation", "T4"),
    ],
)
def test_gpu_notebooks_ask_colab_for_their_gpu(name, gpu):
    meta = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text())["metadata"]
    assert meta["accelerator"] == "GPU"
    assert meta["colab"]["gpuType"] == gpu


@pytest.mark.parametrize("name", ["18c_ablation5", "20_report", "20b_baseline_flops"])
def test_cpu_notebooks_ask_for_no_gpu(name):
    meta = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text())["metadata"]
    assert "accelerator" not in meta
    assert "gpuType" not in meta.get("colab", {})


def test_baseline_flops_notebook_refuses_a_gpu_runtime_outside_the_dry_run():
    assert "assert not torch.cuda.is_available() or DRY" in _source("20b_baseline_flops")


def _source(name):
    nb = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text())
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_phase_c_start_balance_is_a_required_setting():
    src = _source("17_phase_c_evaluation")
    assert "PHASE_C_BALANCE_START = None" in src  # no fixed default (it was 23.43)
    assert "assert isinstance(PHASE_C_BALANCE_START, (int, float))" in src
    assert "phasec.session_cap(CU_CAP, PHASE_C_BALANCE_START, CU_BALANCE_START)" in src
    assert "cap this session (effective)" in src


def test_the_cp8_block_skips_cleanly_without_its_inputs():
    src = _source("17_phase_c_evaluation")
    assert "if not testcache.is_ready(CACHE, CP8_TAR):" in src
    assert "'status': 'skipped', 'reason': f'inputs missing" in src


def test_cp8_generation_runs_on_a_standard_t4_and_stops_on_repeated_failures():
    meta = json.loads((NOTEBOOKS / "19_cp8_generation.ipynb").read_text())["metadata"]
    assert meta["colab"]["gpuType"] == "T4"
    assert "machine_shape" not in meta["colab"]  # two-stage load fits 12.7 GB of RAM (28 Nov)
    src = _source("19_cp8_generation")
    assert "MIN_RAM_GB = 12" in src
    assert "prompts=[p['prompt'] for p in PLAN['plans']], negative=ce.NEGATIVE" in src
    assert "MAX_FAILS = 3" in src
    assert "ce.consecutive_failures(" in src
    assert ">= MAX_FAILS" in src


def test_cp8_install_pins_a_python_313_stack_and_shows_errors():
    """transformers 4.42.4 needs tokenizers 0.19, which does not install on Python 3.13 (28 Nov)."""
    src = _source("19_cp8_generation")
    assert "'transformers==4.45.2', 'tokenizers==0.20.3'" in src
    assert "transformers==4.42.4" not in src
    assert "'-q', *KOLORS_PINS" not in src  # pip output is captured and its tail shown on failure
    assert "[-30:]" in src


def test_cp8_install_removes_colabs_peft_before_diffusers_is_used():
    """Colab's peft needs accelerate >= 1.x; diffusers 0.28.2 imports it if present (28 Nov)."""
    src = _source("19_cp8_generation")
    assert "'uninstall', '-y', 'peft'" in src
    assert src.index("*KOLORS_PINS]") < src.index("'uninstall', '-y', 'peft'")
    assert src.index("'uninstall', '-y', 'peft'") < src.index("inpaint.KolorsInpainter(WEIGHTS")
    assert "'diffusers' in sys.modules" in src


def test_cp8_install_restores_the_hub_pin_after_the_repo_install():
    """`pip install -e REPO` upgrades huggingface-hub (eviground needs >= 0.24) on every Run all;
    diffusers 0.28.2 needs cached_download, removed in hub 0.26 (28 Nov)."""
    src = _source("19_cp8_generation")
    assert "_version('huggingface-hub') != '0.23.4'" in src
    assert src.index("'-e', REPO]") < src.index("_version('huggingface-hub') != '0.23.4'")
    assert src.index("_version('huggingface-hub') != '0.23.4'") < src.index("*KOLORS_PINS]")
    assert "'huggingface_hub' in sys.modules" in src  # reinstall after import: restart


def test_test_b_runs_once_and_applies_the_fixed_rule():
    """Research lead, 1 Dec: Test B is not repeated; 17b's result file is never touched."""
    src = _source("17c_t4_fp32_check")
    assert "assert not RESULT.exists()" in src
    assert "t4_fp32_check_seed" in src
    assert "t4_parity_seed" not in src
    assert "parity.fp32_decision(" in src


def test_phase_c_t4_deviation_is_explicit_and_labelled():
    """Research lead, 1 Dec: a T4 only with T4_DEVIATION = True and Test B's precision, labelled."""
    src = _source("17_phase_c_evaluation")
    assert "T4_DEVIATION = False" in src
    assert "phasec.gpu_setup(GPU_CHOICE, PARITY, DEVIATION)" in src
    assert "precision_for_phase_c" in src
    assert "'hardware_label'" in src


def test_phase_c_resource_preflight_prefetch_and_block_memory():
    """Research lead, 1 Dec: stop before any CU on a too-small runtime; a shallower prefetch
    queue on the T4; empty the CUDA cache after every block; log each block's peak memory."""
    src = _source("17_phase_c_evaluation")
    assert "MIN_RESOURCES = {'cpu_ram_gb': 12, 'free_disk_gb': 40, 'gpu_memory_gb': 14}" in src
    assert "runtime too small, stop before any CU is spent" in src
    # before any staging
    assert src.index("runtime too small") < src.index("STAGED, STAGE_MIN = {}, {}")
    assert "PREFETCH = {'workers': 6, 'depth': 16 if GPU_CHOICE == 'T4' else 64}" in src
    wrapper = src.split("def block(", 1)[1].split("def fetched(", 1)[0]
    assert "finally:" in wrapper
    assert "torch.cuda.empty_cache()" in wrapper.split("finally:", 1)[1]
    assert "torch.cuda.reset_peak_memory_stats()" in wrapper
    assert "entry['peak_gpu_memory_gb']" in wrapper
    assert "entry['peak_cpu_ram_gb']" in wrapper
    assert "phasec.run_block('cp8'" not in src  # the cp8 block goes through the same wrapper


def test_phase_c_block_order_stage_a_gate_stage_b_stage_c():
    """Research lead, 1 Dec: seed 42 stage A, then the gate, then stage B, then seeds 123/2026."""
    src = _source("17_phase_c_evaluation")
    order = [
        "seed_blocks(SEED)",
        "RESULTS['det_p1'] = block('det_p1'",
        "GATE = gate.verdict(",
        "RESULTS['cc'] = block('cc'",
        "RESULTS['p3b'] = block('p3b'",
        "RESULTS['p4'] = block('p4'",
        "RESULTS['p5_det'] = block('p5_det'",
        "RESULTS['p5_uni'] = block('p5_uni'",
        "RESULTS['timings'] = block('timings'",
        "RESULTS['cp8'] = block('cp8'",
        "for seed in gate.STAGE_C_SEEDS:",
    ]
    pos = [src.index(s) for s in order]
    assert pos == sorted(pos)
    # every stage B and C cell checks the gate record first; the FAIL path releases the runtime
    assert src.count("gate.require_pass(GATE_FILE, PROV['hardware_label'])") == 5
    assert "gate.on_fail(GATE, GATE_FILE," in src
    assert "for seed in SEEDS:" not in src  # no loop over all seeds before the gate


def test_phase_c_p2_dev_cohort_is_pinned_and_in_provenance():
    src = _source("17_phase_c_evaluation")
    assert "gate.check_dev_split(DEV_SPLIT)" in src
    assert "'dev_split': json.loads(DEV_SPLIT_FILE.read_text())['dev_sha256']" in src


def test_p3b_postfreeze_rerun_writes_only_its_own_files_and_is_pinned_to_the_main_run():
    """Notebook 17d (option A, 3 Dec 2026): a labelled block in its own files, after the main run's
    gate passed on L4 bf16, on the main run's checkpoint and P3b tar; main-run files only read."""
    src = _source("17d_p3b_postfreeze")
    assert "BLOCK = 'p3b_postfreeze'" in src
    assert "phase_c_p3b_postfreeze_seed" in src
    assert "compute_phase_c_p3b_postfreeze.json" in src
    assert "gate.require_pass(MAIN_GATE, HARDWARE_LABEL)" in src
    assert "MAIN_REF['checkpoints']['unified_s42']" in src
    assert "MAIN_REF['tars']['p3b']" in src
    assert "phasec.mask_audit(rows)" in src
    assert "assert _after == MAIN_SHA" in src
    assert "GPU_CHOICE = 'L4'" in src


def test_rescore_notebook_runs_a_pilot_and_copies_the_main_runs_scoring_settings():
    """Notebook 17e (7 Dec 2026): own files; the main run's checkpoints, tars, predictor (no
    probe), prefetch and cuDNN defaults; the pilot block first, the rest only after an exact
    reproduction; both tars staged with retries before any GPU cell."""
    src = _source("17e_p2p3_rescore")
    assert "PILOT = (42, 'p2')" in src
    assert "rescore.run_with_pilot(ORDER, run_one)" in src
    assert "runner.joint_predictor(MODEL[seed], None, DEVICE)" in src
    assert "PREFETCH = {'workers': 6, 'depth': 64}" in src
    assert "SETTINGS['cudnn_deterministic'] is False" in src
    assert "ref['checkpoints'][f'unified_s{s}'] == CKPT_SHA[f'unified_s{s}']" in src
    assert "ref['tars'][TARS[k]] == TAR_SHA[TARS[k]]" in src
    assert "rescore.reproduce(kind, rows, MAIN[(seed, kind)], MAIN_ROWS[(seed, kind)])" in src
    assert "STAGE_TRIES = 3" in src
    assert "rescore.pixel_totals(rows, image_sizes(TARS[kind], rows))" in src
    assert src.index("for _name in TARS.values():") < src.index("PILOT_RESULT = ")
    assert "assert _after == MAIN_SHA" in src
    assert "GPU_CHOICE = 'L4'" in src


def test_report_notebook_keeps_the_hugging_face_cache_off_drive():
    # Drive stores HF's cache symlinks as small text files ("header too large", 7 Dec 2026)
    src = _source("20_report")
    assert "HF_CACHE = paths.cache / 'hf' if DRY else Path('/content/hf_cache')" in src
    assert "model.semantic.cache_dir={HF_CACHE}" in src
    assert "cache_dir={paths.cache / 'hf'}" not in src


def test_detection_seeds_notebook_never_names_seed_42_and_checks_both_caps():
    # Tranche 1, T1-a (Dhanush, 8 Dec 2026)
    src = _source("23_detection_seeds")
    assert "seed42" not in src
    assert "_s42" not in src
    assert "OUTS = {s: phasec.detection_seed_outputs(s) for s in SEEDS}" in src
    assert "SEEDS = [123, 2026]" in src
    for setting in ("TRANCHE_BALANCE_START = 99.14", "TRANCHE_CAP = 17.6", "SESSION_CAP = 11.4"):
        assert setting in src
    assert "CAP = min(SESSION_CAP, TRANCHE_LEFT)" in src
    tranche = "phasec.session_cap(TRANCHE_CAP, TRANCHE_BALANCE_START, CU_BALANCE_START)"
    assert f"TRANCHE_LEFT = {tranche}" in src
    assert "verify_sha256=True" in src
    assert "force_remount=True" in src
    # staging prints "staged" before the first cell that loads a model or trains
    staged = src.index("print('staged: every input is on the local disk")
    assert staged < src.index("Trainer(")
    assert staged < src.index("runner.load_trained(")


def test_detection_seeds_notebook_checks_training_inputs_before_reuse_or_resume():
    # Graphify P2 on #107 + Dhanush, 8 Dec 2026: no reuse or resume of a run made from other inputs
    src = _source("23_detection_seeds")
    check = src.index("state = phasec.training_inputs_check(run, train_inputs(seed))")
    assert check < src.index("if state == 'reuse':")
    assert check < src.index("return block(name, lambda: train(seed), train_inputs(seed))")
    for key in ("'config'", "'shards'", "'train_code'", "'seed'"):
        assert key in src[src.index("def train_inputs(seed):") : check]
    assert "'train_inputs': testcache.sha256_file(" in src


@pytest.mark.parametrize("name", ["24_baselines_detection", "24b_trufor"])
def test_baseline_notebooks_check_caps_pins_and_hashes(name):
    # Tranche 1, T1-b / T1-c (Dhanush, 8 Dec 2026): all three caps; pinned commit and weights hash
    # before any model is built; staging before any GPU work; upstream code on the local disk only
    src = _source(name)
    # 24b is now the Tranche 1 addendum (Dhanush, 15 Dec 2026): its own cap of 1.5 CU, counted
    # from the balance 78.77 when it was approved
    start, tranche_cap = ("78.77", "1.5") if name == "24b_trufor" else ("99.14", "17.6")
    for setting in (
        f"TRANCHE_BALANCE_START = {start}",
        f"TRANCHE_CAP = {tranche_cap}",
        "SESSION_CAP = 11.4",
    ):
        assert setting in src
    assert "CAP = min(NOTEBOOK_CAP, SESSION_CAP, TRANCHE_LEFT)" in src
    assert "upstream.check_commit(name, ROOTS[name])" in src
    assert "upstream.check_weights(name, p)" in src
    assert "Path('/content/upstream')" in src
    staged = src.index("print('staged: every input is on the local disk")
    assert staged < src.index(".build(ROOTS[")


def test_detection_baselines_notebook_labels_and_fidelity_gate():
    src = _source("24_baselines_detection")
    assert "LABEL = 'released SD v1.4 weights, not retrained'" in src
    assert "zero-shot" not in src.split("# Cell 2")[1]
    assert "NOTEBOOK_CAP = 2.6" in src
    # the fidelity check runs before any scoring block, and a failure stops the notebook
    gate = src.index("FAILED = fidelity_failures(FID)")
    assert src.index("block(f't1b_{name}_fidelity'") < gate < src.index("block(f't1b_{name}_p1h'")
    assert "raise RuntimeError(f'fidelity check failed, nothing scored" in src
    assert "aide.build(ROOTS['aide'], WEIGHTS['aide'], DEVICE)" in src


def test_trufor_notebook_label_and_cap():
    src = _source("24b_trufor")
    assert "LABEL = 'released weights, zero-shot'" in src
    assert "NOTEBOOK_CAP = 1.5" in src  # the addendum cap (Dhanush, 15 Dec 2026)
    # P3/P3b rerun (Dhanush, 9 Dec 2026): the pixel limit is measured before any image is
    # scored, images over it are skipped from their headers, finished images are logged per
    # image, and our model is paired on TruFor's subset
    assert src.index("budget.calibrate(trufor.blank_fits(MODEL, DEVICE)") < src.index(
        "budget.split_by_size("
    )
    assert src.index("budget.split_by_size(") < src.index("wholeimage.score_logged(")
    p3b = src[src.index("def p3b_block(") :]
    assert p3b.index("phasec.mask_audit(ROWS['p3b'])") < p3b.index("logged('p3b'")
    # the addendum (15 Dec 2026): P2 rerun with per-image counts; P3 and P3b kept read only
    assert "'status': 'kept from runs 4 and 5'" in src
    assert "rows = rescore.p2_rows(diag['edited'], 'model')" in src
    # only the P2 images within the pixel limit are scored, each kept in a per-image log, with the
    # deadline of P3 and P3b checked before each image (Codex on #125, Dhanush 15 Dec 2026)
    assert "todo = [r for r in SPLIT['p2']['keep'] if str(r['uid']) not in log.done]" in src
    call = "diagnosis_logged(PRED, fetched(testsets.file_item_tasks(todo)), log, "
    assert call + "should_stop=stop or STOP," in src
    assert "P2_LOG = 't1c_p2_trufor_images.jsonl'" in src
    assert "EST = {'t1c_trufor_p2_counts': 1.0}" in src
    assert "wholeimage.diagnosis_pass(" not in src
    assert "RESULT = OUT / 't1c_trufor_p2_counts.json'" in src
    assert "P2_NAME = 't1c_trufor_p2_counts'" in src
    # the pre-registered stop rule
    assert "RUN3_P2_IOU = 0.31662559647909677" in src
    assert "STOP_TOLERANCE = 0.005" in src
    # the real session never reruns P3 / P3b nor rewrites the paired file
    real = src.split("RESULTS[P2_NAME] = block(")[0].split("for k, f in KEPT.items():")[1]
    assert "block('t1c_trufor_p3" not in real
    assert "if DRY:\n    # our model (unified, seed 42)" in src
    assert "paired.p3(" in src
    assert "paired.p3b(" in src
