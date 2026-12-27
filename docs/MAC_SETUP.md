# Mac development and verification runbook

**Status on 25 December 2026** · Development and offline fixture tests are feasible now. A clean Apple Metal release is still pending. No installations, downloads, commits, system setting changes or model transfers were performed for this handoff.

## 1. Check the machine and the folder

| Observed | Implication |
| --- | --- |
| macOS 26.1, native arm64, 17,179,869,184 bytes of memory | 16 GiB unified RAM. Count it once. Record the specific chip in System Information before reporting benchmarks. |
| About **3.5 GiB free** when checked | The GGUF alone is about 2.33 GiB. Leave room for wheels, virtual environment, temporary files and swap. Defer staging until space is available. A suggested planning allowance is 10 GiB free, subject to actual bundle size. Never delete personal files automatically. |
| Cursor in Applications, Git checkout at `~/Desktop/Locally` | Open the two-folder workspace from `~/Documents/ChatGPT/Locally`. Run code commands from Desktop. |
| Python 3.11.15, 3.12.13 and 3.13.7 available as arm64 | 3.13 has pytest, NumPy and psutil for inspection. 3.12 has a usable standard library. Neither has a detected llama_cpp binding. |
| `configs/local.mac.toml` exists, `offline/mac-metal/requirements.lock` contains comments only | A Metal configuration is present. A working, pinned Mac installation is missing. The checked-out model directory contains only the manifest. |

### Read-only preflight

```bash
cd "$HOME/Desktop/Locally" || exit 1
pwd -P
git rev-parse --show-toplevel
git --no-optional-locks status --short --branch
git rev-parse HEAD
sw_vers
uname -m
df -h .
python3.12 -B -c 'import platform,sys; print(sys.version,platform.machine())'
python3.13 -B -c 'import pytest,psutil,numpy; print(pytest.__version__,psutil.__version__,numpy.__version__)'
grep -Ec '^[[:alnum:]_.-]+==' offline/mac-metal/requirements.lock
```

Zero pins is expected for the current placeholder. That final grep will return status 1 when none match. An empty lock can appear to install successfully. Check the pin count and actual imports.

## 2. Reproduce today's checks without changing source or historical results

The following commands are a local snapshot workflow. Run them in a **fresh terminal**. It copies the committed code, leaves uncommitted edits behind and uses the machine's existing interpreters. Never point a benchmark at the tracked Windows results. After approved edits use a disposable copy of the exact revision being reviewed.

```bash
cd "$HOME/Desktop/Locally" || exit 1
test "$(git rev-parse --show-toplevel)" = "$(pwd -P)" || exit 1
git rev-parse HEAD
scratch="$(mktemp -d)" || exit 1
scratch="$(cd "$scratch" && pwd -P)" || exit 1
mkdir "$scratch/repo" || exit 1
git archive HEAD | tar -xf - -C "$scratch/repo" || exit 1
cd "$scratch/repo" || exit 1
export TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
printf 'Disposable workspace %s\n' "$scratch"
python3.13 -B -m pytest -p no:cacheprovider -q --tb=short \
  tests/test_config.py tests/test_inference_interface.py tests/test_validation.py \
  tests/test_phase2_sales.py tests/test_phase2_store_and_replay.py
```

**Observed result** — 31 tests and 51 subtests passed. A physical temp path avoids macOS alias confusion in this run. This is a scoped test condition. The default path handling still needs its own regression.

### One useful test to read and rerun

```bash
python3.13 -B -m pytest -p no:cacheprovider -q \
  tests/test_phase2_store_and_replay.py::TestPhase2StoreAndRestartReplay::test_t06_real_fresh_process_restart_replay_and_safe_failures
```

The test provisions a synthetic reviewed revision, starts another process, then checks the new summary and failure behavior. It requires no model. It creates disposable artifacts and removes them afterward.

### Full diagnostics on the unmodified snapshot

Run separately and record each exit code. Failures are expected at the reviewed commit.

```bash
python3.13 -B -m pytest -p no:cacheprovider -q -ra --tb=short
python3.12 -B -m unittest discover -s tests -v
python3.12 -B -m locally doctor --config configs/local.mac.toml
python3.12 -B -m locally phase2-sim --results-dir "$scratch/sim-unmodified"
```

See [actual counts](PROGRESS.md). macOS rejected CUDA before some tests selected their fake backend. Process enumeration was denied in this review environment under 3.13. This permission issue may differ in an ordinary Terminal. On 3.12 without psutil, peak RSS is available and current RSS is missing. Keep those distinct.

### Optional reproduction of the diagnostic control

Run only from the exported copy made above, where `scratch` is still defined. The second directory deliberately swaps a config in an isolated copy to determine whether the model-free code can run. It leaves the Desktop file intact. An empty scratch variable or an existing control directory must stop the operation.

```bash
test -n "$scratch" && test "$(pwd -P)" = "$scratch/repo" || exit 1
test ! -e "$scratch/control" || exit 1
mkdir "$scratch/control" || exit 1
git -C "$HOME/Desktop/Locally" archive HEAD | tar -xf - -C "$scratch/control" || exit 1
cd "$scratch/control" || exit 1
cp configs/local.cpu.toml configs/local.toml
python3.12 -B -m locally phase2-sim --results-dir "$scratch/control-sim"
python3.12 -B -m unittest discover -s tests -v
```

Here the controller uses a fake backend. The default CUDA configuration was the obstacle to simulation. The real arithmetic, SQLite, restart and synthetic replay parts ran. The remaining standard-library result was 45 passing tests, one skipped hardware test and one failed current-RSS assertion. Report the unmodified and control outcomes together. Keep useful results before discarding your own temporary test copy.

## 3. Changes proposed for the actual repository

| Issue | Location | First regression |
| --- | --- | --- |
| CPU-only fixtures read Windows configuration before becoming fake | `locally/phase2_eval.py` function `_fake_config` and `tests/test_phase2_roles_and_scheduler.py` | Simulated tests use an explicit CPU/fake configuration on Darwin and Windows without a GGUF. |
| Hardware test selects CUDA on Mac | `tests/test_hardware.py` | Choose target explicitly before validation. Missing assets are reported or skipped with a reason. Incompatible requested acceleration stays an error. |
| Live evaluation is Windows-specific | `locally/__main__.py`, `locally/phase2_live.py` | Proposed config flag selects Metal, label comes from runtime, GPU polling is appropriate and recorded result dirs are distinct. The current command lacks this flag. |
| System temp alias | `locally/tools/sales.py` function `_check_confined_local_path` also used for transcripts | Support the legitimate root alias and its physical path. Continue refusing escaping paths and symlinks or junctions below the trusted root. Never disable confinement globally. |
| Host monitoring interrupts the workflow | `locally/metrics.py` function `sample_host_memory` | Inject denied enumeration. Preserve self RSS and capability flags. Missing child/system stats stay unknown. A strict benchmark must lose qualification if required evidence is missing. |
| Mixed results | `locally/bench.py` and configs | `bench` appends to `results/phase1/runs.jsonl` by default. Phase 2 runners overwrite named files. Give each run a new device-specific directory. |

## 4. Prepare a later offline Metal installation

This is proposed follow-up work. Verify storage, the chosen interpreter and artifact provenance before attempting a live run.

1. On an authorized staging machine, prepare a matching arm64 bundle for a single Python ABI. Start with CPython 3.12. Include a tested Metal-enabled llama-cpp-python wheel, NumPy, psutil, pytest and all transitive dependencies. Record the binding build and underlying engine revision. If a binary cannot be obtained, review a separate source-build plan. Never reuse Windows wheels or install CUDA libraries on this Mac.
2. Verify each supplied wheel with a trusted checksum, pin exact versions and hashes and review the lock for remote URLs, index directives or pip options that could fetch artifacts. Use `offline/mac-metal/wheels/`. Do not rely on a platform name alone to prove GPU execution.
3. Stage the exact GGUF from [Phase 1](PHASE_1.md) under `models/` in a clean run copy. Use the same approved byte digest on both platforms. Do not normalize model bytes.
4. In a fresh Terminal in that isolated run copy, with sufficient storage and a completed reviewed lock, run the following as a single block. It intentionally refuses the current empty scaffold.

```bash
(
  set -eu
  test ! -e .venv
  test -d offline/mac-metal/wheels
  grep -Eq '^llama[-_]cpp[-_]python==' offline/mac-metal/requirements.lock
  python3.12 -B -c 'import platform; assert platform.machine()=="arm64"'
  asset=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
  test "$(stat -f %z "$asset")" = 2497281120
  test "$(shasum -a 256 "$asset" | cut -d" " -f1)" = 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
  python3.12 -m venv .venv
  .venv/bin/python -m pip --isolated --disable-pip-version-check install \
    --no-index --only-binary=:all: --require-hashes \
    --find-links ./offline/mac-metal/wheels -r ./offline/mac-metal/requirements.lock
  .venv/bin/python -m pip check
  .venv/bin/python -m locally doctor --config configs/local.mac.toml
)
```

5. Capture observed Metal device, layer placement and native buffer evidence. The current backend can set its confirmation flag from capability alone. A successful import or doctor response is insufficient. Keep the raw probe separate from the assisted workflow.

```bash
.venv/bin/python -m locally probe --config configs/local.mac.toml --suite fixtures/decisions.jsonl
.venv/bin/python -m locally bench --config configs/local.mac.toml --matrix configs/phase1.toml --profiles P0 P1
```

Run the benchmark only in the isolated copy with an empty results directory. Do not run today's `phase2-live` as a Mac benchmark. The existing CLI reads the Windows config, writes Windows labels and requests NVIDIA sampling.

## 5. Cross-platform acceptance record

| Record for Windows and Mac | Acceptance |
| --- | --- |
| Code revision, OS, chip, Python ABI, dependency hashes, native build, template and GGUF digest | Exact asset identity, explicit platform differences and actual observed accelerator placement. |
| Fixtures, schema and expected outputs | Preserve raw SHA-256. Store an additional documented LF-normalized digest only for text fixtures. Compare exact cents, counts and parsed decisions. |
| Offline traces | Trace startup, success, failed input/asset, cancellation and replay. Include native attempts, DNS, loopback, listeners and children. Disclose any blind spots and avoid capturing unrelated user activity. |
| Load, time to first token, completion, tokens, queue and memory | Alternate profile order under comparable load. Sample at lifecycle boundaries. Unknown counters remain unknown. Record unified use once and system pressure. |
| Recovery and rollback | Replay known reviewed revision, test failed promotion, altered receipt and interrupted publish. Verify rollback on disposable data. |

**Completion criterion.** Only mark native parity after the unmodified target suite, a verified Metal load and the two-device evidence table exist. The Mac source-level review remains useful while that work is pending.
