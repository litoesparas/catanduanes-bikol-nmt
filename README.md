# Catanduanes Bikol NMT capstone

Catanduanes Bikol translation between English and the Southern and Northern dialects, using an NLLB LoRA adapter. The project includes the original training notebook, a local web interface, an API, feedback storage and evaluation scripts. The existing dataset, splits and adapter are retained.

**Current status:** real baseline/LoRA evaluation, CPU latency, adapter reload and API results are recorded in `results/`. Browser-control evidence is a separately labelled UI fixture test. AI-assisted error annotations are included. The Group 4 cover is filled; James S. Gepiga's and Benson Rima's student IDs remain blank. See `SUBMISSION_STATUS.txt` before uploading.

## Contents

- `train.py`, `bikol_nmt.py`: original group training/preprocessing source.
- `adapter/`: unchanged adapter weights/config, restored official tokenizer, supplied training config.
- `data/`: unchanged raw/cleaned corpus, grouped train/validation/test files and analyses.
- `ml_runtime.py`: real adapter inference; no dictionary or invented-output fallback.
- `main.py`, `static/index.html`: FastAPI translation interface and SQLite feedback.
- `evaluate.py`: primary Southern Bikol to English baseline/adapter test comparison, latency and actual API check.
- `audit_data.py`, `plot_loss.py`: independent split audit and plot of supplied training logs.
- `notebooks/Bikol_NMT_Phase1_2_Colab_Original.ipynb`: original Colab notebook, preserved byte-for-byte with saved training and validation outputs.
- `notebooks/Appendix_C_Full_Code.ipynb`: supplementary reconstructed notebook for the complete application/evaluation code.
- `results/original_notebook_review.json`: checks matching original notebook code, losses, cleaning report and validation samples to the supplied files.
- `results/`: logs, audits, figure and any actual measured results.
- `Group4_Gepiga_Rima_Sandagon_Sarmiento_Capstone_Report.docx`: Group 4 report using the instructor's Part B structure. Add the two remaining student IDs before submission.

## Windows setup

Open PowerShell in the extracted project folder. Python 3.12 is recommended. No API key is required for the public base model.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe audit_data.py
.\.venv\Scripts\python.exe plot_loss.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

The CPU PyTorch command is for CPU Windows. GPU machines should install the appropriate PyTorch build for their driver. `requirements-lock.txt`, when present, records the actual assembly/check environment. The original notebook metadata names a T4 GPU and its saved output reports CUDA. It does not provide a complete historical package lock or independently verified hardware record.

For a quick web preview without the ML stack, install `requirements-web.txt` and run `main.py`. The page can open, but real translation still needs the full model and ML dependencies. Optional browser QA uses Node.js, `npm install`, Microsoft Edge, and `npm run test:ui` after starting `python tests/serve_fixture.py` in another terminal. That server is explicitly a UI fixture on port8765, not the real translator. The production app uses port8000.

## Download and verify the base model

The LoRA adapter is approximately 9.46 MB and is not a complete standalone model. The matching public NLLB base weights are approximately 2.46 GB. A slow download does not mean the adapter is being retrained.

```powershell
.\.venv\Scripts\python.exe download_base.py
.\.venv\Scripts\python.exe check_model.py
```

The pinned base revision is `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. `download_base.py` verifies the official SHA256 and stores the base under `runtime/base_model/`, which is excluded from Git. Alternatively, the Transformers cache can obtain the same revision on first inference. `BIKOL_BASE_MODEL` can point to an existing complete local copy.

## Start the website and API

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. API documentation is at `http://127.0.0.1:8000/docs`. Choose English and one Bikol dialect, translate, copy the output, or report a problem. Sentences and feedback are stored locally in `runtime/feedback.sqlite3`.

Request format:

```json
{"source_text":"Kumusta ka?","source_lang":"bcl_South","target_lang":"eng_Latn"}
```

The API returns status, translated text, a token-probability score, measured inference latency and a translation identifier. A model-loading error is returned as an error, not replaced by an example translation. The isolated API tests use a clearly named test double only inside `tests/`; they do not establish translation quality.

## Measure final performance

The recorded evaluation is complete. To reproduce it without overwriting the recorded results, use the supplementary notebook to reconstruct a separate project folder with fresh results, then run there:

```powershell
.\.venv\Scripts\python.exe evaluate.py --batch-size 8
```

The script preserves the supplied 223-row test set, compares untuned and adapter conditions using identical source tags/token mapping/decoding, and writes BLEU, chrF++, TER, predictions, metric signatures and latency. Latency includes tokenization/generation/decoding but excludes loading, uses batch one, warmup and three measured repetitions. The benchmark's repeated greeting inputs and actual token counts are recorded.

Interrupted inference resumes missing rows only when the recorded protocol exactly matches. A completed run is not silently overwritten. Error candidates are not confirmed errors: inspect 30–50 genuine mistakes, assign the required categories and save a reviewed log. Do not label correct sentences as errors just to reach a quota. `sample_translations_val.csv` contains 20 group-provided validation examples; those are not held-out test results or a baseline comparison.

## Preserve the experimental limitations

The supplied corpus has 1,492 rows, with 1,491 filled English pairs for each Bikol variant, below the required 1,500 minimum. Nineteen rows remain flagged for review. Its original cleaning strips Bikol diacritics. Source permissions and original collection dates were not provided. Confirm rights and remove real identifying information before publishing the dataset.

The original code's `bcl_Latn` string is **not** an NLLB language token: it maps to unknown token ID 3. The runtime preserves this inherited proxy and plain-text `[north]` / `[south]` tags to keep the existing checkpoint's convention. This is not native pretrained support for Catanduanes Bikol. A different token strategy would be a new training experiment; it was not silently substituted here.

## Notebook and report

Use `notebooks/Bikol_NMT_Phase1_2_Colab_Original.ipynb` to inspect the group's original Phase 1/2 Colab work and saved outputs. It was copied without modification or rerunning. Its two embedded Python files match the supplied source, all 20 saved loss rows match the CSV, all 20 displayed validation samples match the supplied sample CSV, and its cleaning report matches the JSON. Cell execution counts are mixed; a fresh sequential run is not established. Original Colab stream-output metadata includes an extra property, so strict nbformat validation flags it; validation allowing those Colab properties passes. The unmodified notebook is retained as evidence.

The original notebook has export output and an interactive translation cell that can reuse an in-memory model; it does not prove a fresh disk reload. It has no final held-out baseline/LoRA scores or API latency benchmark. Its `bcl_Latn` support claim remains in the original source but is contradicted by the tokenizer check documented above.

Open the supplementary `notebooks/Appendix_C_Full_Code.ipynb` in Jupyter from the extracted project folder for the added application/evaluation workflow. It reconstructs complete source into a separate folder. Training is optional and disabled. The original notebook was not rerun. The added evaluation code was executed separately; its results and versions are recorded in `results/evaluation_manifest.json`. Appendix C of the report prints the complete original code cells and the added application/evaluation source without duplicating the matching training modules.

The dataset and splits are fixed at the user's instruction. No data collection, row replacement, reconciliation or retraining is planned in this package; existing counts and flags remain documented limitations.

Add the two missing student IDs, then review the reflection and AI-assisted error annotations. The verified repository link is included in the report. The report separates the new held-out results from the original validation sample diagnostic and from UI fixture tests.

## Repository and LMS submission

1. Open the private repository linked below. Grant the instructor access and check that they can open it.
2. The project contents have been uploaded through SSH. Commit and push any later cover edits. Do not upload `.venv/`, `runtime/`, API keys or passwords.
3. Confirm corpus/model redistribution permission. The NLLB base has its own CC-BY-NC-4.0 terms; retain attribution. No full base weights are bundled here.
4. Upload the adapter files (or create a ZIP of `adapter/`) as a repository release if required and insert the actual release/repository URLs in the report.
5. Verify access while signed in to the instructor’s invited GitHub account. The report has the Group 4 names, course, section, instructor and date. Add the two missing student IDs.
6. Upload the report to the LMS, paste the repository link and save the confirmation screenshot.

The local assembly history, if included, records only actual current assembly work. It does not replace or fabricate the group's earlier weekly commits.

## Repository

[https://github.com/litoesparas/catanduanes-bikol-nmt](https://github.com/litoesparas/catanduanes-bikol-nmt)

The repository is private. The instructor must be granted access before submission. Code, notebooks, datasets, evaluation results and adapter files are included. Adapter files: [https://github.com/litoesparas/catanduanes-bikol-nmt/tree/main/adapter](https://github.com/litoesparas/catanduanes-bikol-nmt/tree/main/adapter). No separate adapter release has been created.

## Sources

- NLLB model and tokenizer: https://huggingface.co/facebook/nllb-200-distilled-600M
- NLLB documentation: https://huggingface.co/docs/transformers/model_doc/nllb
- PEFT loading: https://huggingface.co/docs/peft/en/package_reference/peft_model
- SacreBLEU: https://github.com/mjpost/sacrebleu
- FastAPI testing: https://fastapi.tiangolo.com/tutorial/testing/
- PyTorch installation: https://pytorch.org/get-started/locally/

AI assistance was used for assembly, diagnostics, application/evaluation code, notebook reconstruction, error annotations and report drafting. See Section 7 and the file manifests; the group must disclose any additional tools it used.

## Recorded test results

Southern Catanduanes Bikol to English, 223 frozen test rows per condition, greedy decoding and batch size 8.

| Model | BLEU | chrF++ | TER (lower is better) |
|---|---:|---:|---:|
| baseline | 3.945 | 19.438 | 118.790 |
| lora | 45.712 | 58.577 | 45.409 |

See `results/evaluation_manifest.json` for metric signatures and versions, `test_predictions.csv` for all outputs, and `latency.csv` for CPU timing. The LoRA means exceed the 300 ms target at all three measured input lengths. `error_analysis_reviewed.csv` contains 40 AI-assisted annotations, not independent native-speaker validation. The source, references and splits were not changed.
