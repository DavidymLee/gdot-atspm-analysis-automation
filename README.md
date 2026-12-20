# GDOT ATSPM Analysis Automation

Python scripts that download chart images from the Georgia DOT ATSPM website (Automated Traffic Signal Performance Measures, <https://traffic.dot.ga.gov/ATSPM/>) and read the values from them, producing CSV files for each signal. ATSPM shows these measures only as charts, so without these scripts the numbers have to be read off by hand.

Two metrics are covered, for downtown Atlanta signals on **13 October 2025**:

| Metric | What it measures | Folder |
|---|---|---|
| **Split Monitor** | Programmed vs. average green split (seconds) per phase, by hour and by timing plan | `split_monitor/` |
| **Left Turn Gap** | Available gaps for permissive left turns, per phase and detector type, by hour | `left_turn_gap/` |

## How it works

Each metric has two steps. Split Monitor has an optional third step.

1. **Download**: `run_split_monitor_download_20251013.py` and `run_left_turn_gap_download_20251013.py` use Playwright to pull chart images from GDOT's ATSPM portal (`traffic.dot.ga.gov/ATSPM`) for the signals listed in `signals.txt`. The images are saved with the naming convention documented in `docs/`.
2. **Extract**: `extract_split_monitor_batch.py` and `extract_left_turn_gap_batch.py` use OpenCV and pytesseract to read each chart image. They write hourly and plan-period CSVs for each signal.
3. **Rebuild** (optional, Split Monitor only): `rebuild_split_monitor_exports.py` recomputes the hourly and plan-period CSVs from the minute-level `_fulltrace.csv`, for example after the trace has been corrected by hand.

The tools used: Playwright (with Chromium) downloads the charts, OpenCV finds the chart areas and bars, Tesseract OCR (through pytesseract) reads the labels and numbers, and NumPy does the calculations. Exact versions are in `requirements.txt`.

## Repository structure

```text
gdot-atspm-analysis-automation/
    README.md                 this file
    requirements.txt          Python packages (exact tested versions)
    signals.example.txt       example signal list; copy to signals.txt
    split_monitor/
        run_split_monitor_download_20251013.py   step 1: download chart images
        extract_split_monitor_batch.py           step 2: images -> CSV
        rebuild_split_monitor_exports.py         step 3 (optional): rebuild hourly CSV
    left_turn_gap/
        run_left_turn_gap_download_20251013.py   step 1: download chart images
        extract_left_turn_gap_batch.py           step 2: images -> CSV
    docs/                     processing protocols for each metric
    example_outputs/          real outputs for signals 7 and 7162, for checking your results
```

Related documents are on the project drive, not in this repository:
`06 ATSPM Traffic Signals/ATSPM Reports/` (data model proposal and extraction protocol) and
`07 Documentation & Outreach/Conference/2026 ITE Annual Meeting/ite2026 ATSPM Session Notes.docx`.

## Setup (one time)

Tested on macOS with Python 3.12 and Tesseract 5.5.

1. **Install Python 3.12** from <https://www.python.org/downloads/> if you do not have it.
   Check with: `python3.12 --version`
2. **Install Tesseract OCR** (the program that reads text from images):
   ```bash
   brew install tesseract        # macOS (needs Homebrew: https://brew.sh)
   tesseract --version           # should print 5.x
   ```
   On Windows, use the installer from <https://github.com/UB-Mannheim/tesseract/wiki> and add it to PATH.
3. **Get the code** and create a virtual environment:
   ```bash
   git clone https://github.com/DavidymLee/gdot-atspm-analysis-automation.git
   cd gdot-atspm-analysis-automation    # or the folder you copied it to
   python3.12 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   playwright install chromium   # headless browser used by the download scripts
   ```
4. **Create the signal list.** The scripts read `signals.txt` in this folder: one ATSPM
   signal ID per line.
   ```bash
   cp signals.example.txt signals.txt
   ```
   Then edit `signals.txt` to list the signals you want. *(The original list of downtown
   signals used for the study is not in this repository.)*

Run every command below from this folder with the virtual environment activated.

## How to run

### Split Monitor

```bash
# Step 1: download chart images from the ATSPM website (needs internet)
python split_monitor/run_split_monitor_download_20251013.py
#   -> split_monitor/images/split_monitor_<signal>_phase_<n>_20251013.jpg
#   -> split_monitor/split_monitor_manifest_20251013.csv  (what was downloaded)
#   -> split_monitor/run_log_20251013.txt

# Step 2: read the values from the images
python split_monitor/extract_split_monitor_batch.py
#   -> split_monitor/signal_exports/<signal>/split_monitor_signal_<signal>_hourly.csv
#      (also _plan_periods, _fulltrace, _minute_resolution, _summary CSVs)
```

Optional step 3: rebuild the hourly CSV from the minute-level `_fulltrace.csv`, for
example after correcting the trace by hand:

```bash
python split_monitor/rebuild_split_monitor_exports.py \
  split_monitor/signal_exports/7/split_monitor_signal_7_fulltrace.csv \
  --hourly-csv split_monitor/signal_exports/7/split_monitor_signal_7_hourly.csv
```

### Left Turn Gap

```bash
# Step 1: download chart images (needs internet)
python left_turn_gap/run_left_turn_gap_download_20251013.py
#   -> left_turn_gap/images/left_turn_gap_<signal>_phase_<n>_<detector>_20251013.jpg

# Step 2: read the values from the images
python left_turn_gap/extract_left_turn_gap_batch.py
#   -> left_turn_gap/signal_exports/<signal>/left_turn_gap_signal_<signal>_hourly.csv
#      and left_turn_gap_signal_<signal>_summary.csv
```

### Useful options (both extract scripts)

| Option | Meaning |
|---|---|
| `--signal-id 7` | Process only this signal. Repeat for more: `--signal-id 7 --signal-id 7162` |
| `--signals-file FILE` | Use another signal list instead of `signals.txt` |
| `--images-dir DIR` | Read images from another folder |
| `--output-dir DIR` | Write CSVs to another folder |
| `--overwrite` | Replace exports that already exist (otherwise they are skipped) |
| `--hourly-mode MODE` | Left Turn Gap only. `area_average` (default) uses the July 2026 corrected bar-width method; `component_average` averages each bar separately |

Run any script with `--help` to see all options.

## Check that it works (no internet needed)

You can reproduce the saved example outputs from the example images:

```bash
mkdir -p test/images && cp example_outputs/split_monitor/signal_7/*.jpg test/images/
python split_monitor/extract_split_monitor_batch.py --signal-id 7 \
  --images-dir test/images --output-dir test/out --overwrite
```

The phase 2 rows of `test/out/7/split_monitor_signal_7_hourly.csv` should match
`example_outputs/split_monitor/signal_7/split_monitor_signal_7_hourly.csv` exactly.
The example CSVs also contain other phases, whose images are not included, so compare
phase 2 only. The same check works for Left Turn Gap with
`example_outputs/left_turn_gap/signal_7/`. Delete the `test/` folder afterwards.

*Verified December 2026: phase 2 results for signal 7 matched the examples exactly for
both metrics.*

## Things to know

- **The study date is fixed in the code.** The download scripts collect 13 October 2025
  (`RUN_DATE` near the top of each `run_*_download_20251013.py`). Change it to collect
  another day.
- **The download scripts depend on the live ATSPM website.** If GDOT changes the page
  layout, step 1 may stop working, but step 2 still works on saved images.
- **Re-running is safe.** The download scripts skip signals that already finished, and the
  extract scripts skip existing exports unless you pass `--overwrite`.
- **Left Turn Gap hours with no gap bars are left blank.** In the July 2026 final dataset,
  some of these were set to 0.0 during QA review.
- Downloaded images and generated CSVs are excluded from git (see `.gitignore`).
- The protocols in `docs/` describe an optional manual workflow (reviewing charts with
  Gemini). They still refer to an older `analysis_plan_20251013/` folder layout; in this
  repository, those files now sit inside `split_monitor/` and `left_turn_gap/`.
