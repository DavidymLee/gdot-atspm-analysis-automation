# GDOT ATSPM Analysis Automation

Automated OCR and computer vision pipeline for converting Georgia Department of Transportation Automated Traffic Signal Performance Measures (ATSPM) visualizations into structured datasets for traffic operations analysis.

## Overview

GDOT's ATSPM platform provides traffic signal performance information primarily through chart-based visualizations. While these visualizations are useful for manual review, extracting metrics across many signals and time periods can become repetitive and time-consuming.

This project automates that workflow by:

1. Downloading ATSPM visualizations using browser automation
2. Extracting traffic signal metrics using OCR and computer vision
3. Converting extracted values into structured CSV datasets
4. Supporting repeatable validation and QA/QC workflows

The current implementation supports:

- Split Monitor analysis
- Left-Turn Gap analysis

## Pipeline Architecture

ATSPM Portal
      ↓
Playwright Browser Automation
      ↓
Chart Image Downloads
      ↓
OpenCV Image Preprocessing
      ↓
Tesseract OCR
      ↓
Metric Extraction
      ↓
Validation / QA
      ↓
Structured CSV Outputs

### 1. Data Acquisition
Playwright automates retrieval of ATSPM chart-based reports for predefined traffic signals and analysis periods.

### 2. Image Processing
OpenCV isolates relevant regions of each visualization and prepares chart images for OCR.

### 3. OCR Extraction
Tesseract extracts signal identifiers, phase information, and traffic performance metrics.

### 4. Data Reconstruction
Python scripts aggregate extracted records into structured hourly and plan-period datasets.

### 5. QA/QC
Validation outputs support comparison between extracted values and source visualizations.

## Project Highlights

- Extracted performance data from GDOT ATSPM visual reports using Python, OCR, and image-processing techniques
- Converted graphical traffic signal performance outputs into structured datasets
- Automated extraction of signal timing, split utilization, and gap availability metrics across multiple signal phases
- Built repeatable workflows for batch processing, validation, and export review

## Tech Stack

- **Python 3** — core language for all pipeline stages
- **OpenCV (`cv2`)** — image preprocessing and chart region isolation
- **pytesseract** — OCR extraction of signal IDs, phases, and metric values from chart images
- **NumPy** — numeric processing of extracted values
- **Playwright** (async) — headless-browser automation for pulling chart reports directly from GDOT's ATSPM portal
- **CSV / `argparse`-based CLIs** — batch-processing entry points for each metric type

## How It Works

The pipeline runs in three stages per metric type (Split Monitor, Left-Turn Gap):

1. **Download** — `run_split_monitor_download_20251013.py` / `run_left_turn_gap_download_20251013.py` use Playwright to pull chart images from GDOT's ATSPM portal (`traffic.dot.ga.gov/ATSPM`) for a list of signals (`signals.txt`), saving them with a consistent naming convention documented in `docs/`.
2. **Extract** — `extract_split_monitor_batch.py` / `extract_left_turn_gap_batch.py` use OpenCV + pytesseract to OCR each chart image into structured per-image records (signal ID, phase, metric values).
3. **Rebuild** — `rebuild_split_monitor_exports.py` aggregates the OCR'd records into structured hourly and plan-period CSV summaries, ready for traffic engineering analysis (see `example_outputs/`).

## Repository Structure

```text
gdot-atspm-analysis-automation/
├── split_monitor/
│   ├── extract_split_monitor_batch.py
│   ├── rebuild_split_monitor_exports.py
│   └── run_split_monitor_download_20251013.py
├── left_turn_gap/
│   ├── extract_left_turn_gap_batch.py
│   └── run_left_turn_gap_download_20251013.py
├── docs/
│   ├── split_monitor_protocol_20251013.md
│   └── left_turn_gap_protocol_20251013.md
├── example_outputs/
│   ├── split_monitor/
│   ├── left_turn_gap/
│   └── qa/
├── .gitignore
└── README.md
```
