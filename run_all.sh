#!/usr/bin/env bash
# =============================================================================
# run_all.sh — Run the entire FamApp analytics project from scratch
# =============================================================================
# Usage: bash run_all.sh
# All steps are sequential. If any step fails, the script stops.
# =============================================================================
set -e  # Exit immediately on error

echo "=============================================="
echo " FamApp Product Analytics — Full Pipeline Run"
echo "=============================================="
echo ""

# ── STEP 1: Generate synthetic data ──────────────────────────────────────────
echo "STEP 1/4 — Generating synthetic data..."
python3 data_generation/generate_data.py
echo ""

# ── STEP 2: Run EDA ──────────────────────────────────────────────────────────
echo "STEP 2/4 — Running EDA..."
python3 notebooks/01_EDA.py
echo ""

# ── STEP 3: Feature engineering + uplift model ───────────────────────────────
echo "STEP 3/4 — Running features + uplift model..."
python3 notebooks/02_features_and_model.py
echo ""

# ── STEP 4: Experiment analysis ──────────────────────────────────────────────
echo "STEP 4/4 — Running experiment analysis..."
python3 notebooks/03_experiment_analysis.py
echo ""

echo "=============================================="
echo " All done!"
echo " Charts:  outputs/charts/ (14+ PNGs)"
echo " Data:    data/ (5 CSVs)"
echo " Outputs: outputs/ (features, RFM, uplift)"
echo "=============================================="
