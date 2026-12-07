"""
Make an input file for BASTA in XML format.
Supports DataFrame-to-ASCII conversion, parameter alias normalization (e.g. lum -> LPhot),
direct import in Jupyter notebooks (.ipynb), and CLI execution.
"""

import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
import pandas as pd
from basta.utils_examples import make_basta_input

# Resolve grid path relative to THIS script's location so it works from any working dir
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GRID_FILE = SCRIPT_DIR / "BASTA/grids/BaSTI_iso2018.hdf5"

# Map user-friendly parameter aliases to exact BASTA parameter names
PARAM_ALIASES = {
    "lum": "LPhot",
    "luminosity": "LPhot",
    "lphot": "LPhot",
    "teff": "Teff",
    "feh": "FeH",
    "fe_h": "FeH",
}

# Candidate source DataFrame column names for each canonical BASTA column
SOURCE_COL_CANDIDATES = {
    "starid": ["gaiadr3_id", "source_id", "starid"],
    "RA": ["ra", "RA"],
    "DEC": ["dec", "DEC"],
    "numax": ["numax"],
    "numax_err": ["e_numax", "numax_err"],
    "dnu": ["dnu"],
    "dnu_err": ["e_dnu", "dnu_err"],
    "Teff": ["teff", "Teff"],
    "Teff_err": ["e_teff", "Teff_err"],
    "FeH": ["fe_h", "feh", "FeH"],
    "FeH_err": ["e_fe_h", "e_feh", "FeH_err"],
    "logg": ["logg"],
    "logg_err": ["e_logg", "logg_err"],
    "LPhot": ["lum", "luminosity", "LPhot"],
    "LPhot_err": ["e_lum", "e_luminosity", "e_LPhot", "LPhot_err"],
}


def normalize_params(param_list):
    """Convert user parameter names/aliases (e.g. 'lum') to canonical BASTA names ('LPhot')."""
    normalized = []
    for p in param_list:
        canonical = PARAM_ALIASES.get(p.lower(), p)
        normalized.append(canonical)
    return normalized


def _find_source_col(df_columns, basta_col):
    """Find the matching column name in the DataFrame for a canonical BASTA column."""
    candidates = SOURCE_COL_CANDIDATES.get(basta_col, [basta_col, basta_col.lower()])
    for cand in candidates:
        if cand in df_columns:
            return cand
    return None


def prepare_basta_ascii(
    df,
    asciifile,
    params=("numax", "dnu", "Teff", "FeH", "logg"),
    workdir=None,
    numax_rel_err=0.05,
    dnu_rel_err=0.02,
    force_rel_seismic_err=False,
):
    """
    Filter a stellar DataFrame, preserve 64-bit Gaia DR3 IDs, map columns to BASTA
    conventions (including lum -> LPhot), and write a whitespace-separated ASCII file.
    """
    target_dir = Path(workdir).resolve() if workdir is not None else Path.cwd()
    ascii_path = Path(asciifile)
    if not ascii_path.is_absolute():
        ascii_path = target_dir / ascii_path

    canonical_params = normalize_params(params)

    # 0. Guard against float64 precision loss if gaiadr3_id was loaded as float
    id_col = _find_source_col(df.columns, "starid")
    if id_col and pd.api.types.is_float_dtype(df[id_col]):
        raise ValueError(
            f"'{id_col}' is float64 in the DataFrame, which already truncated the last digits. "
            f"Reload the source table with dtype={{'{id_col}': 'Int64'}} (or 'str')."
        )

    # Build ordered list of BASTA columns requested via `params`
    ordered_basta_cols = ["starid", "RA", "DEC"]
    for p in canonical_params:
        if p not in ("starid", "RA", "DEC"):
            ordered_basta_cols.extend([p, f"{p}_err"])

    # Match each required BASTA column to an actual column in `df`
    rename_map = {}
    required_source_cols = []
    for b_col in ordered_basta_cols:
        if force_rel_seismic_err and b_col in ("numax_err", "dnu_err"):
            continue
        src_col = _find_source_col(df.columns, b_col)
        if src_col is None:
            if b_col in ("numax_err", "dnu_err"):
                continue
            raise KeyError(
                f"Could not find a source column in DataFrame for '{b_col}'. "
                f"Checked: {SOURCE_COL_CANDIDATES.get(b_col, [b_col])}"
            )
        rename_map[src_col] = b_col
        required_source_cols.append(src_col)

    # 1. Filter out rows with missing values in required columns & deduplicate starid
    clean_df = df.dropna(subset=required_source_cols).drop_duplicates(subset=[id_col]).copy()

    # 2. Rename columns to BASTA names
    basta_df = clean_df[required_source_cols].rename(columns=rename_map)

    # Convert Int64/int64 directly to exact decimal string without float conversion
    basta_df["starid"] = basta_df["starid"].astype("Int64").astype(str)

    # Fallback/forced fractional uncertainties for numax / dnu
    if "numax_err" in ordered_basta_cols and "numax_err" not in basta_df.columns:
        basta_df["numax_err"] = numax_rel_err * basta_df["numax"]
    if "dnu_err" in ordered_basta_cols and "dnu_err" not in basta_df.columns:
        basta_df["dnu_err"] = dnu_rel_err * basta_df["dnu"]

    # 3. Enforce exact column order and export with '#' commented header for BASTA
    basta_df = basta_df[ordered_basta_cols]
    ascii_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ascii_path, "w") as f:
        f.write("# " + " ".join(ordered_basta_cols) + "\n")
        basta_df.to_csv(f, sep=" ", index=False, header=False)

    print(f"Exported {len(basta_df)} stars to {ascii_path}")
    return ascii_path


def define_input(
    define_io,
    define_fit,
    define_output,
    define_plots,
    define_intpol,
    *,
    name,
    asciifile,
    base_params,
    fitparams,
    outparams,
    workdir,
    gridfile,
):
    """
    Define user input for BASTA based on user-supplied arguments.
    """
    workdir = Path(workdir).resolve()

    # ==================================================================================
    # BLOCK 1: I/O
    # ==================================================================================
    xmlfilename = str(workdir / f"basta_input_{name}.xml")
    define_io["gridfile"] = str(Path(gridfile).resolve())

    # Route outputs and individual star .log files to <workdir>/logs/
    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    define_io["outputpath"] = str(log_dir)

    # Resolve ascii file path relative to workdir (unless already an absolute path)
    ascii_path = Path(asciifile)
    if not ascii_path.is_absolute():
        ascii_path = workdir / ascii_path
    define_io["asciifile"] = str(ascii_path.resolve())

    # Auto-build params tuple with normalized names (e.g. lum -> LPhot)
    canonical_base = normalize_params(base_params)
    expanded_params = ["starid", "RA", "DEC"]
    for p in canonical_base:
        if p not in ("starid", "RA", "DEC"):
            expanded_params.extend([p, f"{p}_err"])
    define_io["params"] = tuple(expanded_params)

    # ==================================================================================
    # BLOCK 2: Fitting control
    # ==================================================================================
    define_fit["fitparams"] = tuple(normalize_params(fitparams))

    # BLOCK 2a: Priors
    define_fit["priors"] = {
        "Teff": {"abstol": "500"},
        "FeH": {"abstol": "0.5"},
        "logg": {"abstol": "0.5"},
        "IMF": "salpeter1955",
    }

    # BLOCK 2b: Solar scaling
    define_fit["solarmodel"] = True
    define_fit["sundnu"] = 135.1
    define_fit["sunnumax"] = 3090.0

    # BLOCK 2c: Isochrones science case (overshooting, diffusion, mass loss, alpha)
    define_fit["odea"] = (0.2, 1, 0.3, 0)

    # ==================================================================================
    # BLOCK 3: Output control
    # ==================================================================================
    define_output["outparams"] = tuple(normalize_params(outparams))
    define_output["outputfile"] = f"basta_output_{name}.ascii"
    define_output["optionaloutputs"] = False

    # ==================================================================================
    # BLOCK 4: Plotting control (All disabled)
    # ==================================================================================
    define_plots["cornerplots"] = ()
    define_plots["kielplots"] = False
    define_plots["freqplots"] = False
    define_plots["nameinplot"] = False

    # ==================================================================================
    # BLOCK 5: Interpolation (Removed)
    # ==================================================================================
    return (
        xmlfilename,
        define_io,
        define_fit,
        define_output,
        define_plots,
        define_intpol,
    )


def create_basta_xml(
    name,
    asciifile,
    params,
    fitparams,
    outparams=("numax", "dnuAsf", "Teff", "FeH", "logg", "radPhot", "massfin", "age"),
    df=None,
    workdir=None,
    gridfile=DEFAULT_GRID_FILE,
    numax_rel_err=0.05,
    dnu_rel_err=0.02,
):
    """
    Generate a BASTA XML input file (and optionally export the ASCII table from a DataFrame first).
    Automatically normalizes aliases like 'lum' -> 'LPhot'.
    """
    target_dir = Path(workdir).resolve() if workdir is not None else Path.cwd()

    if df is not None:
        prepare_basta_ascii(
            df=df,
            asciifile=asciifile,
            params=params,
            workdir=target_dir,
            numax_rel_err=numax_rel_err,
            dnu_rel_err=dnu_rel_err,
        )

    configured_define_input = partial(
        define_input,
        name=name,
        asciifile=asciifile,
        base_params=params,
        fitparams=fitparams,
        outparams=outparams,
        workdir=target_dir,
        gridfile=gridfile,
    )

    # Mask Jupyter's kernel CLI args (--f=...) so BASTA's internal argparse doesn't exit
    with patch.object(sys, "argv", ["make_basta_input"]):
        make_basta_input(define_user_input=configured_define_input)

    return target_dir / f"basta_input_{name}.xml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a BASTA XML input file from user-defined parameters."
    )
    parser.add_argument("--name", required=True, help="Run identifier")
