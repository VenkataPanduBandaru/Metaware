"""
Dorsal Attention Network BOLD Prediction Pipeline (CNN-based).

Predicts DAN state from eye-tracking features using a 1D CNN.
Pipeline stages:
  1. Feature Engineering  — load existing + compute 9 new ET features
  2. Output Construction  — DAN activation, network connectivity, BOLD rate-of-change vectors
  3. Dimensionality Reduction — PCA on inputs (95% var) and outputs (90% var)
  4. Model Training       — 1D CNN with temporal convolutions
  5. Evaluation           — per-component metrics + reconstruction MAE
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ET_FEATURES_EXISTING = [
    "fix_count", "fix_dur_mean_ms", "fix_dur_total_ms",
    "sacc_count", "sacc_vel_mean", "blink_count", "blink_frequency",
    "gaze_x_mean", "gaze_y_mean", "gaze_x_std", "gaze_y_std",
    "pupil_mean", "valid_frac", "pupil_mean_blink_weighted",
]

ET_FEATURES_NEW = [
    "Microsaccade_Rate", "Microsaccade_Direction", "Ocular_Tremor",
    "Scanpath_Entropy", "Vergence_Micro_Fluctuations", "Pupillary_Hippus",
    "Time_to_First_Fixation", "Fixation_Frequency", "Blink_Duration",
]

ET_FEATURES_ALL = ET_FEATURES_EXISTING + ET_FEATURES_NEW


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SubjectResult:
    """Result container for a single subject's CNN pipeline run."""
    subject_id: str
    cnn_model: Any                    # torch.nn.Module
    input_pca_model: Any              # sklearn PCA
    output_pca_model: Any             # sklearn PCA
    input_scaler: Any                 # sklearn StandardScaler
    n_input_components: int
    n_output_components: int
    sequence_length: int
    metrics: dict                     # mse_per_component, r_per_component, r2_per_component, mae_original_space
    training_history: dict            # train_loss, val_loss per epoch
    y_pred_pca: np.ndarray
    y_true_pca: np.ndarray
    y_pred_reconstructed: np.ndarray
    y_true_original: np.ndarray


@dataclass
class SubjectResultRidge:
    """Result container for a single subject's Ridge regression pipeline run."""
    subject_id: str
    ridge_model: Any                  # sklearn MultiOutputRegressor(Ridge)
    input_pca_model: Any              # sklearn PCA
    output_pca_model: Any             # sklearn PCA
    input_scaler: Any                 # sklearn StandardScaler
    n_input_components: int
    n_output_components: int
    lag_window: int                   # number of lagged TR steps used as features
    best_alpha: float                 # best Ridge alpha from CV
    metrics: dict                     # mse_per_component, r_per_component, r2_per_component, mae_original_space
    y_pred_pca: np.ndarray
    y_true_pca: np.ndarray
    y_pred_reconstructed: np.ndarray
    y_true_original: np.ndarray


# ---------------------------------------------------------------------------
# PyTorch CNN model
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn

    class DAN1DCNN(nn.Module):
        """1D Convolutional Neural Network for DAN state prediction.

        Input:  (batch, sequence_length, n_input_components)
        Output: (batch, n_output_components)
        """

        def __init__(
            self,
            n_input_components: int,
            n_output_components: int,
            sequence_length: int = 5,
            n_filters: int = 32,
            kernel_size: int = 3,
            n_conv_layers: int = 1,
            dropout_rate: float = 0.2,
        ) -> None:
            super().__init__()
            self.n_input_components = n_input_components
            self.n_output_components = n_output_components
            self.sequence_length = sequence_length

            # Single conv layer with 32 filters — appropriate for ~600 training samples
            layers: list[nn.Module] = []
            in_channels = n_input_components
            for i in range(n_conv_layers):
                out_channels = n_filters * (2 ** i)
                layers += [
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(out_channels),   # stabilises training on small data
                    nn.ReLU(),
                    nn.Dropout(p=dropout_rate),
                ]
                in_channels = out_channels

            self.conv_layers = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(in_channels, n_output_components)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (batch, seq_len, n_input_components)
            # Conv1d expects (batch, channels, length)
            x = x.permute(0, 2, 1)
            x = self.conv_layers(x)
            x = self.pool(x).squeeze(-1)
            return self.fc(x)

    _TORCH_AVAILABLE = True

except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. CNN functionality will be disabled.")

    class DAN1DCNN:  # type: ignore[no-redef]
        """Placeholder when PyTorch is not installed."""
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for DAN1DCNN. Install with: pip install torch")



# ---------------------------------------------------------------------------
# Stage 1: Feature Engineering — Existing Features
# ---------------------------------------------------------------------------

def load_existing_et_features(
    subject_id: str,
    data_root: str | Path = "data/fMRI",
) -> pd.DataFrame:
    """Load et_bold_aligned.csv and return DataFrame of existing ET features.

    Logs warnings for missing expected columns but continues with available ones.
    Raises FileNotFoundError if CSV is missing.
    Raises ValueError if fewer than 50 rows remain after NaN drop.
    """
    csv_path = Path(data_root) / subject_id / "et_bold_aligned.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Identify which expected columns are present
    present = [c for c in ET_FEATURES_EXISTING if c in df.columns]
    missing = [c for c in ET_FEATURES_EXISTING if c not in df.columns]
    if missing:
        logger.warning(
            "Subject %s: missing expected ET columns (will be excluded): %s",
            subject_id, missing,
        )

    if not present:
        raise ValueError(
            f"Subject {subject_id}: no expected ET feature columns found in {csv_path}"
        )

    features = df[present].copy()

    # Drop rows where ALL present features are NaN
    valid_mask = features.notna().any(axis=1)
    n_dropped = (~valid_mask).sum()
    if n_dropped > 0:
        logger.warning(
            "Subject %s: dropped %d TRs with all-NaN feature rows",
            subject_id, n_dropped,
        )
    features = features[valid_mask].reset_index(drop=True)

    if len(features) < 50:
        raise ValueError(
            f"Insufficient data for subject {subject_id}: "
            f"only {len(features)} rows remain after NaN drop (minimum 50 required)"
        )

    return features


# ---------------------------------------------------------------------------
# Stage 1: Feature Engineering — New Features
# ---------------------------------------------------------------------------

def _pixels_to_degrees(pixels: np.ndarray, pixels_per_degree: float = 30.0) -> np.ndarray:
    """Convert pixel distances to degrees of visual angle."""
    return pixels / pixels_per_degree


def engineer_new_et_features(
    samples_df: pd.DataFrame,
    events_df: pd.DataFrame,
    msgs_df: pd.DataFrame,
    tr_onsets: pd.Series,
    tr_duration_ms: float = 1000.0,
    pixels_per_degree: float = 30.0,
    hippus_window_trs: int = 10,
    hippus_fs: float = 1.0,
) -> pd.DataFrame:
    """Compute 9 new ET features aligned to TR windows.

    Parameters
    ----------
    samples_df : DataFrame with columns [time, gx, gy, gp] (or lx/ly/lp, rx/ry/rp)
    events_df  : DataFrame with columns [type, start, end, dur, ...] for FIXATION/SACCADE/BLINK
    msgs_df    : DataFrame with columns [time, text] for TRIALID messages
    tr_onsets  : Series of TR onset times in ms, indexed 0..N-1
    tr_duration_ms : Duration of each TR in ms (default 1000)
    pixels_per_degree : Conversion factor for visual angle
    hippus_window_trs : Sliding window size for Pupillary_Hippus computation
    hippus_fs  : Sampling frequency in Hz for PSD computation

    Returns
    -------
    DataFrame indexed by TR (0..N-1) with 9 columns: ET_FEATURES_NEW
    """
    from scipy.signal import welch
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import entropy as scipy_entropy

    n_trs = len(tr_onsets)
    results = {feat: np.full(n_trs, np.nan) for feat in ET_FEATURES_NEW}

    # Separate event types
    fix_df = events_df[events_df["type"].str.upper().str.contains("FIX", na=False)].copy() if "type" in events_df.columns else pd.DataFrame()
    sacc_df = events_df[events_df["type"].str.upper().str.contains("SAC", na=False)].copy() if "type" in events_df.columns else pd.DataFrame()
    blink_df = events_df[events_df["type"].str.upper().str.contains("BLINK", na=False)].copy() if "type" in events_df.columns else pd.DataFrame()

    # Determine gaze columns
    has_binocular = all(c in samples_df.columns for c in ["lx", "rx"])
    gx_col = "gx" if "gx" in samples_df.columns else ("lx" if "lx" in samples_df.columns else None)
    gy_col = "gy" if "gy" in samples_df.columns else ("ly" if "ly" in samples_df.columns else None)
    gp_col = "gp" if "gp" in samples_df.columns else ("lp" if "lp" in samples_df.columns else None)
    time_col = "time" if "time" in samples_df.columns else samples_df.columns[0]

    for tr_idx in range(n_trs):
        t_start = tr_onsets.iloc[tr_idx]
        t_end = t_start + tr_duration_ms

        # Samples in this TR window
        tr_mask = (samples_df[time_col] >= t_start) & (samples_df[time_col] < t_end)
        tr_samples = samples_df[tr_mask]

        # Saccades in this TR window
        if len(sacc_df) > 0 and "start" in sacc_df.columns:
            sacc_mask = (sacc_df["start"] >= t_start) & (sacc_df["start"] < t_end)
            tr_saccs = sacc_df[sacc_mask]
        else:
            tr_saccs = pd.DataFrame()

        # Fixations in this TR window
        if len(fix_df) > 0 and "start" in fix_df.columns:
            fix_mask = (fix_df["start"] >= t_start) & (fix_df["start"] < t_end)
            tr_fixes = fix_df[fix_mask]
        else:
            tr_fixes = pd.DataFrame()

        # Blinks in this TR window
        if len(blink_df) > 0 and "start" in blink_df.columns:
            blink_mask = (blink_df["start"] >= t_start) & (blink_df["start"] < t_end)
            tr_blinks = blink_df[blink_mask]
        else:
            tr_blinks = pd.DataFrame()

        # 1. Microsaccade_Rate: saccades with amplitude < 1 degree
        if len(tr_saccs) > 0:
            saccs = tr_saccs.copy()
            # Compute amplitude from sx/sy → ex/ey if ampl column absent
            if "ampl" not in saccs.columns and all(c in saccs.columns for c in ["sx", "sy", "ex", "ey"]):
                dx = saccs["ex"].values - saccs["sx"].values
                dy = saccs["ey"].values - saccs["sy"].values
                saccs["ampl"] = np.sqrt(dx**2 + dy**2)
                saccs["angle"] = np.degrees(np.arctan2(dy, dx)) % 360
            if "ampl" in saccs.columns:
                ampl_deg = _pixels_to_degrees(saccs["ampl"].values, pixels_per_degree)
                results["Microsaccade_Rate"][tr_idx] = float((ampl_deg < 1.0).sum())
            else:
                results["Microsaccade_Rate"][tr_idx] = 0.0
        else:
            results["Microsaccade_Rate"][tr_idx] = 0.0

        # 2. Microsaccade_Direction: mean angular direction of microsaccades
        # Compute amplitude from start/end positions if ampl column absent
        if len(tr_saccs) > 0:
            saccs = tr_saccs.copy()
            # Compute amplitude from sx/sy → ex/ey if not already present
            if "ampl" not in saccs.columns and all(c in saccs.columns for c in ["sx", "sy", "ex", "ey"]):
                dx = saccs["ex"].values - saccs["sx"].values
                dy = saccs["ey"].values - saccs["sy"].values
                saccs = saccs.copy()
                saccs["ampl"] = np.sqrt(dx**2 + dy**2)
                saccs["angle"] = np.degrees(np.arctan2(dy, dx)) % 360
            if "ampl" in saccs.columns:
                ampl_deg = _pixels_to_degrees(saccs["ampl"].values, pixels_per_degree)
                micro_mask = ampl_deg < 1.0
                if micro_mask.sum() > 0 and "angle" in saccs.columns:
                    angles = saccs["angle"].values[micro_mask]
                    results["Microsaccade_Direction"][tr_idx] = float(np.nanmean(angles % 360))
            # else stays NaN

        # 3. Ocular_Tremor: RMS of residual gaze after low-pass filtering
        if gx_col and len(tr_samples) >= 5:
            gx = tr_samples[gx_col].values.astype(float)
            valid = ~np.isnan(gx)
            if valid.sum() >= 5:
                gx_valid = gx[valid]
                window = min(5, len(gx_valid))
                smoothed = uniform_filter1d(gx_valid, size=window)
                residual = gx_valid - smoothed
                results["Ocular_Tremor"][tr_idx] = float(np.sqrt(np.mean(residual ** 2)))

        # 4. Scanpath_Entropy: Shannon entropy of 2D fixation histogram
        if len(tr_fixes) > 0:
            # Support both gavx/gavy (EyeLink summary) and gx/gy (events_clean)
            fx_col = "gavx" if "gavx" in tr_fixes.columns else ("gx" if "gx" in tr_fixes.columns else None)
            fy_col = "gavy" if "gavy" in tr_fixes.columns else ("gy" if "gy" in tr_fixes.columns else None)
            if fx_col and fy_col:
                fx = tr_fixes[fx_col].dropna().values
                fy = tr_fixes[fy_col].dropna().values
                if len(fx) >= 2:
                    hist, _, _ = np.histogram2d(fx, fy, bins=10)
                    flat = hist.ravel()
                    flat = flat[flat > 0]
                    prob = flat / flat.sum()
                    results["Scanpath_Entropy"][tr_idx] = float(scipy_entropy(prob))
            # else stays NaN

        # 5. Vergence_Micro_Fluctuations: std dev of L-R horizontal gaze difference
        if has_binocular and "lx" in tr_samples.columns and "rx" in tr_samples.columns:
            lx = tr_samples["lx"].values.astype(float)
            rx = tr_samples["rx"].values.astype(float)
            valid = ~(np.isnan(lx) | np.isnan(rx))
            if valid.sum() >= 2:
                diff = lx[valid] - rx[valid]
                results["Vergence_Micro_Fluctuations"][tr_idx] = float(np.std(diff))
        # else stays NaN (monocular data)

        # 6. Pupillary_Hippus: PSD in 0.05-0.3 Hz band (computed per-TR using sliding window)
        # Will be computed post-loop using sliding window

        # 7. Time_to_First_Fixation: latency from TR onset to first fixation
        if len(tr_fixes) > 0 and "start" in tr_fixes.columns:
            first_fix_start = tr_fixes["start"].min()
            results["Time_to_First_Fixation"][tr_idx] = float(first_fix_start - t_start)
        # else stays NaN

        # 8. Fixation_Frequency: fixations per second
        if len(tr_fixes) > 0:
            results["Fixation_Frequency"][tr_idx] = float(len(tr_fixes) / (tr_duration_ms / 1000.0))
        else:
            results["Fixation_Frequency"][tr_idx] = 0.0

        # 9. Blink_Duration: mean blink duration in ms
        if len(tr_blinks) > 0 and "dur" in tr_blinks.columns:
            results["Blink_Duration"][tr_idx] = float(tr_blinks["dur"].mean())
        # else stays NaN

    # 6. Pupillary_Hippus: sliding window PSD in 0.05-0.3 Hz
    # Compute per-TR pupil mean timeseries first
    if gp_col:
        pupil_ts = np.full(n_trs, np.nan)
        for tr_idx in range(n_trs):
            t_start = tr_onsets.iloc[tr_idx]
            t_end = t_start + tr_duration_ms
            tr_mask = (samples_df[time_col] >= t_start) & (samples_df[time_col] < t_end)
            tr_samples = samples_df[tr_mask]
            if len(tr_samples) > 0 and gp_col in tr_samples.columns:
                vals = tr_samples[gp_col].values.astype(float)
                valid = vals[~np.isnan(vals)]
                if len(valid) > 0:
                    pupil_ts[tr_idx] = float(np.mean(valid))

        for tr_idx in range(n_trs):
            win_start = max(0, tr_idx - hippus_window_trs + 1)
            window_data = pupil_ts[win_start:tr_idx + 1]
            valid_window = window_data[~np.isnan(window_data)]
            if len(valid_window) >= hippus_window_trs:
                freqs, psd = welch(valid_window, fs=hippus_fs, nperseg=min(len(valid_window), 8))
                band_mask = (freqs >= 0.05) & (freqs <= 0.3)
                if band_mask.sum() > 0:
                    results["Pupillary_Hippus"][tr_idx] = float(np.sum(psd[band_mask]))
            # else stays NaN

    return pd.DataFrame(results, index=range(n_trs))


def assemble_et_features_all(
    existing_features: pd.DataFrame,
    new_features: pd.DataFrame,
    nan_threshold: float = 0.20,
) -> pd.DataFrame:
    """Concatenate existing and new ET features, aligned by TR index.

    Drops rows where more than nan_threshold fraction of columns are NaN.
    Returns DataFrame with up to 23 columns (14 existing + 9 new).
    """
    # Align on common index
    combined = pd.concat([existing_features, new_features], axis=1)

    # Drop rows with too many NaNs
    max_nan = int(nan_threshold * combined.shape[1])
    nan_counts = combined.isna().sum(axis=1)
    valid_mask = nan_counts <= max_nan
    n_dropped = (~valid_mask).sum()
    if n_dropped > 0:
        logger.warning("assemble_et_features_all: dropped %d rows with >%.0f%% NaN values", n_dropped, nan_threshold * 100)

    return combined[valid_mask].reset_index(drop=True)



# ---------------------------------------------------------------------------
# Stage 2: Output Construction — fMRI Data Loading
# ---------------------------------------------------------------------------

def load_fmri_data(
    subject_id: str,
    data_root: str | Path = "data/fMRI",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load parcel timeseries, parcel metadata, and network timeseries.

    Returns (parcel_ts_df, parcel_meta_df, network_ts_df).
    Raises FileNotFoundError if any file is missing.
    """
    base = Path(data_root) / subject_id

    parcel_ts_path = base / "parcel_timeseries.csv"
    parcel_meta_path = base / "parcel_metadata.csv"
    network_ts_path = base / "network_timeseries.csv"

    for p in [parcel_ts_path, parcel_meta_path, network_ts_path]:
        if not p.exists():
            raise FileNotFoundError(f"fMRI data file not found: {p}")

    parcel_ts_df = pd.read_csv(parcel_ts_path, index_col=0)
    parcel_meta_df = pd.read_csv(parcel_meta_path, index_col=0)
    network_ts_df = pd.read_csv(network_ts_path, index_col=0)

    return parcel_ts_df, parcel_meta_df, network_ts_df


# ---------------------------------------------------------------------------
# Stage 2: Output Construction — DAN Activation Vector
# ---------------------------------------------------------------------------

def _zscore_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score each column independently."""
    return (df - df.mean()) / (df.std() + 1e-9)


def _angle_of_first_pc(matrix: np.ndarray) -> float:
    """Return angle (radians) of first principal component of a 2D matrix."""
    from sklearn.decomposition import PCA as _PCA
    if matrix.shape[1] < 2 or matrix.shape[0] < 2:
        return 0.0
    pca = _PCA(n_components=1)
    pca.fit(matrix)
    pc1 = pca.components_[0]
    return float(np.arctan2(pc1[1], pc1[0]))


def _sliding_window_direction(matrix: np.ndarray, window_size: int = 20) -> np.ndarray:
    """Compute per-TR direction angle using a sliding window PCA.

    For each TR, fits PCA on the window [max(0, t-window_size+1) .. t] and
    returns the angle of the first PC. Falls back to 0.0 when the window is
    too small (< 2 rows or < 2 columns).

    Parameters
    ----------
    matrix      : (n_trs, n_features)
    window_size : number of TRs in the sliding window

    Returns
    -------
    direction : (n_trs,) array of angles in radians
    """
    n_trs = matrix.shape[0]
    direction = np.zeros(n_trs)
    for t in range(n_trs):
        win_start = max(0, t - window_size + 1)
        window = matrix[win_start : t + 1]
        if window.shape[0] >= 2 and window.shape[1] >= 2:
            direction[t] = _angle_of_first_pc(window)
    return direction


def construct_dan_activation_vector(
    parcel_ts_df: pd.DataFrame,
    parcel_meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute DAN activation magnitude and direction per TR.

    Returns DataFrame with columns ['dan_activation_magnitude', 'dan_activation_direction'].
    Logs warning if fewer than 2 DAN parcels found.
    """
    # Identify DAN parcels
    dan_mask = parcel_meta_df["network_name"].str.contains("Dorsal Attention", case=False, na=False)
    dan_parcel_ids = parcel_meta_df[dan_mask].index.tolist()

    if len(dan_parcel_ids) < 2:
        logger.warning(
            "construct_dan_activation_vector: only %d DAN parcels found (minimum 2 recommended)",
            len(dan_parcel_ids),
        )

    if len(dan_parcel_ids) == 0:
        n_trs = parcel_ts_df.shape[1]
        return pd.DataFrame({
            "dan_activation_magnitude": np.zeros(n_trs),
            "dan_activation_direction": np.zeros(n_trs),
        })

    # parcel_ts_df: rows=parcels, cols=timepoints
    # Filter to DAN parcels that exist in timeseries
    available_ids = [pid for pid in dan_parcel_ids if pid in parcel_ts_df.index]
    dan_ts = parcel_ts_df.loc[available_ids]  # shape: (n_dan_parcels, n_trs)

    # Z-score each parcel's timeseries across time
    dan_ts_z = _zscore_columns(dan_ts.T).T  # z-score across time dimension

    # Transpose to (n_trs, n_dan_parcels) for per-TR computation
    dan_matrix = dan_ts_z.values.T  # shape: (n_trs, n_dan_parcels)

    # Magnitude: L2 norm across parcels per TR
    magnitude = np.linalg.norm(dan_matrix, axis=1)

    # Direction: per-TR angle using sliding window PCA (window=20 TRs)
    # This gives a time-varying direction rather than a single global constant.
    direction = _sliding_window_direction(dan_matrix, window_size=20)

    return pd.DataFrame({
        "dan_activation_magnitude": magnitude,
        "dan_activation_direction": direction,
    })


# ---------------------------------------------------------------------------
# Stage 2: Output Construction — Network Connectivity Vector
# ---------------------------------------------------------------------------

def _rv_coefficient(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute RV coefficient between two matrices X and Y."""
    # RV = trace(X X^T Y Y^T) / sqrt(trace((X X^T)^2) * trace((Y Y^T)^2))
    XX = X @ X.T
    YY = Y @ Y.T
    numerator = np.trace(XX @ YY)
    denom = np.sqrt(np.trace(XX @ XX) * np.trace(YY @ YY))
    if denom < 1e-12:
        return 0.0
    return float(numerator / denom)


def construct_network_connectivity_vector(
    parcel_ts_df: pd.DataFrame,
    parcel_meta_df: pd.DataFrame,
    network_ts_df: pd.DataFrame,
    window_size: int = 20,
) -> pd.DataFrame:
    """Compute network connectivity magnitude and direction per TR.

    Uses sliding-window RV correlation between DAN and each other network.
    Returns DataFrame with columns ['network_connectivity_magnitude', 'network_connectivity_direction'].
    Raises ValueError if fewer than 2 non-DAN networks available.
    """
    # Identify DAN parcels
    dan_mask = parcel_meta_df["network_name"].str.contains("Dorsal Attention", case=False, na=False)
    dan_parcel_ids = [pid for pid in parcel_meta_df[dan_mask].index if pid in parcel_ts_df.index]

    if len(dan_parcel_ids) == 0:
        raise ValueError("No DAN parcels found in parcel metadata.")

    dan_ts = parcel_ts_df.loc[dan_parcel_ids].values.T  # (n_trs, n_dan_parcels)

    # Other networks from network_timeseries
    all_networks = network_ts_df.index.tolist()
    other_networks = [n for n in all_networks if "dorsal attention" not in n.lower()]

    if len(other_networks) < 2:
        raise ValueError(
            f"Insufficient networks for connectivity computation: "
            f"found {len(other_networks)} non-DAN networks (minimum 2 required)"
        )

    n_trs = dan_ts.shape[0]
    n_networks = len(other_networks)
    rv_matrix = np.full((n_trs, n_networks), np.nan)

    # network_ts_df: rows=networks, cols=timepoints
    for net_idx, net_name in enumerate(other_networks):
        net_ts = network_ts_df.loc[net_name].values  # (n_trs,)

        for tr_idx in range(n_trs):
            win_start = max(0, tr_idx - window_size + 1)
            win_end = tr_idx + 1
            if win_end - win_start < 2:
                continue

            dan_win = dan_ts[win_start:win_end]       # (win, n_dan_parcels)
            net_win = net_ts[win_start:win_end].reshape(-1, 1)  # (win, 1)

            rv_matrix[tr_idx, net_idx] = _rv_coefficient(dan_win, net_win)

    # Magnitude: L2 norm of RV vector per TR
    magnitude = np.nansum(rv_matrix ** 2, axis=1) ** 0.5

    # Direction: per-TR angle using sliding window PCA on valid rows
    # Fill NaN rows with zeros before sliding window to avoid gaps
    rv_filled = np.where(np.isnan(rv_matrix), 0.0, rv_matrix)
    direction = _sliding_window_direction(rv_filled, window_size=20)

    return pd.DataFrame({
        "network_connectivity_magnitude": magnitude,
        "network_connectivity_direction": direction,
    })


# ---------------------------------------------------------------------------
# Stage 2: Output Construction — BOLD Rate of Change Vector
# ---------------------------------------------------------------------------

def construct_bold_rate_of_change_vector(
    parcel_ts_df: pd.DataFrame,
    parcel_meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute BOLD rate-of-change magnitude and direction per TR.

    Uses first-order finite difference on z-scored DAN parcel timeseries.
    Returns DataFrame with columns ['bold_roc_magnitude', 'bold_roc_direction'].
    """
    # Identify DAN parcels
    dan_mask = parcel_meta_df["network_name"].str.contains("Dorsal Attention", case=False, na=False)
    dan_parcel_ids = [pid for pid in parcel_meta_df[dan_mask].index if pid in parcel_ts_df.index]

    if len(dan_parcel_ids) == 0:
        n_trs = parcel_ts_df.shape[1]
        return pd.DataFrame({
            "bold_roc_magnitude": np.zeros(n_trs),
            "bold_roc_direction": np.zeros(n_trs),
        })

    dan_ts = parcel_ts_df.loc[dan_parcel_ids].values.T  # (n_trs, n_dan_parcels)

    # Z-score each parcel across time
    dan_ts_z = (dan_ts - dan_ts.mean(axis=0)) / (dan_ts.std(axis=0) + 1e-9)

    n_trs, n_parcels = dan_ts_z.shape
    roc = np.zeros_like(dan_ts_z)

    # Forward difference for all TRs except last
    roc[:-1] = dan_ts_z[1:] - dan_ts_z[:-1]
    # Backward difference for last TR
    roc[-1] = dan_ts_z[-1] - dan_ts_z[-2]

    # Magnitude: L2 norm across parcels per TR
    magnitude = np.linalg.norm(roc, axis=1)

    # Direction: per-TR angle using sliding window PCA (window=20 TRs)
    direction = _sliding_window_direction(roc, window_size=20)

    return pd.DataFrame({
        "bold_roc_magnitude": magnitude,
        "bold_roc_direction": direction,
    })



# ---------------------------------------------------------------------------
# Stage 3: Dimensionality Reduction
# ---------------------------------------------------------------------------

def temporal_split(
    X: pd.DataFrame | np.ndarray,
    Y: pd.DataFrame | np.ndarray,
    train_ratio: float = 0.8,
) -> tuple:
    """Split (X, Y) preserving temporal order.

    Returns (X_train, X_test, Y_train, Y_test).
    No shuffling at any point.
    """
    n = len(X)
    split_idx = int(n * train_ratio)

    if isinstance(X, pd.DataFrame):
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    else:
        X_train, X_test = X[:split_idx], X[split_idx:]

    if isinstance(Y, pd.DataFrame):
        Y_train, Y_test = Y.iloc[:split_idx], Y.iloc[split_idx:]
    else:
        Y_train, Y_test = Y[:split_idx], Y[split_idx:]

    return X_train, X_test, Y_train, Y_test


def apply_input_pca(
    X_train: pd.DataFrame | np.ndarray,
    X_test: pd.DataFrame | np.ndarray,
    variance_threshold: float = 0.95,
) -> tuple:
    """Z-score and apply PCA to input features.

    Fits on training data only. Selects components explaining >= variance_threshold variance.
    Returns (X_train_pca, X_test_pca, input_pca_model, scaler, n_components).
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    X_train_arr = X_train.values.copy() if isinstance(X_train, pd.DataFrame) else np.array(X_train, copy=True)
    X_test_arr = X_test.values.copy() if isinstance(X_test, pd.DataFrame) else np.array(X_test, copy=True)

    # Replace NaN with column means (from training set)
    col_means = np.nanmean(X_train_arr, axis=0)
    for col_idx in range(X_train_arr.shape[1]):
        nan_mask = np.isnan(X_train_arr[:, col_idx])
        X_train_arr[nan_mask, col_idx] = col_means[col_idx]
        nan_mask_test = np.isnan(X_test_arr[:, col_idx])
        X_test_arr[nan_mask_test, col_idx] = col_means[col_idx]

    # Z-score standardize using training statistics
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_arr)
    X_test_scaled = scaler.transform(X_test_arr)

    # Fit PCA on training data
    max_components = min(X_train_scaled.shape[0], X_train_scaled.shape[1])
    pca = PCA(n_components=max_components)
    pca.fit(X_train_scaled)

    # Select components explaining >= variance_threshold
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, variance_threshold) + 1)
    n_components = min(n_components, max_components)

    logger.info(
        "apply_input_pca: selected %d components explaining %.1f%% variance",
        n_components, cumvar[n_components - 1] * 100,
    )

    # Refit with selected number of components
    pca_final = PCA(n_components=n_components)
    X_train_pca = pca_final.fit_transform(X_train_scaled)
    X_test_pca = pca_final.transform(X_test_scaled)

    return X_train_pca, X_test_pca, pca_final, scaler, n_components


def apply_output_pca(
    Y_train: pd.DataFrame | np.ndarray,
    Y_test: pd.DataFrame | np.ndarray,
    variance_threshold: float = 0.90,
) -> tuple:
    """Apply PCA to output vectors.

    Fits on training data only. Selects components explaining >= variance_threshold variance.
    Returns (Y_train_pca, Y_test_pca, output_pca_model, n_components).
    """
    from sklearn.decomposition import PCA

    Y_train_arr = Y_train.values.copy() if isinstance(Y_train, pd.DataFrame) else np.array(Y_train, copy=True)
    Y_test_arr = Y_test.values.copy() if isinstance(Y_test, pd.DataFrame) else np.array(Y_test, copy=True)

    # Replace NaN with column means
    col_means = np.nanmean(Y_train_arr, axis=0)
    for col_idx in range(Y_train_arr.shape[1]):
        nan_mask = np.isnan(Y_train_arr[:, col_idx])
        Y_train_arr[nan_mask, col_idx] = col_means[col_idx]
        nan_mask_test = np.isnan(Y_test_arr[:, col_idx])
        Y_test_arr[nan_mask_test, col_idx] = col_means[col_idx]

    max_components = min(Y_train_arr.shape[0], Y_train_arr.shape[1])
    pca = PCA(n_components=max_components)
    pca.fit(Y_train_arr)

    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, variance_threshold) + 1)
    n_components = min(n_components, max_components)

    logger.info(
        "apply_output_pca: selected %d components explaining %.1f%% variance",
        n_components, cumvar[n_components - 1] * 100,
    )

    pca_final = PCA(n_components=n_components)
    Y_train_pca = pca_final.fit_transform(Y_train_arr)
    Y_test_pca = pca_final.transform(Y_test_arr)

    return Y_train_pca, Y_test_pca, pca_final, n_components


# ---------------------------------------------------------------------------
# Stage 4: Model Training — Sequence Creation
# ---------------------------------------------------------------------------

def create_cnn_sequences(
    X_pca: np.ndarray,
    Y_pca: np.ndarray,
    sequence_length: int = 10,
    hrf_lag: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding window sequences for CNN input, accounting for HRF lag.

    The BOLD signal lags eye-tracking by ~5 TRs (~5 s) due to the haemodynamic
    response. We therefore pair X[t] with Y[t + hrf_lag], so the model learns
    to predict future BOLD from current eye-tracking.

    Input shape:  (n_samples, sequence_length, n_input_components)
    Output shape: (n_samples, n_output_components)

    Sample at index i uses X from [i-sequence_length+1 .. i] to predict
    Y[i + hrf_lag].  The last hrf_lag samples are dropped because their
    target Y is out of range.
    """
    n = len(X_pca)
    n_in = X_pca.shape[1]

    # Valid range: we need Y[i + hrf_lag] to exist, so i < n - hrf_lag
    n_valid = n - hrf_lag
    if n_valid <= 0:
        raise ValueError(
            f"Not enough samples ({n}) for hrf_lag={hrf_lag}. "
            "Reduce hrf_lag or provide more data."
        )

    X_seq = np.zeros((n_valid, sequence_length, n_in), dtype=np.float32)
    Y_targets = Y_pca[hrf_lag:].astype(np.float32)  # shift Y forward by hrf_lag

    for i in range(n_valid):
        start = max(0, i - sequence_length + 1)
        window = X_pca[start : i + 1]
        # Pad at the beginning if needed
        if len(window) < sequence_length:
            pad = np.repeat(window[:1], sequence_length - len(window), axis=0)
            window = np.vstack([pad, window])
        X_seq[i] = window.astype(np.float32)

    return X_seq, Y_targets


# ---------------------------------------------------------------------------
# Stage 4: Model Training — CNN Architecture
# ---------------------------------------------------------------------------

def build_1d_cnn(
    n_input_components: int,
    n_output_components: int,
    sequence_length: int = 5,
    n_filters: int = 32,
    kernel_size: int = 3,
    n_conv_layers: int = 1,
    dropout_rate: float = 0.2,
) -> "DAN1DCNN":
    """Build and return a small DAN1DCNN model instance.

    Defaults are tuned for small fMRI datasets (~600 training samples):
      - 1 conv layer with 32 filters (vs original 2 layers × 64/128)
      - sequence_length=5 (vs 10) — fewer parameters, less overfitting
      - dropout=0.2 + BatchNorm for regularisation
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Install with: pip install torch")
    return DAN1DCNN(
        n_input_components=n_input_components,
        n_output_components=n_output_components,
        sequence_length=sequence_length,
        n_filters=n_filters,
        kernel_size=kernel_size,
        n_conv_layers=n_conv_layers,
        dropout_rate=dropout_rate,
    )


# ---------------------------------------------------------------------------
# Stage 4: Model Training — Training Loop
# ---------------------------------------------------------------------------

def train_cnn(
    model: "DAN1DCNN",
    X_train_seq: np.ndarray,
    Y_train_pca: np.ndarray,
    X_val_seq: np.ndarray,
    Y_val_pca: np.ndarray,
    n_epochs: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    patience: int = 25,
) -> dict:
    """Train the CNN model with Adam optimizer, MSE loss, and ReduceLROnPlateau scheduler.

    Uses early stopping based on validation loss (patience=25).
    Learning rate is halved when val_loss plateaus for 10 epochs.
    Logs training and validation loss per epoch.
    Returns training history dict with keys 'train_loss' and 'val_loss'.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Install with: pip install torch")

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train_pca, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_seq, dtype=torch.float32)
    Y_val_t = torch.tensor(Y_val_pca, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, Y_train_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Halve LR when val_loss hasn't improved for 10 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(n_epochs):
        # Training
        model.train()
        epoch_train_loss = 0.0
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, Y_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * len(X_batch)
        epoch_train_loss /= len(X_train_t)

        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t.to(device))
            val_loss = criterion(val_preds, Y_val_t.to(device)).item()

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            "Epoch %d/%d — train_loss=%.4f  val_loss=%.4f  lr=%.2e",
            epoch + 1, n_epochs, epoch_train_loss, val_loss, current_lr,
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch + 1, patience)
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return history



# ---------------------------------------------------------------------------
# Stage 5: Evaluation — Metrics
# ---------------------------------------------------------------------------

def evaluate_cnn(
    model: "DAN1DCNN",
    X_test_seq: np.ndarray,
    Y_test_pca: np.ndarray,
    output_pca_model: Any,
    Y_test_original: np.ndarray,
) -> dict:
    """Evaluate CNN on test split.

    Computes per-component MSE, Pearson r, R² in PCA space.
    Reconstructs predictions to original space and computes MAE.
    Returns metrics dict.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Install with: pip install torch")

    import torch
    from scipy import stats
    from sklearn.metrics import r2_score, mean_absolute_error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
        y_pred_pca = model(X_t).cpu().numpy()

    n_components = Y_test_pca.shape[1]
    mse_per_component = np.zeros(n_components)
    r_per_component = np.full(n_components, np.nan)
    r2_per_component = np.zeros(n_components)

    for i in range(n_components):
        y_true_i = Y_test_pca[:, i]
        y_pred_i = y_pred_pca[:, i]

        mse_per_component[i] = float(np.mean((y_true_i - y_pred_i) ** 2))
        r2_per_component[i] = float(r2_score(y_true_i, y_pred_i))

        if np.std(y_true_i) < 1e-9 or np.std(y_pred_i) < 1e-9:
            logger.warning("Constant array in component %d; r=NaN", i)
        else:
            r_val, _ = stats.pearsonr(y_true_i, y_pred_i)
            r_per_component[i] = float(r_val)

    # Reconstruct to original space
    y_pred_reconstructed = output_pca_model.inverse_transform(y_pred_pca)
    mae_original = float(mean_absolute_error(Y_test_original, y_pred_reconstructed))

    return {
        "mse_per_component": mse_per_component,
        "r_per_component": r_per_component,
        "r2_per_component": r2_per_component,
        "mae_original_space": mae_original,
        "y_pred_pca": y_pred_pca,
        "y_true_pca": Y_test_pca,
        "y_pred_reconstructed": y_pred_reconstructed,
    }


# ---------------------------------------------------------------------------
# Stage 5: Evaluation — Visualization
# ---------------------------------------------------------------------------

def plot_pca_loadings(
    pca_model: Any,
    feature_names: list[str],
    subject_id: str,
    out_dir: Path,
    prefix: str,
) -> None:
    """Save heatmap of PCA component loadings.

    Output: {out_dir}/{subject_id}_{prefix}_pca_loadings.png
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loadings = pca_model.components_.T  # (n_features, n_components)
    n_components = loadings.shape[1]
    component_labels = [f"PC{i+1}" for i in range(n_components)]

    fig, ax = plt.subplots(figsize=(max(6, n_components * 0.8), max(4, len(feature_names) * 0.4)))
    sns.heatmap(
        loadings,
        xticklabels=component_labels,
        yticklabels=feature_names,
        cmap="RdBu_r",
        center=0,
        annot=n_components <= 10,
        fmt=".2f",
        ax=ax,
        cbar_kws={"label": "Loading"},
    )
    ax.set_title(f"Subject {subject_id} — {prefix} PCA Loadings")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject_id}_{prefix}_pca_loadings.png", dpi=100)
    plt.close(fig)


def plot_cnn_predictions(
    y_true_pca: np.ndarray,
    y_pred_pca: np.ndarray,
    metrics: dict,
    subject_id: str,
    out_dir: Path,
) -> None:
    """Save multi-panel plot of predicted vs actual output PCA components.

    Output: {out_dir}/{subject_id}_dan_cnn_prediction.png
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_components = y_true_pca.shape[1]
    fig, axes = plt.subplots(n_components, 2, figsize=(14, 3 * n_components))
    if n_components == 1:
        axes = axes.reshape(1, 2)

    r_vals = metrics.get("r_per_component", np.full(n_components, np.nan))
    r2_vals = metrics.get("r2_per_component", np.full(n_components, np.nan))
    tr_idx = np.arange(len(y_true_pca))

    for i in range(n_components):
        # Time series
        axes[i, 0].plot(tr_idx, y_true_pca[:, i], lw=0.8, label="Actual")
        axes[i, 0].plot(tr_idx, y_pred_pca[:, i], lw=0.8, ls="--", label="Predicted")
        axes[i, 0].set_title(f"PC{i+1}  r={r_vals[i]:.3f}  R²={r2_vals[i]:.3f}")
        axes[i, 0].set_xlabel("TR")
        axes[i, 0].legend(fontsize=7)
        axes[i, 0].grid(True, alpha=0.2)

        # Scatter
        axes[i, 1].scatter(y_true_pca[:, i], y_pred_pca[:, i], s=8, alpha=0.5)
        lims = [
            min(y_true_pca[:, i].min(), y_pred_pca[:, i].min()),
            max(y_true_pca[:, i].max(), y_pred_pca[:, i].max()),
        ]
        axes[i, 1].plot(lims, lims, "k--", lw=0.8)
        axes[i, 1].set_xlabel("Actual")
        axes[i, 1].set_ylabel("Predicted")
        axes[i, 1].set_title(f"PC{i+1} Scatter")
        axes[i, 1].grid(True, alpha=0.2)

    fig.suptitle(f"Subject {subject_id} — DAN CNN Predictions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject_id}_dan_cnn_prediction.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 5: Evaluation — Model Persistence
# ---------------------------------------------------------------------------

def save_model_weights(
    model: "DAN1DCNN",
    subject_id: str,
    out_dir: Path,
) -> Path:
    """Save trained CNN weights to {out_dir}/{subject_id}_dan_cnn_model.pt.

    Returns the path to the saved file.
    """
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Install with: pip install torch")

    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{subject_id}_dan_cnn_model.pt"
    torch.save(model.state_dict(), save_path)
    logger.info("Saved model weights to %s", save_path)
    return save_path


# ---------------------------------------------------------------------------
# Data Validation
# ---------------------------------------------------------------------------

def validate_data_quality(
    features_df: pd.DataFrame,
    nan_threshold: float = 0.20,
) -> None:
    """Log warnings for features with >nan_threshold fraction of NaN values."""
    for col in features_df.columns:
        nan_frac = features_df[col].isna().mean()
        if nan_frac > nan_threshold:
            logger.warning(
                "Feature '%s' has %.1f%% missing values (threshold: %.0f%%)",
                col, nan_frac * 100, nan_threshold * 100,
            )


def validate_tr_alignment(
    *dataframes: pd.DataFrame,
    names: list[str] | None = None,
) -> None:
    """Raise ValueError if DataFrames have different lengths (TR counts)."""
    lengths = [len(df) for df in dataframes]
    if len(set(lengths)) > 1:
        label = names or [f"df{i}" for i in range(len(dataframes))]
        detail = ", ".join(f"{n}={l}" for n, l in zip(label, lengths))
        raise ValueError(f"TR index mismatch across output vectors: {detail}")



# ---------------------------------------------------------------------------
# Ridge Regression Pipeline
# ---------------------------------------------------------------------------

def build_lagged_features(
    X_pca: np.ndarray,
    lag_window: int = 5,
    hrf_lag: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Build lagged feature matrix for Ridge regression.

    For each time point t, concatenates X[t-lag_window+1 .. t] into a flat
    feature vector, then pairs it with Y[t + hrf_lag] to account for the
    haemodynamic delay.

    Returns
    -------
    X_lagged : (n_valid, lag_window * n_input_components)
    valid_indices : (n_valid,) — original row indices used (for aligning Y)
    """
    n, n_in = X_pca.shape
    n_valid = n - hrf_lag
    if n_valid <= 0:
        raise ValueError(
            f"Not enough samples ({n}) for hrf_lag={hrf_lag}. Reduce hrf_lag."
        )

    X_lagged = np.zeros((n_valid, lag_window * n_in), dtype=np.float32)
    for i in range(n_valid):
        start = max(0, i - lag_window + 1)
        window = X_pca[start : i + 1]
        if len(window) < lag_window:
            pad = np.repeat(window[:1], lag_window - len(window), axis=0)
            window = np.vstack([pad, window])
        X_lagged[i] = window.flatten().astype(np.float32)

    return X_lagged, np.arange(n_valid)


def train_ridge(
    X_train_lagged: np.ndarray,
    Y_train_pca: np.ndarray,
    alphas: list[float] | None = None,
) -> tuple[Any, float]:
    """Fit a multi-output Ridge regression with cross-validated alpha selection.

    Uses TimeSeriesSplit (5 folds) to respect temporal order.
    Returns (fitted model, best_alpha).
    """
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score

    if alphas is None:
        alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

    tscv = TimeSeriesSplit(n_splits=5)
    best_alpha = alphas[0]
    best_score = -np.inf

    for alpha in alphas:
        model = MultiOutputRegressor(Ridge(alpha=alpha))
        # neg_mean_squared_error: higher (less negative) is better
        scores = cross_val_score(
            model, X_train_lagged, Y_train_pca,
            cv=tscv, scoring="neg_mean_squared_error",
        )
        mean_score = scores.mean()
        logger.info("Ridge alpha=%.4f  CV neg-MSE=%.4f", alpha, mean_score)
        if mean_score > best_score:
            best_score = mean_score
            best_alpha = alpha

    logger.info("Best Ridge alpha: %.4f", best_alpha)
    final_model = MultiOutputRegressor(Ridge(alpha=best_alpha))
    final_model.fit(X_train_lagged, Y_train_pca)
    return final_model, best_alpha


def evaluate_ridge(
    model: Any,
    X_test_lagged: np.ndarray,
    Y_test_pca: np.ndarray,
    output_pca_model: Any,
    Y_test_original: np.ndarray,
) -> dict:
    """Evaluate Ridge model on test split.

    Computes per-component MSE, Pearson r, R² in PCA space.
    Reconstructs predictions to original space and computes MAE.
    Returns metrics dict matching the CNN evaluate_cnn format.
    """
    from scipy import stats
    from sklearn.metrics import r2_score, mean_absolute_error

    y_pred_pca = model.predict(X_test_lagged)

    n_components = Y_test_pca.shape[1]
    mse_per_component = np.zeros(n_components)
    r_per_component = np.full(n_components, np.nan)
    r2_per_component = np.zeros(n_components)

    for i in range(n_components):
        y_true_i = Y_test_pca[:, i]
        y_pred_i = y_pred_pca[:, i]

        mse_per_component[i] = float(np.mean((y_true_i - y_pred_i) ** 2))
        r2_per_component[i] = float(r2_score(y_true_i, y_pred_i))

        if np.std(y_true_i) < 1e-9 or np.std(y_pred_i) < 1e-9:
            logger.warning("Constant array in Ridge component %d; r=NaN", i)
        else:
            r_val, _ = stats.pearsonr(y_true_i, y_pred_i)
            r_per_component[i] = float(r_val)

    y_pred_reconstructed = output_pca_model.inverse_transform(y_pred_pca)
    mae_original = float(mean_absolute_error(Y_test_original, y_pred_reconstructed))

    return {
        "mse_per_component": mse_per_component,
        "r_per_component": r_per_component,
        "r2_per_component": r2_per_component,
        "mae_original_space": mae_original,
        "y_pred_pca": y_pred_pca,
        "y_true_pca": Y_test_pca,
        "y_pred_reconstructed": y_pred_reconstructed,
    }


def run_subject_ridge(
    subject_id: str,
    data_root: str | Path = "data/fMRI",
    et_root: str | Path | None = None,
    results_dir: str | Path = "results",
    train_ratio: float = 0.8,
    lag_window: int = 5,
    hrf_lag: int = 5,
    alphas: list[float] | None = None,
    skip_new_features: bool = True,
    **kwargs,
) -> SubjectResultRidge:
    """Run the Ridge regression pipeline for one subject.

    Identical data loading and preprocessing to run_subject (CNN), but
    replaces the CNN with a multi-output Ridge regression on lagged features.
    This is more appropriate for small datasets (~600 training samples).

    Parameters
    ----------
    lag_window : int
        Number of past TRs to include as features per sample (default 5).
        Creates lag_window × n_input_components features per sample.
    hrf_lag : int
        TRs to shift Y forward to account for haemodynamic delay (default 5).
    alphas : list of floats
        Ridge regularisation strengths to search over via TimeSeriesSplit CV.

    Returns SubjectResultRidge dataclass.
    """
    logger.info("=" * 60)
    logger.info("Starting Ridge pipeline for subject %s", subject_id)
    logger.info("=" * 60)

    # ── Stage 1: Feature Engineering ─────────────────────────────────────────
    logger.info("[1/10] Loading existing ET features...")
    existing_features = load_existing_et_features(subject_id, data_root)

    if skip_new_features or et_root is None:
        logger.info("[2/10] Skipping new feature engineering")
        et_features_all = existing_features
    else:
        logger.info("[2/10] Engineering new ET features...")
        et_subj_dir = Path(et_root) / subject_id
        samples_df = pd.read_csv(et_subj_dir / "samples_clean.csv")
        events_df  = pd.read_csv(et_subj_dir / "events_clean.csv")
        msgs_df    = pd.read_csv(et_subj_dir / "messages.csv")
        msg_col  = "msg" if "msg" in msgs_df.columns else "text"
        time_col = "time" if "time" in msgs_df.columns else msgs_df.columns[0]
        trialid_mask = msgs_df[msg_col].str.contains("TRIALID", case=False, na=False)
        tr_onsets = (
            msgs_df[trialid_mask][time_col].reset_index(drop=True)
            if trialid_mask.sum() > 0
            else pd.Series(np.arange(len(existing_features)) * 1000.0)
        )
        new_features = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        et_features_all = assemble_et_features_all(existing_features, new_features)

    # ── Stage 2: Output Construction ─────────────────────────────────────────
    logger.info("[3/10] Loading fMRI data...")
    parcel_ts_df, parcel_meta_df, network_ts_df = load_fmri_data(subject_id, data_root)

    logger.info("[4/10] Constructing output vectors...")
    dan_activation      = construct_dan_activation_vector(parcel_ts_df, parcel_meta_df)
    network_connectivity = construct_network_connectivity_vector(
        parcel_ts_df, parcel_meta_df, network_ts_df,
    )
    bold_roc = construct_bold_rate_of_change_vector(parcel_ts_df, parcel_meta_df)
    output_vectors = pd.concat([dan_activation, network_connectivity, bold_roc], axis=1)

    # Align TR counts
    n_common = min(len(et_features_all), len(output_vectors))
    et_features_all = et_features_all.iloc[:n_common].reset_index(drop=True)
    output_vectors  = output_vectors.iloc[:n_common].reset_index(drop=True)
    validate_tr_alignment(et_features_all, output_vectors,
                          names=["et_features", "output_vectors"])
    validate_data_quality(et_features_all)

    # ── Stage 3: Split + PCA ──────────────────────────────────────────────────
    logger.info("[5/10] Temporal split (train_ratio=%.2f)...", train_ratio)
    X_train, X_test, Y_train, Y_test = temporal_split(
        et_features_all, output_vectors, train_ratio=train_ratio,
    )

    logger.info("[6/10] Applying input PCA...")
    X_train_pca, X_test_pca, input_pca_model, input_scaler, n_input_components = apply_input_pca(
        X_train, X_test, variance_threshold=0.95,
    )

    logger.info("[7/10] Applying output PCA...")
    Y_train_pca, Y_test_pca, output_pca_model, n_output_components = apply_output_pca(
        Y_train, Y_test, variance_threshold=0.90,
    )

    # ── Stage 4: Build lagged features ───────────────────────────────────────
    logger.info("[8/10] Building lagged features (lag_window=%d, hrf_lag=%d)...",
                lag_window, hrf_lag)
    X_train_lagged, _ = build_lagged_features(X_train_pca, lag_window, hrf_lag)
    X_test_lagged,  _ = build_lagged_features(X_test_pca,  lag_window, hrf_lag)

    # Align Y with the hrf_lag shift
    Y_train_lagged = Y_train_pca[hrf_lag:]
    Y_test_lagged  = Y_test_pca[hrf_lag:]
    Y_test_original_aligned = Y_test.values[hrf_lag:]

    logger.info(
        "[8/10] Lagged feature matrix: train=%s  test=%s  features=%d",
        X_train_lagged.shape, X_test_lagged.shape, X_train_lagged.shape[1],
    )

    # ── Stage 5: Train Ridge ──────────────────────────────────────────────────
    logger.info("[9/10] Training Ridge regression with TimeSeriesSplit CV...")
    ridge_model, best_alpha = train_ridge(X_train_lagged, Y_train_lagged, alphas)

    # ── Stage 6: Evaluate ─────────────────────────────────────────────────────
    logger.info("[10/10] Evaluating Ridge on test split...")
    metrics = evaluate_ridge(
        ridge_model, X_test_lagged, Y_test_lagged,
        output_pca_model, Y_test_original_aligned,
    )

    # Visualisation — reuse CNN plot function
    plot_pca_loadings(
        input_pca_model, et_features_all.columns.tolist(),
        subject_id, results_dir, "ridge_input",
    )
    plot_pca_loadings(
        output_pca_model, output_vectors.columns.tolist(),
        subject_id, results_dir, "ridge_output",
    )
    plot_cnn_predictions(
        metrics["y_true_pca"], metrics["y_pred_pca"], metrics,
        subject_id, Path(results_dir),
    )

    logger.info("=" * 60)
    logger.info("Ridge pipeline complete for subject %s", subject_id)
    logger.info("  best_alpha: %.4f", best_alpha)
    logger.info("  MAE (original space): %.4f", metrics["mae_original_space"])
    logger.info("  Mean r:  %.3f", np.nanmean(metrics["r_per_component"]))
    logger.info("  Mean R²: %.3f", np.mean(metrics["r2_per_component"]))
    logger.info("=" * 60)

    return SubjectResultRidge(
        subject_id=subject_id,
        ridge_model=ridge_model,
        input_pca_model=input_pca_model,
        output_pca_model=output_pca_model,
        input_scaler=input_scaler,
        n_input_components=n_input_components,
        n_output_components=n_output_components,
        lag_window=lag_window,
        best_alpha=best_alpha,
        metrics=metrics,
        y_pred_pca=metrics["y_pred_pca"],
        y_true_pca=metrics["y_true_pca"],
        y_pred_reconstructed=metrics["y_pred_reconstructed"],
        y_true_original=Y_test_original_aligned,
    )


def run_all_ridge(
    subject_ids: list[str],
    **kwargs,
) -> pd.DataFrame:
    """Run Ridge pipeline for all subjects and return summary DataFrame.

    Saves to results/dan_ridge_prediction_summary.csv.
    """
    results_dir = kwargs.get("results_dir", "results")
    rows = []

    for subject_id in subject_ids:
        try:
            result = run_subject_ridge(subject_id, **kwargs)
            row = {
                "subject_id": subject_id,
                "model": "ridge",
                "best_alpha": result.best_alpha,
                "lag_window": result.lag_window,
                "n_input_components": result.n_input_components,
                "n_output_components": result.n_output_components,
                "mae_original_space": result.metrics["mae_original_space"],
                "mean_r": float(np.nanmean(result.metrics["r_per_component"])),
                "mean_r2": float(np.mean(result.metrics["r2_per_component"])),
            }
            for i, (mse, r, r2) in enumerate(zip(
                result.metrics["mse_per_component"],
                result.metrics["r_per_component"],
                result.metrics["r2_per_component"],
            )):
                row[f"mse_component_{i}"] = mse
                row[f"r_component_{i}"] = r
                row[f"r2_component_{i}"] = r2
            rows.append(row)
        except Exception as exc:
            logger.error("Ridge error for subject %s: %s", subject_id, exc, exc_info=True)

    if not rows:
        logger.warning("No subjects processed successfully.")
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "dan_ridge_prediction_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved Ridge summary to %s", summary_path)
    return summary


# ---------------------------------------------------------------------------
# CNN Orchestrator
# ---------------------------------------------------------------------------

def run_subject(
    subject_id: str,
    data_root: str | Path = "data/fMRI",
    et_root: str | Path | None = None,   # path to raw ET data dir, e.g. "data/ET"
    results_dir: str | Path = "results",
    train_ratio: float = 0.8,
    sequence_length: int = 5,
    hrf_lag: int = 5,
    n_epochs: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    skip_new_features: bool = True,  # False requires et_root with raw ET files
    **kwargs,
) -> SubjectResult:
    """Run the full CNN pipeline for one subject.

    Pipeline stages:
      1. Load existing ET features
      2. Engineer new ET features (if skip_new_features=False and et_root provided)
      3. Assemble all ET features
      4. Load fMRI data
      5. Construct 3 output vectors
      6. Temporal split
      7. Apply input PCA
      8. Apply output PCA
      9. Create CNN sequences (with HRF lag shift)
      10. Build and train CNN
      11. Evaluate on test split
      12. Plot PCA loadings and predictions
      13. Save model weights

    Parameters
    ----------
    hrf_lag : int
        Number of TRs to shift Y forward relative to X, accounting for the
        ~5 s haemodynamic response delay (default 5 TRs at TR=1 s).
    et_root : path to the ET data root directory (e.g. "data/ET").
              Subject-specific files are expected at {et_root}/{subject_id}/:
              - samples_clean.csv
              - events_clean.csv
              - messages.csv
              If None, new feature engineering is skipped regardless of skip_new_features.

    Returns SubjectResult dataclass.
    """
    logger.info("=" * 60)
    logger.info("Starting CNN pipeline for subject %s", subject_id)
    logger.info("=" * 60)

    # Stage 1: Feature Engineering
    logger.info("[1/13] Loading existing ET features...")
    existing_features = load_existing_et_features(subject_id, data_root)

    if skip_new_features or et_root is None:
        if not skip_new_features and et_root is None:
            logger.warning("et_root not provided — skipping new feature engineering")
        else:
            logger.info("[2/13] Skipping new feature engineering (skip_new_features=True)")
        logger.info("[3/13] Using %d existing features", len(existing_features.columns))
        et_features_all = existing_features
    else:
        logger.info("[2/13] Engineering 9 new ET features from raw data...")
        et_subj_dir = Path(et_root) / subject_id
        samples_path = et_subj_dir / "samples_clean.csv"
        events_path  = et_subj_dir / "events_clean.csv"
        msgs_path    = et_subj_dir / "messages.csv"

        for p in [samples_path, events_path, msgs_path]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Raw ET file not found: {p}\n"
                    f"Set skip_new_features=True to use existing features only."
                )

        samples_df = pd.read_csv(samples_path)
        events_df  = pd.read_csv(events_path)
        msgs_df    = pd.read_csv(msgs_path)

        # Extract TR onsets from TRIALID messages
        # messages.csv uses 'msg' column; filter for TRIALID entries
        msg_col = "msg" if "msg" in msgs_df.columns else "text"
        time_col = "time" if "time" in msgs_df.columns else msgs_df.columns[0]
        trialid_mask = msgs_df[msg_col].str.contains("TRIALID", case=False, na=False)
        if trialid_mask.sum() > 0:
            tr_onsets = msgs_df[trialid_mask][time_col].reset_index(drop=True)
            logger.info("[2/13] Using %d TRIALID messages as TR onsets", len(tr_onsets))
        else:
            # Fall back to uniform TR spacing based on existing features length
            n_trs = len(existing_features)
            tr_onsets = pd.Series(np.arange(n_trs) * 1000.0)
            logger.warning("[2/13] No TRIALID messages found; using uniform TR spacing")

        new_features = engineer_new_et_features(
            samples_df, events_df, msgs_df, tr_onsets,
        )

        logger.info("[3/13] Assembling all %d ET features...",
                    len(existing_features.columns) + len(new_features.columns))
        et_features_all = assemble_et_features_all(existing_features, new_features)
        logger.info("[3/13] Final feature matrix: %d TRs × %d features",
                    len(et_features_all), len(et_features_all.columns))

    # Stage 2: Output Construction
    logger.info("[4/13] Loading fMRI data...")
    parcel_ts_df, parcel_meta_df, network_ts_df = load_fmri_data(subject_id, data_root)

    logger.info("[5/13] Constructing DAN activation vector...")
    dan_activation = construct_dan_activation_vector(parcel_ts_df, parcel_meta_df)

    logger.info("[6/13] Constructing network connectivity vector...")
    network_connectivity = construct_network_connectivity_vector(
        parcel_ts_df, parcel_meta_df, network_ts_df,
    )

    logger.info("[7/13] Constructing BOLD rate-of-change vector...")
    bold_roc = construct_bold_rate_of_change_vector(parcel_ts_df, parcel_meta_df)

    # Concatenate output vectors
    output_vectors = pd.concat([dan_activation, network_connectivity, bold_roc], axis=1)

    # Align ET features and output vectors by TR count
    n_common = min(len(et_features_all), len(output_vectors))
    et_features_all = et_features_all.iloc[:n_common].reset_index(drop=True)
    output_vectors = output_vectors.iloc[:n_common].reset_index(drop=True)

    validate_tr_alignment(
        et_features_all, output_vectors,
        names=["et_features", "output_vectors"],
    )
    validate_data_quality(et_features_all)

    logger.info("[8/13] Temporal split (train_ratio=%.2f)...", train_ratio)
    X_train, X_test, Y_train, Y_test = temporal_split(
        et_features_all, output_vectors, train_ratio=train_ratio,
    )

    # Stage 3: Dimensionality Reduction
    logger.info("[9/13] Applying input PCA...")
    X_train_pca, X_test_pca, input_pca_model, input_scaler, n_input_components = apply_input_pca(
        X_train, X_test, variance_threshold=0.95,
    )

    logger.info("[10/13] Applying output PCA...")
    Y_train_pca, Y_test_pca, output_pca_model, n_output_components = apply_output_pca(
        Y_train, Y_test, variance_threshold=0.90,
    )

    # Stage 4: Model Training
    logger.info("[11/13] Creating CNN sequences (sequence_length=%d, hrf_lag=%d)...", sequence_length, hrf_lag)
    X_train_seq, Y_train_targets = create_cnn_sequences(X_train_pca, Y_train_pca, sequence_length, hrf_lag)
    X_test_seq, Y_test_targets = create_cnn_sequences(X_test_pca, Y_test_pca, sequence_length, hrf_lag)

    # Use last 20% of training data as validation
    val_split_idx = int(len(X_train_seq) * 0.8)
    X_val_seq = X_train_seq[val_split_idx:]
    Y_val_pca = Y_train_targets[val_split_idx:]
    X_train_seq = X_train_seq[:val_split_idx]
    Y_train_targets = Y_train_targets[:val_split_idx]

    logger.info("[12/13] Building and training CNN...")
    model = build_1d_cnn(
        n_input_components=n_input_components,
        n_output_components=n_output_components,
        sequence_length=sequence_length,
    )

    training_history = train_cnn(
        model, X_train_seq, Y_train_targets, X_val_seq, Y_val_pca,
        n_epochs=n_epochs, batch_size=batch_size, learning_rate=learning_rate,
        patience=25,
    )

    # Stage 5: Evaluation
    logger.info("[13/13] Evaluating on test split...")
    # Y_test_targets is already shifted by hrf_lag; align Y_test_original accordingly
    Y_test_original_aligned = Y_test.values[hrf_lag:] if hrf_lag > 0 else Y_test.values
    metrics = evaluate_cnn(
        model, X_test_seq, Y_test_targets, output_pca_model, Y_test_original_aligned,
    )

    # Visualization
    logger.info("Plotting PCA loadings...")
    plot_pca_loadings(
        input_pca_model, et_features_all.columns.tolist(),
        subject_id, results_dir, "input",
    )
    plot_pca_loadings(
        output_pca_model, output_vectors.columns.tolist(),
        subject_id, results_dir, "output",
    )

    logger.info("Plotting CNN predictions...")
    plot_cnn_predictions(
        metrics["y_true_pca"], metrics["y_pred_pca"], metrics,
        subject_id, results_dir,
    )

    # Save model
    logger.info("Saving model weights...")
    save_model_weights(model, subject_id, results_dir)

    logger.info("=" * 60)
    logger.info("Pipeline complete for subject %s", subject_id)
    logger.info("  MAE (original space): %.4f", metrics["mae_original_space"])
    logger.info("  Mean r: %.3f", np.nanmean(metrics["r_per_component"]))
    logger.info("  Mean R²: %.3f", np.mean(metrics["r2_per_component"]))
    logger.info("=" * 60)

    return SubjectResult(
        subject_id=subject_id,
        cnn_model=model,
        input_pca_model=input_pca_model,
        output_pca_model=output_pca_model,
        input_scaler=input_scaler,
        n_input_components=n_input_components,
        n_output_components=n_output_components,
        sequence_length=sequence_length,
        metrics=metrics,
        training_history=training_history,
        y_pred_pca=metrics["y_pred_pca"],
        y_true_pca=metrics["y_true_pca"],
        y_pred_reconstructed=metrics["y_pred_reconstructed"],
        y_true_original=Y_test.values,
    )


def run_all(
    subject_ids: list[str],
    **kwargs,
) -> pd.DataFrame:
    """Run CNN pipeline for all subjects.

    Catches per-subject exceptions and continues.
    Collects metrics into summary DataFrame.
    Saves to results/dan_cnn_prediction_summary.csv.

    Returns summary DataFrame.
    """
    results_dir = kwargs.get("results_dir", "results")
    rows = []

    for subject_id in subject_ids:
        try:
            result = run_subject(subject_id, **kwargs)

            row = {
                "subject_id": subject_id,
                "n_input_components": result.n_input_components,
                "n_output_components": result.n_output_components,
                "mae_original_space": result.metrics["mae_original_space"],
                "final_train_loss": result.training_history["train_loss"][-1],
                "final_val_loss": result.training_history["val_loss"][-1],
            }

            # Add per-component metrics
            for i, (mse, r, r2) in enumerate(zip(
                result.metrics["mse_per_component"],
                result.metrics["r_per_component"],
                result.metrics["r2_per_component"],
            )):
                row[f"mse_component_{i}"] = mse
                row[f"r_component_{i}"] = r
                row[f"r2_component_{i}"] = r2

            rows.append(row)

        except Exception as exc:
            logger.error("Error processing subject %s: %s", subject_id, exc, exc_info=True)

    if not rows:
        logger.warning("No subjects processed successfully.")
        return pd.DataFrame()

    summary = pd.DataFrame(rows)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "dan_cnn_prediction_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved summary to %s", summary_path)

    return summary
