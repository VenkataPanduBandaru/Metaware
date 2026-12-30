"""Tests for src/dan_prediction.py (CNN-based DAN prediction pipeline)."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.dan_prediction import (
    ET_FEATURES_EXISTING, ET_FEATURES_NEW, ET_FEATURES_ALL,
    SubjectResult, DAN1DCNN,
    load_existing_et_features, engineer_new_et_features, assemble_et_features_all,
    load_fmri_data, construct_dan_activation_vector,
    construct_network_connectivity_vector, construct_bold_rate_of_change_vector,
    temporal_split, apply_input_pca, apply_output_pca,
    create_cnn_sequences, build_1d_cnn, train_cnn, evaluate_cnn,
    plot_pca_loadings, plot_cnn_predictions, save_model_weights,
    validate_data_quality, validate_tr_alignment, run_subject, run_all,
)


_FIXTURE_FILES = ("et_bold_aligned.csv", "parcel_timeseries.csv",
                  "parcel_metadata.csv", "network_timeseries.csv")
_HAS_DAN_FIXTURE = all((Path("data/fMRI") / "100610" / f).exists() for f in _FIXTURE_FILES)
_skip_no_fixture = pytest.mark.skipif(
    not _HAS_DAN_FIXTURE,
    reason="needs git-ignored HCP fixture data/fMRI/100610/{" + ",".join(_FIXTURE_FILES) + "}",
)


# ---------------------------------------------------------------------------
# Helper factory functions
# ---------------------------------------------------------------------------

def make_parcel_ts_df(n_trs=100, n_parcels=20, seed=42):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, (n_parcels, n_trs))
    return pd.DataFrame(data, index=range(1, n_parcels + 1),
                        columns=[f"t{i}" for i in range(n_trs)])


def make_parcel_meta_df(n_parcels=20, n_dan=5, seed=42):
    rng = np.random.default_rng(seed)
    networks = ["Dorsal Attention"] * n_dan + ["Other Network"] * (n_parcels - n_dan)
    rng.shuffle(networks)
    return pd.DataFrame({
        "parcel_name": [f"Parcel_{i}" for i in range(1, n_parcels + 1)],
        "network_name": networks,
    }, index=range(1, n_parcels + 1))


def make_network_ts_df(n_trs=100, n_networks=5, seed=42):
    rng = np.random.default_rng(seed)
    base_networks = ["Dorsal Attention", "Frontoparietal", "Default Mode",
                     "Cingulo-Opercular", "Ventral Multimodal"]
    # Extend with generic names if more than 5 requested
    networks = base_networks[:min(n_networks, len(base_networks))]
    while len(networks) < n_networks:
        networks.append(f"Network_{len(networks)}")
    data = rng.normal(0, 1, (n_networks, n_trs))
    return pd.DataFrame(data, index=networks, columns=[f"t{i}" for i in range(n_trs)])


# ---------------------------------------------------------------------------
# Unit tests: load_existing_et_features
# ---------------------------------------------------------------------------

class TestLoadExistingETFeatures:

    @_skip_no_fixture
    def test_load_with_real_fixture(self):
        features = load_existing_et_features("100610", data_root="data/fMRI")
        assert isinstance(features, pd.DataFrame)
        for col in ["blink_count", "blink_frequency", "pupil_mean"]:
            assert col in features.columns
        assert len(features) >= 50
        assert not features.isna().all(axis=1).any()

    def test_missing_file_raises_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_existing_et_features("nonexistent", data_root=tmp_path)

    def test_insufficient_data_raises_error(self, tmp_path):
        subj_dir = tmp_path / "test_subj"
        subj_dir.mkdir()
        df = pd.DataFrame({"blink_count": list(range(10)) + [np.nan] * 90,
                           "pupil_mean": list(range(10)) + [np.nan] * 90})
        df.to_csv(subj_dir / "et_bold_aligned.csv", index=False)
        with pytest.raises(ValueError, match="Insufficient data"):
            load_existing_et_features("test_subj", data_root=tmp_path)


# ---------------------------------------------------------------------------
# Unit tests: load_fmri_data
# ---------------------------------------------------------------------------

class TestLoadFMRIData:

    @_skip_no_fixture
    def test_load_with_real_fixture(self):
        parcel_ts, parcel_meta, network_ts = load_fmri_data("100610", data_root="data/fMRI")
        assert isinstance(parcel_ts, pd.DataFrame)
        assert isinstance(parcel_meta, pd.DataFrame)
        assert isinstance(network_ts, pd.DataFrame)
        assert len(parcel_ts) > 0
        assert len(parcel_meta) > 0
        assert len(network_ts) > 0

    def test_missing_file_raises_error(self, tmp_path):
        (tmp_path / "missing_subj").mkdir()
        with pytest.raises(FileNotFoundError):
            load_fmri_data("missing_subj", data_root=tmp_path)


# ---------------------------------------------------------------------------
# Unit tests: construct_dan_activation_vector
# ---------------------------------------------------------------------------

class TestConstructDANActivationVector:

    def test_returns_two_columns(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        result = construct_dan_activation_vector(parcel_ts, parcel_meta)
        assert "dan_activation_magnitude" in result.columns
        assert "dan_activation_direction" in result.columns
        assert len(result) == 50

    def test_magnitude_non_negative(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        result = construct_dan_activation_vector(parcel_ts, parcel_meta)
        assert (result["dan_activation_magnitude"] >= 0).all()

    @_skip_no_fixture
    def test_with_real_data(self):
        parcel_ts, parcel_meta, _ = load_fmri_data("100610", data_root="data/fMRI")
        result = construct_dan_activation_vector(parcel_ts, parcel_meta)
        assert len(result) == parcel_ts.shape[1]
        assert result["dan_activation_magnitude"].notna().all()


# ---------------------------------------------------------------------------
# Unit tests: construct_network_connectivity_vector
# ---------------------------------------------------------------------------

class TestConstructNetworkConnectivityVector:

    def test_returns_two_columns(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        network_ts = make_network_ts_df(n_trs=50, n_networks=5)
        result = construct_network_connectivity_vector(parcel_ts, parcel_meta, network_ts, window_size=5)
        assert "network_connectivity_magnitude" in result.columns
        assert "network_connectivity_direction" in result.columns
        assert len(result) == 50

    def test_raises_with_too_few_networks(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        # Only 1 non-DAN network
        network_ts = make_network_ts_df(n_trs=50, n_networks=2)
        with pytest.raises(ValueError, match="Insufficient networks"):
            construct_network_connectivity_vector(parcel_ts, parcel_meta, network_ts)

    @_skip_no_fixture
    def test_with_real_data(self):
        parcel_ts, parcel_meta, network_ts = load_fmri_data("100610", data_root="data/fMRI")
        result = construct_network_connectivity_vector(parcel_ts, parcel_meta, network_ts)
        assert len(result) == parcel_ts.shape[1]


# ---------------------------------------------------------------------------
# Unit tests: construct_bold_rate_of_change_vector
# ---------------------------------------------------------------------------

class TestConstructBOLDRateOfChangeVector:

    def test_returns_two_columns(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        result = construct_bold_rate_of_change_vector(parcel_ts, parcel_meta)
        assert "bold_roc_magnitude" in result.columns
        assert "bold_roc_direction" in result.columns
        assert len(result) == 50

    def test_magnitude_non_negative(self):
        parcel_ts = make_parcel_ts_df(n_trs=50, n_parcels=10)
        parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3)
        result = construct_bold_rate_of_change_vector(parcel_ts, parcel_meta)
        assert (result["bold_roc_magnitude"] >= 0).all()

    @_skip_no_fixture
    def test_with_real_data(self):
        parcel_ts, parcel_meta, _ = load_fmri_data("100610", data_root="data/fMRI")
        result = construct_bold_rate_of_change_vector(parcel_ts, parcel_meta)
        assert len(result) == parcel_ts.shape[1]


# ---------------------------------------------------------------------------
# Unit tests: temporal_split
# ---------------------------------------------------------------------------

class TestTemporalSplit:

    def test_default_ratio(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(0, 1, (100, 5)))
        Y = pd.DataFrame(rng.normal(0, 1, (100, 3)))
        X_tr, X_te, Y_tr, Y_te = temporal_split(X, Y)
        assert len(X_tr) == 80
        assert len(X_te) == 20
        assert len(Y_tr) == 80
        assert len(Y_te) == 20

    def test_no_overlap(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"t": np.arange(100)})
        Y = pd.DataFrame({"v": rng.normal(0, 1, 100)})
        X_tr, X_te, _, _ = temporal_split(X, Y)
        assert X_tr["t"].max() < X_te["t"].min()

    def test_covers_all_rows(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(0, 1, (100, 3)))
        Y = pd.DataFrame(rng.normal(0, 1, (100, 2)))
        X_tr, X_te, Y_tr, Y_te = temporal_split(X, Y)
        assert len(X_tr) + len(X_te) == 100


# ---------------------------------------------------------------------------
# Unit tests: apply_input_pca
# ---------------------------------------------------------------------------

class TestApplyInputPCA:

    def test_returns_correct_shapes(self):
        rng = np.random.default_rng(42)
        X_tr = pd.DataFrame(rng.normal(0, 1, (80, 14)))
        X_te = pd.DataFrame(rng.normal(0, 1, (20, 14)))
        X_tr_pca, X_te_pca, pca, scaler, n = apply_input_pca(X_tr, X_te)
        assert X_tr_pca.shape[0] == 80
        assert X_te_pca.shape[0] == 20
        assert X_tr_pca.shape[1] == n
        assert X_te_pca.shape[1] == n

    def test_explains_95_percent_variance(self):
        rng = np.random.default_rng(42)
        X_tr = pd.DataFrame(rng.normal(0, 1, (100, 14)))
        X_te = pd.DataFrame(rng.normal(0, 1, (20, 14)))
        _, _, pca, _, _ = apply_input_pca(X_tr, X_te, variance_threshold=0.95)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        assert cumvar[-1] >= 0.95


# ---------------------------------------------------------------------------
# Unit tests: apply_output_pca
# ---------------------------------------------------------------------------

class TestApplyOutputPCA:

    def test_returns_correct_shapes(self):
        rng = np.random.default_rng(42)
        Y_tr = pd.DataFrame(rng.normal(0, 1, (80, 6)))
        Y_te = pd.DataFrame(rng.normal(0, 1, (20, 6)))
        Y_tr_pca, Y_te_pca, pca, n = apply_output_pca(Y_tr, Y_te)
        assert Y_tr_pca.shape[0] == 80
        assert Y_te_pca.shape[0] == 20
        assert Y_tr_pca.shape[1] == n

    def test_explains_90_percent_variance(self):
        rng = np.random.default_rng(42)
        Y_tr = pd.DataFrame(rng.normal(0, 1, (100, 6)))
        Y_te = pd.DataFrame(rng.normal(0, 1, (20, 6)))
        _, _, pca, _ = apply_output_pca(Y_tr, Y_te, variance_threshold=0.90)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        assert cumvar[-1] >= 0.90


# ---------------------------------------------------------------------------
# Unit tests: create_cnn_sequences
# ---------------------------------------------------------------------------

class TestCreateCNNSequences:

    def test_output_shapes(self):
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (100, 5)).astype(np.float32)
        Y = rng.normal(0, 1, (100, 3)).astype(np.float32)
        X_seq, Y_tgt = create_cnn_sequences(X, Y, sequence_length=10)
        assert X_seq.shape == (100 - 5, 10, 5)
        assert Y_tgt.shape == (100 - 5, 3)

    def test_sequence_length_1(self):
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (50, 4)).astype(np.float32)
        Y = rng.normal(0, 1, (50, 2)).astype(np.float32)
        X_seq, Y_tgt = create_cnn_sequences(X, Y, sequence_length=1)
        assert X_seq.shape == (50 - 5, 1, 4)


# ---------------------------------------------------------------------------
# Unit tests: plot functions
# ---------------------------------------------------------------------------

class TestPlotFunctions:

    def test_plot_pca_loadings_creates_file(self, tmp_path):
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (50, 6))
        pca = PCA(n_components=3).fit(X)
        feature_names = [f"feat_{i}" for i in range(6)]
        plot_pca_loadings(pca, feature_names, "sub01", tmp_path, "input")
        assert (tmp_path / "sub01_input_pca_loadings.png").exists()

    def test_plot_pca_loadings_creates_out_dir(self, tmp_path):
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (50, 4))
        pca = PCA(n_components=2).fit(X)
        new_dir = tmp_path / "nested" / "results"
        plot_pca_loadings(pca, ["a", "b", "c", "d"], "sub01", new_dir, "output")
        assert (new_dir / "sub01_output_pca_loadings.png").exists()

    def test_plot_cnn_predictions_creates_file(self, tmp_path):
        rng = np.random.default_rng(42)
        y_true = rng.normal(0, 1, (50, 2))
        y_pred = rng.normal(0, 1, (50, 2))
        metrics = {
            "r_per_component": np.array([0.5, 0.3]),
            "r2_per_component": np.array([0.25, 0.09]),
        }
        plot_cnn_predictions(y_true, y_pred, metrics, "sub01", tmp_path)
        assert (tmp_path / "sub01_dan_cnn_prediction.png").exists()


# ---------------------------------------------------------------------------
# Unit tests: data validation
# ---------------------------------------------------------------------------

class TestEngineerNewETFeatures:
    """Tests for engineer_new_et_features()."""

    def _make_synthetic_data(self, n_trs=20, seed=42):
        """Create minimal synthetic ET data for testing."""
        rng = np.random.default_rng(seed)
        n_samples = n_trs * 10
        tr_onsets = pd.Series(np.arange(n_trs) * 1000.0)

        samples_df = pd.DataFrame({
            "time": np.linspace(0, n_trs * 1000, n_samples),
            "gx": rng.normal(512, 50, n_samples),
            "gy": rng.normal(384, 50, n_samples),
            "gp": rng.normal(2500, 200, n_samples),
        })

        events_df = pd.DataFrame({
            "type": ["FIXATION"] * 8 + ["SACCADE"] * 6 + ["BLINK"] * 4,
            "start": rng.uniform(0, n_trs * 1000, 18),
            "end": rng.uniform(0, n_trs * 1000, 18),
            "dur": rng.uniform(100, 500, 18),
            "gavx": rng.normal(512, 50, 18),
            "gavy": rng.normal(384, 50, 18),
            "ampl": rng.uniform(0.1, 5.0, 18),
            "angle": rng.uniform(0, 360, 18),
        })

        msgs_df = pd.DataFrame({"time": [], "text": []})
        return samples_df, events_df, msgs_df, tr_onsets

    def test_returns_9_columns(self):
        """Assert exactly 9 new feature columns returned."""
        from src.dan_prediction import ET_FEATURES_NEW
        samples_df, events_df, msgs_df, tr_onsets = self._make_synthetic_data()
        result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ET_FEATURES_NEW

    def test_returns_correct_row_count(self):
        """Assert row count matches number of TR onsets."""
        samples_df, events_df, msgs_df, tr_onsets = self._make_synthetic_data(n_trs=30)
        result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        assert len(result) == 30

    def test_microsaccade_rate_non_negative(self):
        """Microsaccade_Rate should be >= 0 for all TRs."""
        samples_df, events_df, msgs_df, tr_onsets = self._make_synthetic_data()
        result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        assert (result["Microsaccade_Rate"].fillna(0) >= 0).all()

    def test_fixation_frequency_non_negative(self):
        """Fixation_Frequency should be >= 0 for all TRs."""
        samples_df, events_df, msgs_df, tr_onsets = self._make_synthetic_data()
        result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        assert (result["Fixation_Frequency"].fillna(0) >= 0).all()

    def test_empty_events_returns_nan_for_direction(self):
        """With no saccades, Microsaccade_Direction should be NaN."""
        rng = np.random.default_rng(42)
        n_trs = 10
        tr_onsets = pd.Series(np.arange(n_trs) * 1000.0)
        samples_df = pd.DataFrame({
            "time": np.linspace(0, n_trs * 1000, 100),
            "gx": rng.normal(512, 50, 100),
            "gy": rng.normal(384, 50, 100),
            "gp": rng.normal(2500, 200, 100),
        })
        # No saccades in events
        events_df = pd.DataFrame({
            "type": ["FIXATION"] * 5,
            "start": rng.uniform(0, n_trs * 1000, 5),
            "end": rng.uniform(0, n_trs * 1000, 5),
            "dur": rng.uniform(100, 500, 5),
            "gavx": rng.normal(512, 50, 5),
            "gavy": rng.normal(384, 50, 5),
            "ampl": rng.uniform(0.1, 5.0, 5),
            "angle": rng.uniform(0, 360, 5),
        })
        msgs_df = pd.DataFrame({"time": [], "text": []})
        result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
        # Microsaccade_Direction should be NaN when no microsaccades
        assert result["Microsaccade_Direction"].isna().all()


class TestAssembleETFeaturesAll:
    """Tests for assemble_et_features_all()."""

    def test_combines_all_columns(self):
        """All columns from both inputs should appear in output."""
        rng = np.random.default_rng(42)
        existing = pd.DataFrame({col: rng.normal(0, 1, 100) for col in ET_FEATURES_EXISTING[:4]})
        new_feats = pd.DataFrame({col: rng.normal(0, 1, 100) for col in ET_FEATURES_NEW[:3]})
        combined = assemble_et_features_all(existing, new_feats, nan_threshold=1.0)
        for col in existing.columns:
            assert col in combined.columns
        for col in new_feats.columns:
            assert col in combined.columns

    def test_drops_high_nan_rows(self):
        """Rows with >20% NaN should be dropped."""
        rng = np.random.default_rng(42)
        n_cols = 10
        n_rows = 100
        existing = pd.DataFrame(rng.normal(0, 1, (n_rows, 5)),
                                 columns=[f"feat_{i}" for i in range(5)])
        new_feats = pd.DataFrame(rng.normal(0, 1, (n_rows, 5)),
                                  columns=[f"new_{i}" for i in range(5)])
        # Make first 10 rows have >20% NaN (3+ out of 10 cols)
        existing.iloc[:10, :4] = np.nan
        combined = assemble_et_features_all(existing, new_feats, nan_threshold=0.20)
        assert len(combined) < n_rows

    def test_preserves_row_count_when_no_nan(self):
        """Row count should be preserved when no NaN values."""
        rng = np.random.default_rng(42)
        existing = pd.DataFrame(rng.normal(0, 1, (100, 4)),
                                 columns=ET_FEATURES_EXISTING[:4])
        new_feats = pd.DataFrame(rng.normal(0, 1, (100, 3)),
                                  columns=ET_FEATURES_NEW[:3])
        combined = assemble_et_features_all(existing, new_feats, nan_threshold=1.0)
        assert len(combined) == 100


class TestDataValidation:

    def test_validate_tr_alignment_passes(self):
        df1 = pd.DataFrame({"a": range(50)})
        df2 = pd.DataFrame({"b": range(50)})
        validate_tr_alignment(df1, df2)  # should not raise

    def test_validate_tr_alignment_raises_on_mismatch(self):
        df1 = pd.DataFrame({"a": range(50)})
        df2 = pd.DataFrame({"b": range(40)})
        with pytest.raises(ValueError, match="TR index mismatch"):
            validate_tr_alignment(df1, df2, names=["df1", "df2"])

    def test_validate_data_quality_warns_on_high_nan(self, caplog):
        import logging
        rng = np.random.default_rng(42)
        df = pd.DataFrame({"good": rng.normal(0, 1, 100),
                           "bad": [np.nan] * 30 + list(rng.normal(0, 1, 70))})
        with caplog.at_level(logging.WARNING, logger="src.dan_prediction"):
            validate_data_quality(df, nan_threshold=0.20)
        assert any("bad" in r.message for r in caplog.records)



# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

# Feature: dorsal-attention-prediction, Property 1: Existing ET features loaded correctly
# Validates: Requirements 1.1, 1.2, 1.3
@given(
    n_rows=st.integers(min_value=50, max_value=200),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_1_load_existing_et_features_correct_columns(n_rows, seed):
    """Property 1: load_existing_et_features returns only ET_FEATURES_EXISTING columns."""
    rng = np.random.default_rng(seed)
    cols = ["blink_count", "blink_frequency", "pupil_mean", "fix_count"]
    df = pd.DataFrame({col: rng.normal(0, 1, n_rows) for col in cols})
    with tempfile.TemporaryDirectory() as tmpdir:
        subj_dir = os.path.join(tmpdir, "subj_p1")
        os.makedirs(subj_dir)
        df.to_csv(os.path.join(subj_dir, "et_bold_aligned.csv"), index=False)
        features = load_existing_et_features("subj_p1", data_root=tmpdir)
    for col in features.columns:
        assert col in ET_FEATURES_EXISTING
    for col in cols:
        assert col in features.columns


# Feature: dorsal-attention-prediction, Property 2: New ET features have correct dimensions
# Validates: Requirements 2.1-2.9
@given(
    n_trs=st.integers(min_value=10, max_value=50),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_2_engineer_new_et_features_correct_dimensions(n_trs, seed):
    """Property 2: engineer_new_et_features returns DataFrame with 9 columns and n_trs rows."""
    rng = np.random.default_rng(seed)
    tr_onsets = pd.Series(np.arange(n_trs) * 1000.0)
    n_samples = n_trs * 10
    samples_df = pd.DataFrame({
        "time": np.linspace(0, n_trs * 1000, n_samples),
        "gx": rng.normal(512, 50, n_samples),
        "gy": rng.normal(384, 50, n_samples),
        "gp": rng.normal(2500, 200, n_samples),
    })
    events_df = pd.DataFrame({
        "type": ["FIXATION"] * 5 + ["SACCADE"] * 3 + ["BLINK"] * 2,
        "start": rng.uniform(0, n_trs * 1000, 10),
        "end": rng.uniform(0, n_trs * 1000, 10),
        "dur": rng.uniform(100, 500, 10),
        "gavx": rng.normal(512, 50, 10),
        "gavy": rng.normal(384, 50, 10),
        "ampl": rng.uniform(0.1, 5.0, 10),
        "angle": rng.uniform(0, 360, 10),
    })
    msgs_df = pd.DataFrame({"time": [], "text": []})
    result = engineer_new_et_features(samples_df, events_df, msgs_df, tr_onsets)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == n_trs
    assert list(result.columns) == ET_FEATURES_NEW


# Feature: dorsal-attention-prediction, Property 3: Feature assembly preserves TR alignment
# Validates: Requirements 2.10
@given(
    n_rows=st.integers(min_value=50, max_value=200),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_3_assemble_et_features_preserves_alignment(n_rows, seed):
    """Property 3: assemble_et_features_all returns DataFrame with columns from both inputs."""
    rng = np.random.default_rng(seed)
    existing = pd.DataFrame({col: rng.normal(0, 1, n_rows) for col in ET_FEATURES_EXISTING[:4]})
    new_feats = pd.DataFrame({col: rng.normal(0, 1, n_rows) for col in ET_FEATURES_NEW[:3]})
    combined = assemble_et_features_all(existing, new_feats, nan_threshold=1.0)
    assert isinstance(combined, pd.DataFrame)
    for col in existing.columns:
        assert col in combined.columns
    for col in new_feats.columns:
        assert col in combined.columns


# Feature: dorsal-attention-prediction, Property 4: Input PCA explains required variance
# Validates: Requirements 3.2
@given(
    n_train=st.integers(min_value=50, max_value=200),
    n_test=st.integers(min_value=10, max_value=50),
    n_features=st.integers(min_value=3, max_value=15),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_4_input_pca_explains_required_variance(n_train, n_test, n_features, seed):
    """Property 4: apply_input_pca selects components explaining >= 95% variance."""
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame(rng.normal(0, 1, (n_train, n_features)))
    X_te = pd.DataFrame(rng.normal(0, 1, (n_test, n_features)))
    _, _, pca, _, n = apply_input_pca(X_tr, X_te, variance_threshold=0.95)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    assert cumvar[-1] >= 0.95


# Feature: dorsal-attention-prediction, Property 5: Input PCA round-trip reconstruction
# Validates: Requirements 3.6
@given(
    n_train=st.integers(min_value=50, max_value=200),
    n_features=st.integers(min_value=3, max_value=10),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_5_input_pca_round_trip(n_train, n_features, seed):
    """Property 5: PCA round-trip reconstruction error < 5% of total variance."""
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame(rng.normal(0, 1, (n_train, n_features)))
    X_te = pd.DataFrame(rng.normal(0, 1, (10, n_features)))
    X_tr_pca, _, pca, scaler, _ = apply_input_pca(X_tr, X_te, variance_threshold=0.95)
    X_reconstructed = pca.inverse_transform(X_tr_pca)
    X_scaled = scaler.transform(X_tr.values)
    total_var = np.var(X_scaled)
    recon_error = np.mean((X_scaled - X_reconstructed) ** 2)
    assert recon_error <= 0.05 * total_var + 1e-6


# Feature: dorsal-attention-prediction, Property 6: DAN activation vector has correct structure
# Validates: Requirements 4.3, 4.4, 4.5
@given(
    n_trs=st.integers(min_value=20, max_value=100),
    n_parcels=st.integers(min_value=5, max_value=30),
    n_dan=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_6_dan_activation_vector_correct_structure(n_trs, n_parcels, n_dan, seed):
    """Property 6: construct_dan_activation_vector returns DataFrame with 2 columns and n_trs rows."""
    n_dan = min(n_dan, n_parcels)
    parcel_ts = make_parcel_ts_df(n_trs=n_trs, n_parcels=n_parcels, seed=seed)
    parcel_meta = make_parcel_meta_df(n_parcels=n_parcels, n_dan=n_dan, seed=seed)
    result = construct_dan_activation_vector(parcel_ts, parcel_meta)
    assert isinstance(result, pd.DataFrame)
    assert "dan_activation_magnitude" in result.columns
    assert "dan_activation_direction" in result.columns
    assert len(result) == n_trs
    assert (result["dan_activation_magnitude"] >= 0).all()


# Feature: dorsal-attention-prediction, Property 7: Network connectivity vector computed for all networks
# Validates: Requirements 5.3, 5.5, 5.7
@given(
    n_trs=st.integers(min_value=30, max_value=100),
    n_parcels=st.integers(min_value=5, max_value=20),
    n_dan=st.integers(min_value=2, max_value=4),
    n_networks=st.integers(min_value=3, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_7_network_connectivity_vector_correct_structure(n_trs, n_parcels, n_dan, n_networks, seed):
    """Property 7: construct_network_connectivity_vector returns DataFrame with 2 columns."""
    n_dan = min(n_dan, n_parcels)
    parcel_ts = make_parcel_ts_df(n_trs=n_trs, n_parcels=n_parcels, seed=seed)
    parcel_meta = make_parcel_meta_df(n_parcels=n_parcels, n_dan=n_dan, seed=seed)
    network_ts = make_network_ts_df(n_trs=n_trs, n_networks=n_networks, seed=seed)
    result = construct_network_connectivity_vector(parcel_ts, parcel_meta, network_ts, window_size=5)
    assert isinstance(result, pd.DataFrame)
    assert "network_connectivity_magnitude" in result.columns
    assert "network_connectivity_direction" in result.columns
    assert len(result) == n_trs


# Feature: dorsal-attention-prediction, Property 8: BOLD rate of change captures temporal dynamics
# Validates: Requirements 6.1, 6.3, 6.6
@given(
    n_trs=st.integers(min_value=20, max_value=100),
    n_parcels=st.integers(min_value=5, max_value=20),
    n_dan=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_8_bold_roc_vector_correct_structure(n_trs, n_parcels, n_dan, seed):
    """Property 8: construct_bold_rate_of_change_vector returns DataFrame with 2 columns."""
    n_dan = min(n_dan, n_parcels)
    parcel_ts = make_parcel_ts_df(n_trs=n_trs, n_parcels=n_parcels, seed=seed)
    parcel_meta = make_parcel_meta_df(n_parcels=n_parcels, n_dan=n_dan, seed=seed)
    result = construct_bold_rate_of_change_vector(parcel_ts, parcel_meta)
    assert isinstance(result, pd.DataFrame)
    assert "bold_roc_magnitude" in result.columns
    assert "bold_roc_direction" in result.columns
    assert len(result) == n_trs
    assert (result["bold_roc_magnitude"] >= 0).all()


# Feature: dorsal-attention-prediction, Property 9: Output PCA explains required variance
# Validates: Requirements 7.3
@given(
    n_train=st.integers(min_value=30, max_value=200),
    n_test=st.integers(min_value=10, max_value=50),
    n_dims=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_9_output_pca_explains_required_variance(n_train, n_test, n_dims, seed):
    """Property 9: apply_output_pca selects components explaining >= 90% variance."""
    rng = np.random.default_rng(seed)
    Y_tr = pd.DataFrame(rng.normal(0, 1, (n_train, n_dims)))
    Y_te = pd.DataFrame(rng.normal(0, 1, (n_test, n_dims)))
    _, _, pca, _ = apply_output_pca(Y_tr, Y_te, variance_threshold=0.90)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    assert cumvar[-1] >= 0.90


# Feature: dorsal-attention-prediction, Property 10: Output PCA round-trip reconstruction
# Validates: Requirements 7.6
@given(
    n_train=st.integers(min_value=30, max_value=200),
    n_dims=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_10_output_pca_round_trip(n_train, n_dims, seed):
    """Property 10: Output PCA round-trip reconstruction error < 10% of total variance."""
    rng = np.random.default_rng(seed)
    Y_tr = pd.DataFrame(rng.normal(0, 1, (n_train, n_dims)))
    Y_te = pd.DataFrame(rng.normal(0, 1, (10, n_dims)))
    Y_tr_pca, _, pca, _ = apply_output_pca(Y_tr, Y_te, variance_threshold=0.90)
    Y_reconstructed = pca.inverse_transform(Y_tr_pca)
    total_var = np.var(Y_tr.values)
    recon_error = np.mean((Y_tr.values - Y_reconstructed) ** 2)
    assert recon_error <= 0.10 * total_var + 1e-6


# Feature: dorsal-attention-prediction, Property 11: CNN sequences have correct shape
# Validates: Requirements 8.1
@given(
    n_samples=st.integers(min_value=20, max_value=200),
    seq_len=st.integers(min_value=3, max_value=20),
    n_in=st.integers(min_value=2, max_value=10),
    n_out=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_11_cnn_sequences_correct_shape(n_samples, seq_len, n_in, n_out, seed):
    """Property 11: create_cnn_sequences returns arrays with correct shapes."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n_samples, n_in)).astype(np.float32)
    Y = rng.normal(0, 1, (n_samples, n_out)).astype(np.float32)
    hrf_lag = 5
    X_seq, Y_tgt = create_cnn_sequences(X, Y, sequence_length=seq_len, hrf_lag=hrf_lag)
    assert X_seq.shape == (n_samples - hrf_lag, seq_len, n_in)
    assert Y_tgt.shape == (n_samples - hrf_lag, n_out)


# Feature: dorsal-attention-prediction, Property 13: Temporal split preserves order
# Validates: Requirements 9.1, 9.3
@given(
    n=st.integers(min_value=10, max_value=500),
    r=st.floats(min_value=0.1, max_value=0.9),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_13_temporal_split_preserves_order(n, r, seed):
    """Property 13: temporal_split produces correct sizes and preserves temporal ordering."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"time": np.arange(n, dtype=float)})
    Y = pd.DataFrame({"val": rng.normal(0, 1, n)})
    X_tr, X_te, Y_tr, Y_te = temporal_split(X, Y, train_ratio=r)
    assert len(X_tr) == int(n * r)
    assert len(X_te) == n - int(n * r)
    assert len(X_tr) + len(X_te) == n
    if len(X_tr) > 0 and len(X_te) > 0:
        assert X_tr["time"].max() < X_te["time"].min()


# Feature: dorsal-attention-prediction, Property 18: Data quality validation detects missing values
# Validates: Requirements 13.1
@given(
    n_rows=st.integers(min_value=50, max_value=200),
    nan_frac=st.floats(min_value=0.21, max_value=0.80),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_18_data_quality_detects_missing(n_rows, nan_frac, seed):
    """Property 18: validate_data_quality logs warning for features with >20% NaN."""
    import logging
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"feat_a": rng.normal(0, 1, n_rows),
                       "feat_b": rng.normal(0, 1, n_rows)})
    n_nan = max(1, int(np.ceil(nan_frac * n_rows)))  # ceil ensures > threshold
    df.iloc[:n_nan, 0] = np.nan

    import io, logging
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    handler.setLevel(logging.WARNING)
    dan_logger = logging.getLogger("src.dan_prediction")
    original_level = dan_logger.level
    original_propagate = dan_logger.propagate
    dan_logger.setLevel(logging.WARNING)
    dan_logger.propagate = False
    dan_logger.addHandler(handler)
    try:
        validate_data_quality(df, nan_threshold=0.20)
        log_output = log_stream.getvalue()
    finally:
        dan_logger.removeHandler(handler)
        dan_logger.setLevel(original_level)
        dan_logger.propagate = original_propagate

    assert "feat_a" in log_output, f"Expected warning about feat_a, got: {log_output!r}"


# Feature: dorsal-attention-prediction, Property 19: Output vectors are TR-aligned
# Validates: Requirements 13.2
@given(
    n_trs=st.integers(min_value=20, max_value=200),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_19_output_vectors_tr_aligned(n_trs, seed):
    """Property 19: All output vectors have the same number of TRs."""
    parcel_ts = make_parcel_ts_df(n_trs=n_trs, n_parcels=10, seed=seed)
    parcel_meta = make_parcel_meta_df(n_parcels=10, n_dan=3, seed=seed)
    network_ts = make_network_ts_df(n_trs=n_trs, n_networks=4, seed=seed)
    dan_act = construct_dan_activation_vector(parcel_ts, parcel_meta)
    net_conn = construct_network_connectivity_vector(parcel_ts, parcel_meta, network_ts, window_size=5)
    bold_roc = construct_bold_rate_of_change_vector(parcel_ts, parcel_meta)
    assert len(dan_act) == n_trs
    assert len(net_conn) == n_trs
    assert len(bold_roc) == n_trs
    validate_tr_alignment(dan_act, net_conn, bold_roc, names=["dan_act", "net_conn", "bold_roc"])


# ---------------------------------------------------------------------------
# CNN tests (require PyTorch)
# ---------------------------------------------------------------------------

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

_skip_no_torch = pytest.mark.skipif(not _TORCH_AVAILABLE, reason="PyTorch not installed")


class TestBuild1DCNN:
    """Tests for build_1d_cnn() and DAN1DCNN class."""

    @_skip_no_torch
    def test_forward_pass_correct_output_shape(self):
        """Forward pass should produce (batch, n_output_components) tensor."""
        import torch
        model = build_1d_cnn(n_input_components=5, n_output_components=3,
                              sequence_length=10, n_filters=16, n_conv_layers=2)
        x = torch.randn(8, 10, 5)  # (batch, seq_len, n_in)
        out = model(x)
        assert out.shape == (8, 3)

    @_skip_no_torch
    def test_configurable_n_conv_layers(self):
        """Model should work with different numbers of conv layers."""
        import torch
        for n_layers in [1, 2, 3]:
            model = build_1d_cnn(n_input_components=4, n_output_components=2,
                                  sequence_length=8, n_conv_layers=n_layers, n_filters=8)
            x = torch.randn(4, 8, 4)
            out = model(x)
            assert out.shape == (4, 2)

    @_skip_no_torch
    def test_dropout_applied_in_training_mode(self):
        """Model in train mode should produce different outputs with dropout."""
        import torch
        model = build_1d_cnn(n_input_components=4, n_output_components=2,
                              sequence_length=8, dropout_rate=0.5)
        model.train()
        x = torch.randn(32, 8, 4)
        out1 = model(x)
        out2 = model(x)
        # With dropout, outputs should differ (with high probability)
        assert not torch.allclose(out1, out2)

    @_skip_no_torch
    def test_eval_mode_deterministic(self):
        """Model in eval mode should produce identical outputs."""
        import torch
        model = build_1d_cnn(n_input_components=4, n_output_components=2,
                              sequence_length=8, dropout_rate=0.5)
        model.eval()
        x = torch.randn(8, 8, 4)
        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)
        assert torch.allclose(out1, out2)


class TestTrainCNN:
    """Tests for train_cnn()."""

    @_skip_no_torch
    def test_returns_history_with_expected_keys(self):
        """train_cnn should return dict with train_loss and val_loss."""
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 4, 2, 5
        X_tr = rng.normal(0, 1, (50, seq_len, n_in)).astype(np.float32)
        Y_tr = rng.normal(0, 1, (50, n_out)).astype(np.float32)
        X_val = rng.normal(0, 1, (10, seq_len, n_in)).astype(np.float32)
        Y_val = rng.normal(0, 1, (10, n_out)).astype(np.float32)

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
        history = train_cnn(model, X_tr, Y_tr, X_val, Y_val,
                            n_epochs=5, batch_size=16, learning_rate=1e-3)

        assert "train_loss" in history
        assert "val_loss" in history
        assert len(history["train_loss"]) > 0
        assert len(history["val_loss"]) > 0

    @_skip_no_torch
    def test_loss_decreases_on_simple_data(self):
        """Training loss should decrease on a simple learnable dataset."""
        import torch
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 3, 1, 5
        # Simple linear relationship: Y = sum(X)
        X_tr = rng.normal(0, 1, (100, seq_len, n_in)).astype(np.float32)
        Y_tr = X_tr.mean(axis=(1, 2), keepdims=False).reshape(-1, 1)
        X_val = rng.normal(0, 1, (20, seq_len, n_in)).astype(np.float32)
        Y_val = X_val.mean(axis=(1, 2), keepdims=False).reshape(-1, 1)

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=16, n_conv_layers=1)
        history = train_cnn(model, X_tr, Y_tr, X_val, Y_val,
                            n_epochs=20, batch_size=32, learning_rate=1e-2)

        # Loss should decrease over training
        assert history["train_loss"][-1] < history["train_loss"][0]

    @_skip_no_torch
    def test_early_stopping_triggers(self):
        """Early stopping should stop training before n_epochs when val loss plateaus."""
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 3, 1, 5
        X_tr = rng.normal(0, 1, (50, seq_len, n_in)).astype(np.float32)
        Y_tr = rng.normal(0, 1, (50, n_out)).astype(np.float32)
        X_val = rng.normal(0, 1, (10, seq_len, n_in)).astype(np.float32)
        Y_val = rng.normal(0, 1, (10, n_out)).astype(np.float32)

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
        history = train_cnn(model, X_tr, Y_tr, X_val, Y_val,
                            n_epochs=200, batch_size=16, patience=5)

        # Should stop well before 200 epochs on random data
        assert len(history["train_loss"]) < 200


class TestEvaluateCNN:
    """Tests for evaluate_cnn()."""

    @_skip_no_torch
    def test_returns_expected_keys(self):
        """evaluate_cnn should return dict with all expected metric keys."""
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 4, 2, 5
        n_test = 30

        X_test_seq = rng.normal(0, 1, (n_test, seq_len, n_in)).astype(np.float32)
        Y_test_pca = rng.normal(0, 1, (n_test, n_out)).astype(np.float32)
        Y_test_orig = rng.normal(0, 1, (n_test, 6))

        # Fit a dummy output PCA
        pca = PCA(n_components=n_out).fit(rng.normal(0, 1, (100, 6)))

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
        metrics = evaluate_cnn(model, X_test_seq, Y_test_pca, pca, Y_test_orig)

        assert "mse_per_component" in metrics
        assert "r_per_component" in metrics
        assert "r2_per_component" in metrics
        assert "mae_original_space" in metrics
        assert "y_pred_pca" in metrics
        assert "y_true_pca" in metrics
        assert "y_pred_reconstructed" in metrics

    @_skip_no_torch
    def test_predictions_shape_matches_test_split(self):
        """Predictions should have same length as test split."""
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 4, 2, 5
        n_test = 25

        X_test_seq = rng.normal(0, 1, (n_test, seq_len, n_in)).astype(np.float32)
        Y_test_pca = rng.normal(0, 1, (n_test, n_out)).astype(np.float32)
        Y_test_orig = rng.normal(0, 1, (n_test, 6))
        pca = PCA(n_components=n_out).fit(rng.normal(0, 1, (100, 6)))

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
        metrics = evaluate_cnn(model, X_test_seq, Y_test_pca, pca, Y_test_orig)

        assert metrics["y_pred_pca"].shape == (n_test, n_out)
        assert metrics["y_true_pca"].shape == (n_test, n_out)
        assert len(metrics["mse_per_component"]) == n_out

    @_skip_no_torch
    def test_mae_non_negative(self):
        """MAE should always be >= 0."""
        from sklearn.decomposition import PCA
        rng = np.random.default_rng(42)
        n_in, n_out, seq_len = 4, 2, 5
        n_test = 20

        X_test_seq = rng.normal(0, 1, (n_test, seq_len, n_in)).astype(np.float32)
        Y_test_pca = rng.normal(0, 1, (n_test, n_out)).astype(np.float32)
        Y_test_orig = rng.normal(0, 1, (n_test, 6))
        pca = PCA(n_components=n_out).fit(rng.normal(0, 1, (100, 6)))

        model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
        metrics = evaluate_cnn(model, X_test_seq, Y_test_pca, pca, Y_test_orig)

        assert metrics["mae_original_space"] >= 0


class TestSaveModelWeights:
    """Tests for save_model_weights()."""

    @_skip_no_torch
    def test_creates_pt_file(self, tmp_path):
        """save_model_weights should create a .pt file."""
        model = build_1d_cnn(n_input_components=4, n_output_components=2,
                              sequence_length=5, n_filters=8)
        save_path = save_model_weights(model, "sub01", tmp_path)
        assert save_path.exists()
        assert save_path.suffix == ".pt"
        assert "sub01" in save_path.name

    @_skip_no_torch
    def test_model_can_be_loaded_back(self, tmp_path):
        """Saved model weights should be loadable and produce same output."""
        import torch
        model = build_1d_cnn(n_input_components=4, n_output_components=2,
                              sequence_length=5, n_filters=8)
        save_path = save_model_weights(model, "sub01", tmp_path)

        # Load back
        model2 = build_1d_cnn(n_input_components=4, n_output_components=2,
                               sequence_length=5, n_filters=8)
        model2.load_state_dict(torch.load(save_path, weights_only=True))

        # Both models should produce identical output
        model.eval()
        model2.eval()
        x = torch.randn(4, 5, 4)
        with torch.no_grad():
            out1 = model(x)
            out2 = model2(x)
        assert torch.allclose(out1, out2)

    @_skip_no_torch
    def test_creates_out_dir_if_absent(self, tmp_path):
        """save_model_weights should create out_dir if it doesn't exist."""
        model = build_1d_cnn(n_input_components=4, n_output_components=2,
                              sequence_length=5, n_filters=8)
        new_dir = tmp_path / "nested" / "results"
        save_model_weights(model, "sub01", new_dir)
        assert (new_dir / "sub01_dan_cnn_model.pt").exists()


class TestRunSubject:
    """Tests for run_subject() orchestrator."""

    @_skip_no_torch
    @_skip_no_fixture
    def test_run_subject_returns_subject_result(self, tmp_path):
        """run_subject should return a SubjectResult with all fields populated."""
        result = run_subject(
            "100610",
            data_root="data/fMRI",
            results_dir=tmp_path,
            n_epochs=3,
            batch_size=16,
            sequence_length=5,
            skip_new_features=True,
        )
        assert isinstance(result, SubjectResult)
        assert result.subject_id == "100610"
        assert result.cnn_model is not None
        assert result.input_pca_model is not None
        assert result.output_pca_model is not None
        assert result.n_input_components > 0
        assert result.n_output_components > 0
        assert "mae_original_space" in result.metrics
        assert "train_loss" in result.training_history
        assert len(result.y_pred_pca) > 0
        assert len(result.y_true_pca) > 0

    @_skip_no_torch
    @_skip_no_fixture
    def test_run_subject_creates_output_files(self, tmp_path):
        """run_subject should create PNG and .pt files in results_dir."""
        run_subject(
            "100610",
            data_root="data/fMRI",
            results_dir=tmp_path,
            n_epochs=2,
            batch_size=16,
            sequence_length=5,
            skip_new_features=True,
        )
        # Check output files exist
        assert (tmp_path / "100610_input_pca_loadings.png").exists()
        assert (tmp_path / "100610_output_pca_loadings.png").exists()
        assert (tmp_path / "100610_dan_cnn_prediction.png").exists()
        assert (tmp_path / "100610_dan_cnn_model.pt").exists()


class TestRunAll:
    """Tests for run_all() orchestrator."""

    @_skip_no_torch
    @_skip_no_fixture
    def test_run_all_returns_dataframe(self, tmp_path):
        """run_all should return a DataFrame with one row per valid subject."""
        summary = run_all(
            ["100610"],
            data_root="data/fMRI",
            results_dir=tmp_path,
            n_epochs=2,
            batch_size=16,
            sequence_length=5,
            skip_new_features=True,
        )
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 1
        assert "subject_id" in summary.columns
        assert summary["subject_id"].iloc[0] == "100610"

    @_skip_no_torch
    @_skip_no_fixture
    def test_run_all_saves_summary_csv(self, tmp_path):
        """run_all should save dan_cnn_prediction_summary.csv."""
        run_all(
            ["100610"],
            data_root="data/fMRI",
            results_dir=tmp_path,
            n_epochs=2,
            batch_size=16,
            sequence_length=5,
            skip_new_features=True,
        )
        assert (tmp_path / "dan_cnn_prediction_summary.csv").exists()

    @_skip_no_torch
    @_skip_no_fixture
    def test_run_all_skips_failed_subjects(self, tmp_path):
        """run_all should skip invalid subjects and continue."""
        summary = run_all(
            ["100610", "nonexistent_subject_xyz"],
            data_root="data/fMRI",
            results_dir=tmp_path,
            n_epochs=2,
            batch_size=16,
            sequence_length=5,
            skip_new_features=True,
        )
        # Only valid subject should appear
        assert len(summary) == 1
        assert summary["subject_id"].iloc[0] == "100610"

    @_skip_no_torch
    def test_run_all_empty_on_all_failures(self, tmp_path):
        """run_all should return empty DataFrame when all subjects fail."""
        summary = run_all(
            ["nonexistent_1", "nonexistent_2"],
            data_root="data/fMRI",
            results_dir=tmp_path,
        )
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 0


# ---------------------------------------------------------------------------
# Property-Based Tests (CNN-related, require PyTorch)
# ---------------------------------------------------------------------------

# Feature: dorsal-attention-prediction, Property 12: CNN output shape matches target
# Validates: Requirements 8.2
@_skip_no_torch
@given(
    batch_size=st.integers(min_value=1, max_value=16),
    seq_len=st.integers(min_value=3, max_value=15),
    n_in=st.integers(min_value=2, max_value=8),
    n_out=st.integers(min_value=1, max_value=4),
    n_filters=st.integers(min_value=4, max_value=32),
    n_layers=st.integers(min_value=1, max_value=3),
)
@settings(max_examples=50)
def test_property_12_cnn_output_shape_matches_target(batch_size, seq_len, n_in, n_out, n_filters, n_layers):
    """Property 12: CNN output shape is always (batch_size, n_output_components)."""
    import torch
    model = build_1d_cnn(n_in, n_out, seq_len, n_filters=n_filters, n_conv_layers=n_layers)
    model.eval()
    x = torch.randn(batch_size, seq_len, n_in)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (batch_size, n_out), (
        f"Expected ({batch_size}, {n_out}), got {out.shape}"
    )


# Feature: dorsal-attention-prediction, Property 14: Evaluation metrics are valid
# Validates: Requirements 10.3, 10.4, 10.5
@_skip_no_torch
@given(
    n_test=st.integers(min_value=10, max_value=50),
    n_out=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=50)
def test_property_14_evaluation_metrics_are_valid(n_test, n_out, seed):
    """Property 14: evaluate_cnn returns r ∈ [-1,1], mae >= 0, r2 finite."""
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    n_in, seq_len = 4, 5

    X_test_seq = rng.normal(0, 1, (n_test, seq_len, n_in)).astype(np.float32)
    Y_test_pca = rng.normal(0, 1, (n_test, n_out)).astype(np.float32)
    Y_test_orig = rng.normal(0, 1, (n_test, 6))
    pca = PCA(n_components=n_out).fit(rng.normal(0, 1, (100, 6)))

    model = build_1d_cnn(n_in, n_out, seq_len, n_filters=8, n_conv_layers=1)
    metrics = evaluate_cnn(model, X_test_seq, Y_test_pca, pca, Y_test_orig)

    # r ∈ [-1, 1] or NaN
    for r in metrics["r_per_component"]:
        assert np.isnan(r) or (-1.0 <= r <= 1.0), f"r={r} out of range"

    # mae >= 0
    assert metrics["mae_original_space"] >= 0

    # r2 is finite
    for r2 in metrics["r2_per_component"]:
        assert np.isfinite(r2), f"r2={r2} is not finite"


# Feature: dorsal-attention-prediction, Property 15: PCA loadings have correct dimensions
# Validates: Requirements 11.1, 11.2
@given(
    n_features=st.integers(min_value=3, max_value=20),
    n_components=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=100, deadline=None)
def test_property_15_pca_loadings_correct_dimensions(n_features, n_components, seed):
    """Property 15: PCA loadings matrix has shape (n_features, n_components)."""
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)
    n_components = min(n_components, n_features)
    X = rng.normal(0, 1, (max(n_components + 1, 20), n_features))
    pca = PCA(n_components=n_components).fit(X)

    # loadings = components_.T has shape (n_features, n_components)
    loadings = pca.components_.T
    assert loadings.shape == (n_features, n_components), (
        f"Expected ({n_features}, {n_components}), got {loadings.shape}"
    )


# Feature: dorsal-attention-prediction, Property 16: Multi-subject run produces one row per valid subject
# Validates: Requirements 12.2
@_skip_no_torch
@given(
    n_valid=st.integers(min_value=1, max_value=2),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=5, suppress_health_check=[])
def test_property_16_run_all_one_row_per_valid_subject(n_valid, seed):
    """Property 16: run_all returns one row per successfully processed subject."""
    from unittest.mock import patch
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)

    subject_ids = [f"subj_{i:03d}" for i in range(n_valid)]

    def mock_run_subject(subject_id, **kwargs):
        n_out = 2
        pca_out = PCA(n_components=n_out).fit(rng.normal(0, 1, (50, 6)))
        model = build_1d_cnn(3, n_out, 5, n_filters=8, n_conv_layers=1)
        return SubjectResult(
            subject_id=subject_id,
            cnn_model=model,
            input_pca_model=PCA(n_components=3).fit(rng.normal(0, 1, (50, 10))),
            output_pca_model=pca_out,
            input_scaler=None,
            n_input_components=3,
            n_output_components=n_out,
            sequence_length=5,
            metrics={
                "mse_per_component": np.array([0.1, 0.2]),
                "r_per_component": np.array([0.5, 0.3]),
                "r2_per_component": np.array([0.25, 0.09]),
                "mae_original_space": 0.5,
            },
            training_history={"train_loss": [1.0, 0.5], "val_loss": [1.1, 0.6]},
            y_pred_pca=rng.normal(0, 1, (20, n_out)).astype(np.float32),
            y_true_pca=rng.normal(0, 1, (20, n_out)).astype(np.float32),
            y_pred_reconstructed=rng.normal(0, 1, (20, 6)),
            y_true_original=rng.normal(0, 1, (20, 6)),
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("src.dan_prediction.run_subject", side_effect=mock_run_subject):
            summary = run_all(subject_ids, results_dir=tmpdir)

    assert len(summary) == n_valid
    assert set(summary["subject_id"].tolist()) == set(subject_ids)


# Feature: dorsal-attention-prediction, Property 17: Failed subjects do not halt the pipeline
# Validates: Requirements 12.4
@_skip_no_torch
@given(
    n_valid=st.integers(min_value=1, max_value=3),
    n_invalid=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=5)
def test_property_17_failed_subjects_do_not_halt_pipeline(n_valid, n_invalid, seed):
    """Property 17: run_all continues processing valid subjects despite failures."""
    from unittest.mock import patch
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(seed)

    valid_ids = [f"valid_{i:03d}" for i in range(n_valid)]
    invalid_ids = [f"invalid_{i:03d}" for i in range(n_invalid)]
    all_ids = valid_ids + invalid_ids

    def mock_run_subject(subject_id, **kwargs):
        if subject_id in valid_ids:
            n_out = 2
            model = build_1d_cnn(3, n_out, 5, n_filters=8, n_conv_layers=1)
            return SubjectResult(
                subject_id=subject_id,
                cnn_model=model,
                input_pca_model=PCA(n_components=3).fit(rng.normal(0, 1, (50, 10))),
                output_pca_model=PCA(n_components=n_out).fit(rng.normal(0, 1, (50, 6))),
                input_scaler=None,
                n_input_components=3,
                n_output_components=n_out,
                sequence_length=5,
                metrics={
                    "mse_per_component": np.array([0.1, 0.2]),
                    "r_per_component": np.array([0.5, 0.3]),
                    "r2_per_component": np.array([0.25, 0.09]),
                    "mae_original_space": 0.5,
                },
                training_history={"train_loss": [1.0], "val_loss": [1.1]},
                y_pred_pca=rng.normal(0, 1, (10, n_out)).astype(np.float32),
                y_true_pca=rng.normal(0, 1, (10, n_out)).astype(np.float32),
                y_pred_reconstructed=rng.normal(0, 1, (10, 6)),
                y_true_original=rng.normal(0, 1, (10, 6)),
            )
        raise FileNotFoundError(f"Simulated failure for {subject_id}")

    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("src.dan_prediction.run_subject", side_effect=mock_run_subject):
            summary = run_all(all_ids, results_dir=tmpdir)

    # Only valid subjects should appear
    assert len(summary) == n_valid
    for vid in valid_ids:
        assert vid in summary["subject_id"].tolist()
    for iid in invalid_ids:
        assert iid not in summary["subject_id"].tolist()
