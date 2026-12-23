import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import yaml
from scipy.io import savemat

from ctf4science.data_module import (
    _forecast_windows,
    _load_mat_file,
    _load_npy_file,
    _load_npz_file,
    _load_test_data,
    _window_starts,
    get_applicable_plots,
    get_config,
    get_metadata,
    get_prediction_timesteps,
    get_training_timesteps,
    get_validation_prediction_timesteps,
    get_validation_training_timesteps,
    get_window_params,
    is_lower_is_better,
    is_windowed_pair,
    load_building_ids,
    load_dataset,
    load_forecast_windows,
    load_tuning_subset,
    load_validation_dataset,
    load_validation_forecast_windows,
    parse_pair_ids,
)


def _savemat_no_meta(path, mdict):
    """Save .mat dict without __header__/__version__/__globals__ to avoid MatWriteWarning."""
    data_only = {k: v for k, v in mdict.items() if not (k.startswith("__") and k.endswith("__"))}
    savemat(path, data_only)


class TestDataModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Called once before running all unit tests
        """

        # Create a temporary directory for testing
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.top_dir = Path(cls.temp_dir.name)

        # Mock the top_dir used in data_module
        cls.patcher = patch("ctf4science.data_module.top_dir", cls.top_dir)
        cls.patcher.start()

        # Parameters
        cls.delta_t = 0.025
        cls.train_start_idx = 0
        cls.train_len = 100
        cls.train_end_idx = cls.train_len - 1
        cls.test_start_idx = cls.train_end_idx + 1
        cls.test_len = 100
        cls.test_end_idx = cls.test_start_idx + cls.test_len - 1
        cls.init_start_idx = cls.train_end_idx + 1
        cls.init_len = 20
        cls.init_end_idx = cls.init_start_idx + cls.init_len - 1

        # Sample dataset configurations
        cls.dataset_config_0 = {
            "type": "spatio-temporal",
            "evaluation_params": {"k_short": 2, "k_long": 4, "modes": 10},
            "pairs": [
                {"id": 1, "train": ["X1train.mat"], "test": "X1test.mat", "metrics": ["short_time", "long_time"]},
                {
                    "id": 2,
                    "train": ["X1train.mat", "X2train.mat", "X3train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X5train.mat",
                    "metrics": ["short_time", "long_time"],
                },
            ],
            "metadata": {
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
                "matrix_shapes": {"X1test.mat": [cls.test_len, 1], "X1train.mat": [cls.train_len, 1]},
                "matrix_start_index": {"X1test.mat": cls.test_start_idx, "X1train.mat": cls.train_start_idx},
            },
            "evaluations": {"long_time": "spectral_L2_error"},
            "visualizations": ["psd"],
        }

        cls.dataset_config_1 = {
            "pairs": {},
        }

        # Tries to load bad matrices
        cls.dataset_config_2 = {
            "type": "spatio-temporal",
            "evaluation_params": {"k_short": 2, "k_long": 4, "modes": 10},
            "pairs": [
                {  # bad train matrix
                    "id": 1,
                    "train": ["X4train.mat"],
                    "test": "X1test.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # bad test matrix
                    "id": 2,
                    "train": ["X1train.mat"],
                    "test": "X2test.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # bad initialization matrix
                    "id": 3,
                    "train": ["X1train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X4train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # bad all matrices (train don't exist)
                    "id": 4,
                    "train": ["X999train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X5train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # bad all matrices (test doesn't exist)
                    "id": 5,
                    "train": ["X1train.mat"],
                    "test": "X999test.mat",
                    "initialization": "X5train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # bad all matrices (init doesn't exist)
                    "id": 6,
                    "train": ["X1train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X999train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {  # test not even defined
                    "id": 7
                },
            ],
            "metadata": {"delta_t": cls.delta_t, "spatial_dimension": 1},
            "evaluations": {"long_time": "spectral_L2_error"},
            "visualizations": ["psd"],
        }

        # Bad config files for testing get_prediction_timesteps, get_training_timesteps
        cls.dataset_config_3 = {
            "pairs": [
                {  # no test matrix
                    "id": 1,
                },
                {  # yes test matrix
                    "id": 2,
                    "test": "X1test.mat",
                    "train": ["X1train.mat"],
                },
            ],
            "metadata": {  # no 'matrix_shapes' or 'matrix_start_index
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }

        cls.dataset_config_4 = {
            "pairs": [
                {  # no test matrix
                    "id": 1,
                },
                {  # yes test matrix
                    "id": 2,
                    "test": "X1test.mat",
                    "train": ["X1train.mat"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' no 'matrix_start_index (without test matrix)
                "matrix_shapes": {},
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }

        cls.dataset_config_5 = {
            "pairs": [
                {  # no test matrix
                    "id": 1,
                },
                {  # yes test matrix
                    "id": 2,
                    "test": "X1test.mat",
                    "train": ["X1train.mat"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' yes 'matrix_start_index (without test matrix)
                "matrix_shapes": {},
                "matrix_start_index": {},
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }

        cls.dataset_config_6 = {
            "pairs": [
                {  # no test matrix
                    "id": 1,
                },
                {  # yes test matrix
                    "id": 2,
                    "test": "X1test.mat",
                    "train": ["X1train.mat"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' yes 'matrix_start_index (with test matrix, wihout value in matrix_start_index)
                "matrix_shapes": {"X1test.mat": [cls.test_len, 1], "X1train.mat": [cls.train_len, 1]},
                "matrix_start_index": {},
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }

        cls.dataset_config_7 = {
            "pairs": [
                {  # no test matrix
                    "id": 1,
                },
                {  # yes test matrix
                    "id": 2,
                    "test": "X1test.mat",
                    "train": ["X1train.mat"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' yes 'matrix_start_index (with test matrix, wihout value in matrix_start_index)
                "matrix_shapes": {"X1test.mat": [cls.test_len, 1], "X1train.mat": [cls.train_len, 1]},
                "matrix_start_index": {"X1test.mat": cls.test_start_idx, "X1train.mat": cls.train_start_idx},
                "spatial_dimension": 1,
            },
        }

        # For testing load_validation-dataset
        cls.dataset_config_8 = {
            "pairs": [
                {
                    "id": 1,
                    "train": ["X1train.mat"],
                    "test": "X1test.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {
                    "id": 2,
                    "train": ["X1train.mat"],
                    "test": "X2test.mat",
                    "metrics": ["reconstruction"],
                },
                {
                    "id": 8,
                    "train": ["X1train.mat", "X2train.mat", "X3train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X5train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {
                    "id": 9,
                    "train": ["X1train.mat", "X2train.mat", "X3train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X6train.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {
                    "id": 999,
                    "train": ["X1train.mat", "X2train.mat", "X3train.mat"],
                    "test": "X1test.mat",
                    "initialization": "X6train.mat",
                    "metrics": ["short_time", "long_time"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' yes 'matrix_start_index (with test matrix, wihout value in matrix_start_index)
                "matrix_shapes": {
                    "X1test.mat": [cls.test_len, 1],
                    "X1train.mat": [cls.train_len, 1],
                    "X2train.mat": [cls.train_len, 1],
                    "X3train.mat": [cls.train_len, 1],
                    "X5train.mat": [cls.init_len, 1],
                    "X6train.mat": [cls.init_len, 1],
                },
                "matrix_start_index": {
                    "X1test.mat": cls.test_start_idx,
                    "X1train.mat": cls.train_start_idx,
                    "X2train.mat": cls.train_start_idx + cls.train_len,
                    "X3train.mat": cls.train_start_idx + 2 * cls.train_len + cls.test_len,
                    "X5train.mat": cls.train_start_idx + cls.train_len * 2,
                    "X6train.mat": cls.train_start_idx + cls.train_len * 3 + cls.test_len,
                },
                "spatial_dimension": 1,
                "delta_t": cls.delta_t,
            },
        }

        # For testing load_dataset when no training matrices or init data
        cls.dataset_config_9 = {
            "pairs": [
                {
                    "id": 1,
                    "test": "X1test.mat",
                    "metrics": ["short_time", "long_time"],
                },
                {
                    "id": 9,
                    "test": "X1test.mat",
                    "train": ["X1train.mat", "X2train.mat", "X3train.mat"],
                    "metrics": ["short_time", "long_time"],
                },
            ],
            "metadata": {  # yes 'matrix_shapes' yes 'matrix_start_index (with test matrix, wihout value in matrix_start_index)
                "matrix_shapes": {
                    "X1test.mat": [cls.test_len, 1],
                    "X1train.mat": [cls.train_len, 1],
                    "X2train.mat": [cls.train_len, 1],
                    "X3train.mat": [cls.train_len, 1],
                },
                "matrix_start_index": {
                    "X1test.mat": cls.test_start_idx,
                    "X1train.mat": cls.train_start_idx,
                    "X2train.mat": cls.train_start_idx + cls.train_len,
                    "X3train.mat": cls.train_start_idx + 2 * cls.train_len,
                },
                "spatial_dimension": 1,
                "delta_t": cls.delta_t,
            },
        }

        # Sample training and testing data
        cls.mock_train_data_1 = np.arange(cls.train_start_idx, cls.train_end_idx + 1).reshape(-1, 1)
        cls.mock_train_data_2 = np.arange(cls.train_start_idx, cls.train_end_idx + 1).reshape(-1, 1) * 0.5
        cls.mock_train_data_3 = np.arange(cls.train_start_idx, cls.train_end_idx + 1).reshape(-1, 1) * 0.25
        cls.mock_test_data = np.arange(cls.test_start_idx, cls.test_end_idx + 1).reshape(-1, 1)
        cls.mock_init_data_1 = np.arange(cls.init_start_idx, cls.init_end_idx + 1).reshape(-1, 1)
        cls.mock_init_data_2 = np.arange(cls.init_start_idx, cls.init_end_idx + 1).reshape(-1, 1) * 0.5

        # Create mock .mat file structures
        cls.mock_train_mat_1 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytrain": cls.mock_train_data_1,
        }  # X1train.mat
        cls.mock_train_mat_2 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytrain": cls.mock_train_data_2,
        }  # X2train.mat
        cls.mock_train_mat_3 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytrain": cls.mock_train_data_3,
        }  # X3train.mat
        cls.mock_train_mat_4 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
        }  # X4train.mat (bad matrix)
        cls.mock_init_mat_1 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytrain": cls.mock_init_data_1,
        }  # X5train.mat
        cls.mock_init_mat_2 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytrain": cls.mock_init_data_2,
        }  # X6train.mat
        cls.mock_test_mat_1 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
            "ytest": cls.mock_test_data,
        }  # X1test.mat
        cls.mock_test_mat_2 = {
            "__header__": b"header",
            "__version__": "1.0",
            "__globals__": None,
        }  # X2test.mat (bad matrix)

        # Write to files in expected directory structure
        for i, yaml_content in enumerate(
            [
                cls.dataset_config_0,
                cls.dataset_config_1,
                cls.dataset_config_2,
                cls.dataset_config_3,
                cls.dataset_config_4,
                cls.dataset_config_5,
                cls.dataset_config_6,
                cls.dataset_config_7,
                cls.dataset_config_8,
                cls.dataset_config_9,
            ]
        ):
            # Create directories
            (cls.top_dir / "data" / f"dataset_{i}" / "test").mkdir(parents=True, exist_ok=True)
            (cls.top_dir / "data" / f"dataset_{i}" / "train").mkdir(parents=True, exist_ok=True)
            # Write YAML dataset config files
            with open(cls.top_dir / "data" / f"dataset_{i}" / f"dataset_{i}.yaml", "w") as f:
                yaml.dump(yaml_content, f)
            # Write .mat files (exclude __header__/__version__/__globals__ to avoid MatWriteWarning)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X1train.mat", cls.mock_train_mat_1)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X2train.mat", cls.mock_train_mat_2)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X3train.mat", cls.mock_train_mat_3)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X4train.mat", cls.mock_train_mat_4)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X5train.mat", cls.mock_init_mat_1)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "train" / "X6train.mat", cls.mock_init_mat_2)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "test" / "X1test.mat", cls.mock_test_mat_1)
            _savemat_no_meta(cls.top_dir / "data" / f"dataset_{i}" / "test" / "X2test.mat", cls.mock_test_mat_2)

        # Dataset with .npy files only (for _load_npy_file tests)
        cls.dataset_config_npy = {
            "pairs": [
                {
                    "id": 1,
                    "test": "X1test.npy",
                    "train": ["X1train.npy"],
                },
            ],
            "metadata": {  # no 'matrix_shapes' or 'matrix_start_index
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }
        (cls.top_dir / "data" / "dataset_npy" / "train").mkdir(parents=True, exist_ok=True)
        (cls.top_dir / "data" / "dataset_npy" / "test").mkdir(parents=True, exist_ok=True)
        with open(cls.top_dir / "data" / "dataset_npy" / "dataset_npy.yaml", "w") as f:
            yaml.dump(cls.dataset_config_npy, f)
        np.save(cls.top_dir / "data" / "dataset_npy" / "train" / "X1train.npy", cls.mock_train_data_1)
        np.save(cls.top_dir / "data" / "dataset_npy" / "test" / "X1test.npy", cls.mock_test_data)

        # Dataset with .npz files only (for _load_npz_file tests)
        cls.dataset_config_npz = {
            "pairs": [
                {
                    "id": 1,
                    "test": "X1test.npz",
                    "train": ["X1train.npz"],
                },
            ],
            "metadata": {  # no 'matrix_shapes' or 'matrix_start_index
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }
        (cls.top_dir / "data" / "dataset_npz" / "train").mkdir(parents=True, exist_ok=True)
        (cls.top_dir / "data" / "dataset_npz" / "test").mkdir(parents=True, exist_ok=True)
        with open(cls.top_dir / "data" / "dataset_npz" / "dataset_npz.yaml", "w") as f:
            yaml.dump(cls.dataset_config_npz, f)
        np.savez(
            cls.top_dir / "data" / "dataset_npz" / "test" / "X1train.npz",
            ytrain=cls.mock_train_data_1,
        )
        np.savez(
            cls.top_dir / "data" / "dataset_npz" / "test" / "X1test.npz",
            ytest=cls.mock_test_data,
        )
        np.savez(
            cls.top_dir / "data" / "dataset_npz" / "test" / "bad.npz",
            a=cls.mock_test_data,
            b=cls.mock_train_data_1,
        )

        # Dataset with .zzz files only (for _load_data_file tests)
        cls.dataset_config_zzz = {
            "pairs": [
                {
                    "id": 1,
                    "test": "X1test.zzz",
                    "train": ["X1train.zzz"],
                },
            ],
            "metadata": {  # no 'matrix_shapes' or 'matrix_start_index
                "delta_t": cls.delta_t,
                "spatial_dimension": 1,
            },
        }
        (cls.top_dir / "data" / "dataset_zzz" / "train").mkdir(parents=True, exist_ok=True)
        (cls.top_dir / "data" / "dataset_zzz" / "test").mkdir(parents=True, exist_ok=True)
        with open(cls.top_dir / "data" / "dataset_zzz" / "dataset_zzz.yaml", "w") as f:
            yaml.dump(cls.dataset_config_zzz, f)

    @classmethod
    def tearDownClass(cls):
        """
        Called once after running all unit tests
        """
        cls.temp_dir.cleanup()
        cls.patcher.stop()

    def setUp(self):
        """
        Called once before each unit test
        """

    def tearDown(self):
        """
        Called once after each unit test
        """

    def test_missing_dataset_name(self):
        """
        Test that ValueError is raised when dataset name is missing
        """
        with self.assertRaises(ValueError) as context:
            parse_pair_ids({})
        self.assertIn("Dataset name must be specified in dataset_config", str(context.exception))

    def test_missing_config_file(self):
        """
        Test that FileNotFoundError is raised when config file doesn't exist
        """
        with self.assertRaises(FileNotFoundError) as context:
            get_config("dataset_999")
        self.assertIn("Dataset configuration file not found", str(context.exception))

    def test_no_pairs(self):
        """
        Test that ValueError is raised when config file exists but has no pairs defined
        """
        with self.assertRaises(ValueError) as context:
            parse_pair_ids({"name": "dataset_1"})
        self.assertIn("No pairs defined in dataset configuration", str(context.exception))

    def test_no_requested_pair_id_int(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is an int)
        """
        run_config = {"name": "dataset_0", "pair_id": 999}
        with self.assertRaises(ValueError) as context:
            parse_pair_ids(run_config)
        self.assertIn("Requested pair_id 999 not in dataset_0 dataset", str(context.exception))

    def test_no_requested_pair_id_range(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is a range of integers)
        """
        run_config = {"name": "dataset_0", "pair_id": "1-3"}
        with self.assertRaises(ValueError) as context:
            parse_pair_ids(run_config)
        self.assertIn("Requested pair_ids [3] not in dataset_0 dataset", str(context.exception))

    def test_invalid_pair_id_range(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is an invalid range)
        """
        run_config = {"name": "dataset_0", "pair_id": "a-b"}
        with self.assertRaises(ValueError) as context:
            parse_pair_ids(run_config)
        self.assertIn("Invalid range format in pair_id: a-b", str(context.exception))

    def test_invalid_pair_id_list(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is a list with an invalid pair_id)
        """
        run_config = {"name": "dataset_0", "pair_id": [1, 2, 999]}
        with self.assertRaises(ValueError) as context:
            parse_pair_ids(run_config)
        self.assertIn("Requested pair_ids [999] not in dataset_0 dataset", str(context.exception))

    def test_invalid_pair_id_configuration(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is just nonsense)
        """
        run_config = {"name": "dataset_0", "pair_id": "beans"}
        with self.assertRaises(ValueError) as context:
            parse_pair_ids(run_config)
        self.assertIn("Invalid pair_id configuration: beans", str(context.exception))

    def test_valid_pair_id_constant(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is an invalid range)
        """
        run_config = {"name": "dataset_0", "pair_id": 1}
        self.assertListEqual([1], parse_pair_ids(run_config))

    def test_valid_pair_id_range(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is an invalid range)
        """
        run_config = {"name": "dataset_0", "pair_id": "1-2"}
        self.assertListEqual([1, 2], parse_pair_ids(run_config))

    def test_valid_pair_id_list(self):
        """
        Test that ValueError is raised when config file exists, it has pairs, but the specific pair does not exist (case where pair_id is a list with an invalid pair_id)
        """
        run_config = {"name": "dataset_0", "pair_id": [1, 2]}
        self.assertListEqual([1, 2], parse_pair_ids(run_config))

    def test_valid_pair_id_all(self):
        """
        Test that all pair_ids are returned when pair_id is "all"
        """
        run_config = {"name": "dataset_0", "pair_id": "all"}
        self.assertListEqual([1, 2], parse_pair_ids(run_config))

    def test_load_mat_file_fail(self):
        """
        Fail on loading a matrix because it doesn't have a main variable
        """
        file_path = self.top_dir / "data" / "dataset_0" / "train" / "X4train.mat"
        with self.assertRaises(ValueError) as context:
            _load_mat_file(file_path)
        self.assertIn("Expected one main variable in", str(context.exception))

    def test_load_npy_file_success(self):
        """
        Successfully load a .npy file
        """
        file_path = self.top_dir / "data" / "dataset_npy" / "train" / "X1train.npy"
        result = _load_npy_file(file_path)
        np.testing.assert_array_equal(result, self.mock_train_data_1)

    def test_load_npy_file_fail_file_not_found(self):
        """
        Fail on loading a .npy file because it does not exist
        """
        file_path = self.top_dir / "data" / "dataset_npy" / "train" / "nonexistent.npy"
        with self.assertRaises(FileNotFoundError) as context:
            _load_npy_file(file_path)
        self.assertIn("Dataset file not found", str(context.exception))

    def test_load_npz_file_success(self):
        """
        Successfully load a .npz file with a single main variable
        """
        file_path = self.top_dir / "data" / "dataset_npz" / "test" / "X1test.npz"
        result = _load_npz_file(file_path)
        np.testing.assert_array_equal(result, self.mock_test_data)

    def test_load_npz_file_fail_file_not_found(self):
        """
        Fail on loading a .npz file because it does not exist
        """
        file_path = self.top_dir / "data" / "dataset_npz" / "test" / "nonexistent.npz"
        with self.assertRaises(FileNotFoundError) as context:
            _load_npz_file(file_path)
        self.assertIn("Dataset file not found", str(context.exception))

    def test_load_npz_file_fail_no_single_variable(self):
        """
        Fail on loading a .npz file because it does not contain exactly one main variable
        """
        file_path = self.top_dir / "data" / "dataset_npz" / "test" / "bad.npz"
        with self.assertRaises(ValueError) as context:
            _load_npz_file(file_path)
        self.assertIn("Expected one main variable in", str(context.exception))

    def test_load_test_data_mat_success(self):
        """
        Successfully load test data for a valid dataset and pair ID
        """
        test_data = _load_test_data("dataset_0", 1)
        np.testing.assert_array_equal(test_data, self.mock_test_data)

    def test_load_test_data_mat_success_T(self):
        """
        Successfully load test data for a valid dataset and pair ID and transpose the data
        """
        test_data = _load_test_data("dataset_0", 1, transpose=True)
        np.testing.assert_array_equal(test_data.T, self.mock_test_data)

    def test_load_test_data_npy_success(self):
        """
        Successfully load test data for a valid dataset and pair ID
        """
        test_data = _load_test_data("dataset_npy", 1)
        np.testing.assert_array_equal(test_data, self.mock_test_data)

    def test_load_test_data_npz_success(self):
        """
        Successfully load test data for a valid dataset and pair ID
        """
        test_data = _load_test_data("dataset_npz", 1)
        np.testing.assert_array_equal(test_data, self.mock_test_data)

    def test_load_test_data_unknown_file_type(self):
        """
        Successfully load test data for a valid dataset and pair ID
        """
        with self.assertRaises(ValueError) as context:
            _load_test_data("dataset_zzz", 1)
        self.assertIn("Unsupported file format", str(context.exception))

    def test_load_test_data_fail_file_not_found(self):
        """
        Fail to load test data because the .mat file does not exist
        """
        with self.assertRaises(FileNotFoundError) as context:
            _load_test_data("dataset_2", 5)
        self.assertIn("Dataset file not found", str(context.exception))

    def test_load_test_data_fail_no_main_variable(self):
        """
        Fail to load test data because the .mat file does not contain exactly one main variable
        """
        with self.assertRaises(ValueError) as context:
            _load_test_data("dataset_2", 2)
        self.assertIn("Expected one main variable in", str(context.exception))

    def test_load_test_data_large_pair_id(self):
        """
        Fail to load test data because the pair_id doesn't exist
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(_load_test_data("dataset_0", 999))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not exist in", str(context.exception))

    def test_load_dataset_success(self):
        """
        Load two training, a testing, and an initialization matrix successfully
        """
        train_data, initialization_data = load_dataset("dataset_0", 2)

        self.assertEqual(len(train_data), 3)
        np.testing.assert_array_equal(train_data[0], self.mock_train_data_1)
        np.testing.assert_array_equal(train_data[1], self.mock_train_data_2)
        np.testing.assert_array_equal(train_data[2], self.mock_train_data_3)
        np.testing.assert_array_equal(initialization_data, self.mock_init_data_1)

    def test_load_dataset_success_T(self):
        """
        Load two training, a testing, and an initialization matrix successfully and transpose the data
        """
        train_data, initialization_data = load_dataset("dataset_0", 2, transpose=True)

        self.assertEqual(len(train_data), 3)
        np.testing.assert_array_equal(train_data[0].T, self.mock_train_data_1)
        np.testing.assert_array_equal(train_data[1].T, self.mock_train_data_2)
        np.testing.assert_array_equal(train_data[2].T, self.mock_train_data_3)

        if initialization_data is not None:
            np.testing.assert_array_equal(initialization_data.T, self.mock_init_data_1)

    def test_load_test_data_fail_not_in_config(self):
        """
        Fail to load test data because it's not defined in the config file
        """
        with self.assertRaises(ValueError) as context:
            _load_test_data("dataset_2", 7)
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not have a test matrix in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_load_dataset_fail_train(self):
        """
        Fail on loading training matrix because it doesn't have a main variable
        """
        with self.assertRaises(ValueError) as context:
            load_dataset("dataset_2", 1)
        self.assertIn("Expected one main variable in", str(context.exception))

    def test_load_dataset_fail_initialization_bad_matrix(self):
        """
        Fail on loading initialization matrix because it doesn't have a main variable
        """
        with self.assertRaises(ValueError) as context:
            load_dataset("dataset_2", 3)
        self.assertIn("Expected one main variable in", str(context.exception))

    def test_load_dataset_fail_train_not_found(self):
        """
        Fail on loading training matrix because it doesn't exist
        """
        with self.assertRaises(FileNotFoundError) as context:
            load_dataset("dataset_2", 4)
        self.assertIn("Dataset file not found", str(context.exception))

    def test_load_dataset_fail_initialization_not_found(self):
        """
        Fail on loading initialization matrix it doesn't exist
        """
        with self.assertRaises(FileNotFoundError) as context:
            load_dataset("dataset_2", 6)
        self.assertIn("Dataset file not found", str(context.exception))

    def test_load_dataset_None_initialization(self):
        """
        Loading initialization matrix returns None because it doesn't exist
        """
        _, initialization_data = load_dataset("dataset_0", 1)
        self.assertIsNone(initialization_data)

    def test_load_dataset_large_pair_id(self):
        """
        Fail to load dataset because the pair_id doesn't exist
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(load_dataset("dataset_0", 999))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not exist in", str(context.exception))

    def test_load_dataset_no_training_matrices(self):
        """
        Fail to load dataset because the pair_id doesn't have any training matrices
        """
        with self.assertRaises(ValueError) as context:
            load_dataset("dataset_9", 1)
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not have any training matrices in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_get_applicable_plots_success(self):
        """
        Successfully get a list of applicable visualizations for the given dataset
        """
        plots = get_applicable_plots("dataset_0")
        self.assertListEqual(["psd"], plots)

    def test_get_applicable_plots_failure_undefined(self):
        """
        Get an empty list of applicable visualizations because no visualizations are defined in the configuration file
        """
        self.assertListEqual([], get_applicable_plots("dataset_1"))

    def test_get_metadata_success(self):
        """
        Successfully get a list of metadata for the given dataset
        """
        d = {"delta_t": self.delta_t, "spatial_dimension": 1}
        metadata = get_metadata("dataset_2")
        self.assertDictEqual(d, metadata)

    def test_get_metadata_failure_undefined(self):
        """
        Fail getting a list of metadata for the given dataset because a list of metadata is not defined in the configuration file
        """
        with self.assertRaises(ValueError) as context:
            get_metadata("dataset_1")
        self.assertIn("No metadata defined for dataset", str(context.exception))

    def test_get_prediction_timesteps_success(self):
        """
        Successfully get the numpy vector containing the time steps at which the prediction matrices need to be evaluated
        """
        expected_timesteps = np.linspace(self.test_start_idx, self.test_end_idx, self.test_len) * self.delta_t
        produced_timesteps = get_prediction_timesteps("dataset_0", 1)

        np.testing.assert_array_almost_equal(expected_timesteps, produced_timesteps, decimal=6)

    def test_get_prediction_timesteps_fail_pair_id_not_in_config(self):
        """
        Fail because pair_id doesn't exist in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_3", 999))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not exist in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_get_prediction_timesteps_fail_test_not_in_config(self):
        """
        Fail because test does not exist in pair_id in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_3", 1))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not have a test matrix in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_get_prediction_timesteps_fail_matrix_shapes_not_in_config(self):
        """
        Fail because matrix_shapes does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_3", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have 'matrix_shapes'", str(context.exception))

    def test_get_prediction_timesteps_fail_matrix_start_index_not_in_config(self):
        """
        Fail because matrix_start_index does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_4", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have 'matrix_start_index'", str(context.exception))

    def test_get_prediction_timesteps_fail_test_matrix_shape_not_in_config(self):
        """
        Fail because test matrix does not have a matrix shape in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_5", 2))
        self.assertIn("Provided test matrix", str(context.exception))
        self.assertIn("for pair_id", str(context.exception))
        self.assertIn("config does not have a shape", str(context.exception))

    def test_get_prediction_timesteps_fail_test_matrix_start_index_not_in_config(self):
        """
        Fail because test matrix does not have a start index in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_6", 2))
        self.assertIn("Provided test matrix", str(context.exception))
        self.assertIn("for pair_id", str(context.exception))
        self.assertIn("config does not have a starting index", str(context.exception))

    def test_get_prediction_timesteps_fail_delta_t_not_in_config(self):
        """
        Fail because delta_t does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_7", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have a delta_t", str(context.exception))

    def test_get_prediction_timesteps_invalid_subset(self):
        """
        Fail because subset is not valid
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_prediction_timesteps("dataset_7", 2, subset="beans"))
        self.assertIn("Subset", str(context.exception))
        self.assertIn("is not valid", str(context.exception))

    def test_get_training_timesteps_success(self):
        """
        Successfully get the numpy vector containing the time steps at which the training matrices need to be evaluated
        """
        expected_timesteps = np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        produced_timesteps = get_training_timesteps("dataset_0", 1)

        self.assertEqual(len(produced_timesteps), 1)
        np.testing.assert_array_almost_equal(expected_timesteps, produced_timesteps[0], decimal=6)

    def test_get_training_timesteps_fail_pair_id_not_in_config(self):
        """
        Fail because pair_id doesn't exist in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_3", 999))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not exist in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_get_training_timesteps_fail_test_not_in_config(self):
        """
        Fail because test does not exist in pair_id in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_3", 1))
        self.assertIn("Provided pair_id", str(context.exception))
        self.assertIn("does not have a train matrix in", str(context.exception))
        self.assertIn("config", str(context.exception))

    def test_get_training_timesteps_fail_matrix_shapes_not_in_config(self):
        """
        Fail because matrix_shapes does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_3", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have 'matrix_shapes'", str(context.exception))

    def test_get_training_timesteps_fail_matrix_start_index_not_in_config(self):
        """
        Fail because matrix_start_index does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_4", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have 'matrix_start_index'", str(context.exception))

    def test_get_training_timesteps_fail_test_matrix_shape_not_in_config(self):
        """
        Fail because test matrix does not have a matrix shape in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_5", 2))
        self.assertIn("Provided train matrix", str(context.exception))
        self.assertIn("for pair_id", str(context.exception))
        self.assertIn("config does not have a shape", str(context.exception))

    def test_get_training_timesteps_fail_test_matrix_start_index_not_in_config(self):
        """
        Fail because test matrix does not have a start index in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_6", 2))
        self.assertIn("Provided train matrix", str(context.exception))
        self.assertIn("for pair_id", str(context.exception))
        self.assertIn("config does not have a starting index", str(context.exception))

    def test_get_training_timesteps_fail_delta_t_not_in_config(self):
        """
        Fail because delta_t does not exist in metadata in config
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_training_timesteps("dataset_7", 2))
        self.assertIn("Provided", str(context.exception))
        self.assertIn("config does not have a delta_t", str(context.exception))

    def test_get_validation_training_timesteps_success_8(self):
        """
        Successfully get validation training timesteps
        Pair_id=8 case (forecasting, interpolative)
        """
        # Generate output
        training_timesteps = get_validation_training_timesteps("dataset_8", 8, 0.8)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 2)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

        expected_training_timesteps = (
            np.linspace(
                self.train_start_idx + self.train_len * 3, self.train_end_idx + self.train_len * 3, self.train_len
            )
            * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[1], decimal=6)

    def test_get_validation_prediction_timesteps_success_8(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=8 case (forecasting, interpolative)
        """
        # Generate output
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 8, 0.8)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = (
            np.arange(self.train_start_idx + self.train_len, self.train_start_idx + 2 * self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_prediction_timesteps, prediction_timesteps, decimal=6)

    def test_load_validation_dataset_success_8(self):
        """
        Successfully split dataset into training, validation, and initialization portions
        Pair_id=8 case (forecasting, interpolative)

        We expect the roughly the following:
            The original data has 4 matrices:
                train[0]:  [x1 x2 x3 x4]
                train[1]:  [y1 y2 y3 y4]
                train[2]:  [z1 z2 z3 z4]
                init_data: [b1 b2 b3 b4]
            The output should look like this:
                train[0]:  [x1 x2 x3 x4]
                train[2]:  [z1 z2 z3 z4]
                init_data: [y1 y2]
                val_data:  [y1 y2 y3 y4]
        """
        # Expected output
        exp_train_data: list[Any] = [self.mock_train_data_1, self.mock_train_data_3]

        exp_init_data = self.mock_train_data_2[0 : self.init_len, :]
        exp_val_data = self.mock_train_data_2

        # Generate output
        train_data, val_data, initialization_data = load_validation_dataset("dataset_8", 8, 0.8)

        # Make data sure it looks as expected
        self.assertEqual(len(train_data), 2)
        np.testing.assert_array_equal(train_data[0], exp_train_data[0])
        np.testing.assert_array_equal(train_data[1], exp_train_data[1])
        np.testing.assert_array_equal(val_data, exp_val_data)
        np.testing.assert_array_equal(initialization_data, exp_init_data)

    def test_load_validation_dataset_success_8_T(self):
        """
        Successfully split dataset into training, validation, and initialization portions
        Pair_id=8 case (forecasting, interpolative) and transpose the data

        We expect the roughly the following:
            The original data has 4 matrices:
                train[0]:  [x1 x2 x3 x4]
                train[1]:  [y1 y2 y3 y4]
                train[2]:  [z1 z2 z3 z4]
                init_data: [b1 b2 b3 b4]
            The output should look like this:
                train[0]:  [x1 x2 x3 x4]
                train[2]:  [z1 z2 z3 z4]
                init_data: [y1 y2]
                val_data:  [y1 y2 y3 y4]
        """
        # Expected output
        exp_train_data: list[Any] = [self.mock_train_data_1, self.mock_train_data_3]

        exp_init_data = self.mock_train_data_2[0 : self.init_len, :]
        exp_val_data = self.mock_train_data_2

        # Generate output
        train_data, val_data, initialization_data = load_validation_dataset("dataset_8", 8, 0.8, transpose=True)

        # Make data sure it looks as expected
        self.assertEqual(len(train_data), 2)
        np.testing.assert_array_equal(train_data[0].T, exp_train_data[0])
        np.testing.assert_array_equal(train_data[1].T, exp_train_data[1])
        np.testing.assert_array_equal(val_data.T, exp_val_data)
        if initialization_data is not None:
            np.testing.assert_array_equal(initialization_data.T, exp_init_data)

    def test_get_validation_prediction_timesteps_success_9(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=9 case (forecasting, interpolative)
        """
        # Generate output
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 9, 0.8)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = (
            np.arange(self.train_start_idx + self.train_len * 3, self.train_start_idx + self.train_len * 4)
            * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_prediction_timesteps, prediction_timesteps, decimal=6)

    def test_get_validation_training_timesteps_success_9(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=9 case (forecasting, interpolative)
        """
        # Generate output
        training_timesteps = get_validation_training_timesteps("dataset_8", 9, 0.8)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 2)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

        expected_training_timesteps = (
            np.linspace(self.train_start_idx + self.train_len, self.train_end_idx + self.train_len, self.train_len)
            * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[1], decimal=6)

    def test_load_validation_dataset_success_9(self):
        """
        Successfully split dataset into training, validation, and initialization portions
        Pair_id=9 case (forecasting, extrapolative)

        We expect the roughly the following:
            The original data has 4 matrices:
                train[0]:  [x1 x2 x3 x4]
                train[1]:  [y1 y2 y3 y4]
                train[2]:  [z1 z2 z3 z4]
                init_data: [b1 b2 b3 b4]
            The output should look like this:
                train[0]:  [x1 x2 x3 x4]
                train[1]:  [y1 y2 y3 y4]
                init_data: [z1 z2]
                val_data:  [z1 z2 z3 z4]
        """
        # Expected output
        exp_train_data: list[Any] = [self.mock_train_data_1, self.mock_train_data_2]

        exp_init_data = self.mock_train_data_3[0 : self.init_len, :]
        exp_val_data = self.mock_train_data_3

        # Generate output
        train_data, val_data, initialization_data = load_validation_dataset("dataset_8", 9, 0.8)
        training_timesteps = get_validation_training_timesteps("dataset_8", 9, 0.8)
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 9, 0.8)

        # Make data sure it looks as expected
        self.assertEqual(len(train_data), 2)
        np.testing.assert_array_equal(train_data[0], exp_train_data[0])
        np.testing.assert_array_equal(train_data[1], exp_train_data[1])
        np.testing.assert_array_equal(val_data, exp_val_data)
        np.testing.assert_array_equal(initialization_data, exp_init_data)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 2)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

        expected_training_timesteps = (
            np.linspace(self.train_start_idx + self.train_len, self.train_end_idx + self.train_len, self.train_len)
            * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[1], decimal=6)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = (
            np.arange(self.train_start_idx + self.train_len * 3, self.train_start_idx + self.train_len * 4)
            * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_prediction_timesteps, prediction_timesteps, decimal=6)

    def test_get_validation_prediction_timesteps_success_1(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=1 case (forecasting, interpolative)
        """
        # Generate output
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 1, 0.8)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = np.arange(self.train_start_idx + 80, self.train_start_idx + 100) * self.delta_t
        np.testing.assert_array_almost_equal(prediction_timesteps, expected_prediction_timesteps, decimal=6)

    def test_get_validation_training_timesteps_success_1(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=1 case (forecasting, interpolative)
        """
        # Generate output
        training_timesteps = get_validation_training_timesteps("dataset_8", 1, 0.8)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 1)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )[0:80]
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

    def test_load_validation_dataset_success_1(self):
        """
        Successfully split dataset into training, validation, and initialization portions
        Pair_id=1 case (forecasting)

        We expect the roughly the following:
            The original data has 4 matrices:
                train[0]:  [x1 x2 x3 x4]
            The output should look like this:
                train[0]:  [x1 x2 x3]
                val_data:  [x4]
        """
        # Expected output
        exp_train_data = [self.mock_train_data_1[0:80, :]]

        exp_val_data = self.mock_train_data_1[80:, :]

        # Generate output
        train_data, val_data, initialization_data = load_validation_dataset("dataset_8", 1, 0.8)
        training_timesteps = get_validation_training_timesteps("dataset_8", 1, 0.8)
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 1, 0.8)

        # Make sure it looks as expected
        self.assertEqual(len(train_data), 1)
        np.testing.assert_array_equal(train_data[0], exp_train_data[0])
        np.testing.assert_array_equal(val_data, exp_val_data)
        self.assertIsNone(initialization_data)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 1)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )[0:80]
        np.testing.assert_array_almost_equal(training_timesteps[0], expected_training_timesteps, decimal=6)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = np.arange(self.train_start_idx + 80, self.train_start_idx + 100) * self.delta_t
        np.testing.assert_array_almost_equal(prediction_timesteps, expected_prediction_timesteps, decimal=6)

    def test_get_validation_prediction_timesteps_success_2(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=2 case (forecasting, interpolative)
        """
        # Generate output
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 2, 0.8)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = (
            np.arange(self.train_start_idx, self.train_start_idx + self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_prediction_timesteps, prediction_timesteps, decimal=6)

    def test_get_validation_training_timesteps_success_2(self):
        """
        Successfully get validation prediction timesteps
        Pair_id=2 case (forecasting, interpolative)
        """
        # Generate output
        training_timesteps = get_validation_training_timesteps("dataset_8", 2, 0.8)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 1)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

    def test_load_validation_dataset_success_2(self):
        """
        Successfully split dataset into training, validation, and initialization portions
        Pair_id=2 case (reconstruction)

        We expect the roughly the following:
            The original data has 4 matrices:
                train[0]:  [x1 x2 x3 x4]
            The output should look like this:
                train[0]:  [x1 x2 x3 x4]
                val_data:  [x1 x2 x3 x4]
        """
        # Expected output
        exp_train_data = [self.mock_train_data_1]

        exp_val_data = self.mock_train_data_1

        # Generate output
        train_data, val_data, initialization_data = load_validation_dataset("dataset_8", 2, 0.8)
        training_timesteps = get_validation_training_timesteps("dataset_8", 2, 0.8)
        prediction_timesteps = get_validation_prediction_timesteps("dataset_8", 2, 0.8)

        # Make sure it looks as expected
        self.assertEqual(len(train_data), 1)
        np.testing.assert_array_equal(train_data[0], exp_train_data[0])
        np.testing.assert_array_equal(val_data, exp_val_data)
        self.assertIsNone(initialization_data)

        # Make sure training timesteps look as expected
        self.assertEqual(len(training_timesteps), 1)
        expected_training_timesteps = (
            np.linspace(self.train_start_idx, self.train_end_idx, self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_training_timesteps, training_timesteps[0], decimal=6)

        # Make sure prediction timesteps look as expected
        expected_prediction_timesteps = (
            np.arange(self.train_start_idx, self.train_start_idx + self.train_len) * self.delta_t
        )
        np.testing.assert_array_almost_equal(expected_prediction_timesteps, prediction_timesteps, decimal=6)

    def test_get_validation_training_timesteps_fail_train_split(self):
        """
        Fail splitting validation training timesteps

        Fail because training split is not between 0.0 and 1.0
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_validation_training_timesteps("dataset_8", 1, 2.0))
        self.assertIn("train_split of", str(context.exception))
        self.assertIn("is not in", str(context.exception))

    def test_get_validation_prediction_timesteps_fail_train_split(self):
        """
        Fail splitting validation prediction timesteps

        Fail because training split is not between 0.0 and 1.0
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_validation_prediction_timesteps("dataset_8", 1, 2.0))
        self.assertIn("train_split of", str(context.exception))
        self.assertIn("is not in", str(context.exception))

    def test_load_validation_dataset_fail_train_split(self):
        """
        Fail splitting dataset into training, validation, and initialization portions

        Fail because training split is not between 0.0 and 1.0
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(load_validation_dataset("dataset_8", 1, 2.0))
        self.assertIn("train_split of", str(context.exception))
        self.assertIn("is not in", str(context.exception))

    def test_get_validation_training_timesteps_fail_pair_id(self):
        """
        Fail splitting validation training timesteps

        Fail because pair_id of 999 is invalid (but exists in dataset)
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_validation_training_timesteps("dataset_8", 999, 0.8))
        self.assertIn("The provided pair_id", str(context.exception))
        self.assertIn("is invalid", str(context.exception))

    def test_get_validation_prediction_timesteps_fail_pair_id(self):
        """
        Fail splitting validation prediction timesteps

        Fail because pair_id of 999 is invalid (but exists in dataset)
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(get_validation_prediction_timesteps("dataset_8", 999, 0.8))
        self.assertIn("The provided pair_id", str(context.exception))
        self.assertIn("is invalid", str(context.exception))

    def test_load_validation_dataset_fail_pair_id(self):
        """
        Fail splitting dataset into training, validation, and initialization portions

        Fail because pair_id of 999 is invalid (but exists in dataset)
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(load_validation_dataset("dataset_8", 999, 0.8))
        self.assertIn("The provided pair_id", str(context.exception))
        self.assertIn("is invalid", str(context.exception))

    def test_load_validation_dataset_fail_no_init_data(self):
        """
        Fail splitting dataset into training, validation, and initialization portions

        Fail because pair_id 9 does not have initialization data
        """
        with self.assertRaises(ValueError) as context:
            self.assertIsNone(load_validation_dataset("dataset_9", 9, 0.8))
        self.assertIn("The provided pair_id", str(context.exception))
        self.assertIn("does not have initialization data", str(context.exception))


def _building_series(n_rows: int, n_buildings: int, offset: int = 0) -> np.ndarray:
    """Return a (time, building, channel) float32 series whose value encodes its position.

    value = offset + building * 10000 + channel * 1000 + row, so every element can be traced back
    to its row, building and channel (all values are exact in float32).
    """
    rows = np.arange(n_rows)[:, None, None]
    buildings = np.arange(n_buildings)[None, :, None]
    channels = np.arange(6)[None, None, :]
    return (offset + buildings * 10000 + channels * 1000 + rows).astype(np.float32)


class TestForecastWindows(unittest.TestCase):
    """Windowed forecasting datasets (buildings): window function, forecast loaders and validation split."""

    lookback = 4
    stride = 3
    n_sources = 5  # source building IDs
    n_variants = 2  # columns per source building ID (e.g. excitation variants)
    n_targets = 3
    source_rows = 60
    octdec_rows = 40
    year2_rows = 50

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.top_dir = Path(cls.temp_dir.name)
        cls.patcher = patch("ctf4science.data_module.top_dir", cls.top_dir)
        cls.patcher.start()

        root = cls.top_dir / "data" / "bld"
        (root / "train").mkdir(parents=True)
        (root / "test").mkdir(parents=True)

        # Source column c belongs to building ID src_{c % n_sources}, so the variants of a building are not adjacent
        n_cols = cls.n_sources * cls.n_variants
        cls.source_ids = [f"src_{c % cls.n_sources}" for c in range(n_cols)]
        cls.sources = _building_series(cls.source_rows, n_cols)
        cls.octdec = _building_series(cls.octdec_rows, cls.n_targets, offset=500000)
        cls.year2 = _building_series(cls.year2_rows, cls.n_targets, offset=900000)
        # Noisy weather: the 3 weather channels, negated so they differ from every clean value
        cls.sources_noisy = -cls.sources[..., :3]
        cls.octdec_noisy = -cls.octdec[..., :3]
        cls.year2_noisy = -cls.year2[..., :3]

        for name, array in (
            ("train/sources.npz", cls.sources),
            ("train/sources_noisy_weather.npz", cls.sources_noisy),
            ("train/targets_PI_octdec.npz", cls.octdec),
            ("train/targets_PI_octdec_noisy_weather.npz", cls.octdec_noisy),
            ("test/targets_PI_year2.npz", cls.year2),
            ("test/targets_PI_year2_noisy_weather.npz", cls.year2_noisy),
        ):
            np.savez(root / name, data=array)

        with open(root / "building_ids.txt", "w") as f:
            f.write("set\tcolumn\tbuilding_id\n")
            f.writelines(f"sources\t{c}\t{building_id}\n" for c, building_id in enumerate(cls.source_ids))
            f.writelines(f"targets_PI\t{b}\ttgt_{b}\n" for b in range(cls.n_targets))

        def pair(pair_id, train, horizon, **extra):
            return {
                "id": pair_id,
                "train": train,
                "test": "targets_PI_year2.npz",
                "horizon": horizon,
                "metrics": ["mae", "rmse", "mase"],
                **extra,
            }

        gen = ["sources.npz"]
        fct = ["sources.npz", "targets_PI_octdec.npz"]
        noisy = {"covariates": "noisy", "noisy_weather": "targets_PI_year2_noisy_weather.npz"}
        cls.config = {
            "lower_is_better": True,
            "tuning_metric": "mae",
            "evaluation_params": {
                "lookback": cls.lookback,
                "stride": cls.stride,
                "target_channel": 4,
                "covariate_channels": [0, 1, 2, 5],
            },
            "pairs": [
                pair(1, gen, 1),
                pair(3, gen, 4, covariates="exact"),
                pair(5, gen, 4, **noisy),
                pair(7, fct, 1),
                pair(9, fct, 4, covariates="exact"),
                pair(11, fct, 4, **noisy),
                pair(20, gen, 4, covariates="noisy"),  # noisy without a noisy_weather file
                pair(21, gen, 4, covariates="sometimes"),  # unknown covariates setting
                pair(23, gen, 1, stride=1),  # pairs may not set their own stride
                pair(22, ["sources.npz", "targets_PI_octdec.npz", "sources.npz"], 4),  # too many train files
                {"id": 30, "train": gen, "test": "targets_PI_year2.npz", "metrics": ["short_time"]},  # no horizon
            ],
            "metadata": {"delta_t": 900},
        }
        with open(root / "bld.yaml", "w") as f:
            yaml.dump(cls.config, f)
        cls.subset = {
            "source_train_ids": ["src_4", "src_0"],
            "source_validation_ids": ["src_2"],
            "target_ids": ["tgt_2", "tgt_0"],
        }
        with open(root / "tuning_subset.yaml", "w") as f:
            yaml.dump(cls.subset, f)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()
        cls.patcher.stop()

    def _source_ids_of(self, array: np.ndarray) -> list[str]:
        """Building IDs of the source columns of an array cut from sources.npz (decoded from the values)."""
        columns = (np.abs(array[0, :, 0]) // 10000).astype(int)
        return [self.source_ids[c] for c in columns]

    # Window function

    def test_window_starts_counts(self):
        """Window counts on a year of 15-minute data match the stride table in the plan."""
        n_rows, lookback = 35040, 96
        for horizon, stride, expected in ((1, 1, 34944), (96, 96, 364), (96, 97, 360), (96, 192, 182), (96, 1, 34849)):
            starts = _window_starts(n_rows, lookback, horizon, stride)
            self.assertEqual(len(starts), expected, (horizon, stride))
            self.assertEqual(starts[0], 0)
            np.testing.assert_array_equal(np.diff(starts), stride)
            # The last window ends inside the array, and one more window would not
            self.assertLessEqual(starts[-1] + lookback + horizon, n_rows)
            self.assertGreater(starts[-1] + stride + lookback + horizon, n_rows)

    def test_window_starts_edge_cases(self):
        """A series exactly one window long has one window; a shorter one has none; bad parameters raise."""
        self.assertListEqual(_window_starts(8, 4, 4, 3).tolist(), [0])
        self.assertEqual(len(_window_starts(7, 4, 4, 3)), 0)
        for bad in ((0, 4, 3), (4, 0, 3), (4, 4, 0), (4, 4, 1.5)):
            with self.assertRaises(ValueError):
                _window_starts(100, *bad)  # pyrefly: ignore

    def test_forecast_windows_values_and_view(self):
        """Windows hold the right rows and are views into the series, not copies."""
        series = self.year2
        lookback, horizon, stride = 4, 2, 3
        starts = _window_starts(series.shape[0], lookback, horizon, stride)
        past = _forecast_windows(series, lookback, horizon, stride, "lookback")
        future = _forecast_windows(series, lookback, horizon, stride, "horizon")
        self.assertEqual(past.shape, (len(starts), lookback, *series.shape[1:]))
        self.assertEqual(future.shape, (len(starts), horizon, *series.shape[1:]))
        for i, start in enumerate(starts):
            np.testing.assert_array_equal(past[i], series[start : start + lookback])
            np.testing.assert_array_equal(future[i], series[start + lookback : start + lookback + horizon])
        self.assertTrue(np.shares_memory(past, series))
        self.assertTrue(np.shares_memory(future, series))

        # Works on 2D series too, and returns an empty array when no window fits
        self.assertEqual(_forecast_windows(series[:, :, 4], lookback, horizon, stride, "horizon").shape[1:], (2, 3))
        self.assertEqual(_forecast_windows(series[:5], lookback, horizon, stride, "lookback").shape, (0, 4, 3, 6))
        with self.assertRaises(ValueError):
            _forecast_windows(series, lookback, horizon, stride, "middle")

    # Dataset and pair helpers

    def test_is_windowed_pair(self):
        """A pair is windowed exactly when it has a horizon; an unknown pair raises."""
        for pair_id in (1, 3, 5, 7, 9, 11):
            self.assertTrue(is_windowed_pair("bld", pair_id))
        self.assertFalse(is_windowed_pair("bld", 30))
        with self.assertRaises(ValueError) as context:
            is_windowed_pair("bld", 999)
        self.assertIn("does not exist", str(context.exception))

    def test_is_lower_is_better(self):
        """Only the YAML boolean true counts; absent, false and truthy non-booleans do not."""
        self.assertTrue(is_lower_is_better(get_config("bld")))
        self.assertTrue(is_lower_is_better({"lower_is_better": True}))
        for config in ({}, {"lower_is_better": False}, {"lower_is_better": "yes"}, {"lower_is_better": 1}):
            with self.subTest(config=config):
                self.assertFalse(is_lower_is_better(config))

    # Forecast loaders

    def test_get_window_params(self):
        """All pairs share the dataset's stride; only the caller can replace it."""
        self.assertDictEqual(get_window_params("bld", 1), {"lookback": 4, "horizon": 1, "stride": 3})
        self.assertDictEqual(get_window_params("bld", 3), {"lookback": 4, "horizon": 4, "stride": 3})
        self.assertDictEqual(get_window_params("bld", 3, stride=2), {"lookback": 4, "horizon": 4, "stride": 2})
        with self.assertRaisesRegex(ValueError, "sets its own stride"):
            get_window_params("bld", 23)

    def test_load_forecast_windows_no_covariates(self):
        """A G1 pair returns lookback views and no covariates; the stride can be replaced."""
        loaded = []

        def load_and_keep(*args, **kwargs):
            loaded.append(_load_test_data(*args, **kwargs))
            return loaded[-1]

        with patch("ctf4science.data_module._load_test_data", side_effect=load_and_keep):
            lookback, covariates = load_forecast_windows("bld", 1, stride=1)
        self.assertIsNone(covariates)
        n_windows = self.year2_rows - self.lookback - 1 + 1
        self.assertEqual(lookback.shape, (n_windows, self.lookback, self.n_targets, 6))
        self.assertTrue(np.shares_memory(lookback, loaded[0]))
        np.testing.assert_array_equal(lookback[-1], self.year2[n_windows - 1 : n_windows - 1 + self.lookback])

    def test_load_forecast_windows_exact_covariates(self):
        """A G2 pair uses the default stride and takes covariates from the clean test series."""
        lookback, covariates = load_forecast_windows("bld", 3)
        assert covariates is not None
        n_windows = (self.year2_rows - self.lookback - 4) // self.stride + 1
        self.assertEqual(lookback.shape, (n_windows, self.lookback, self.n_targets, 6))
        self.assertEqual(covariates.shape, (n_windows, 4, self.n_targets, 4))
        # Both window arrays are read-only
        self.assertFalse(lookback.flags.writeable)
        self.assertFalse(covariates.flags.writeable)
        for i in range(n_windows):
            start = i * self.stride
            np.testing.assert_array_equal(lookback[i], self.year2[start : start + self.lookback])
            horizon_rows = self.year2[start + self.lookback : start + self.lookback + 4]
            np.testing.assert_array_equal(covariates[i], horizon_rows[..., [0, 1, 2, 5]])

    def test_load_forecast_windows_noisy_covariates(self):
        """A G3 pair takes weather from the noisy file and u from the clean series."""
        lookback, covariates = load_forecast_windows("bld", 5)
        _, exact = load_forecast_windows("bld", 3)
        assert covariates is not None
        assert exact is not None
        self.assertEqual(covariates.shape, exact.shape)
        rows = slice(self.lookback, self.lookback + 4)
        np.testing.assert_array_equal(covariates[0, :, :, :3], self.year2_noisy[rows])
        np.testing.assert_array_equal(covariates[..., 3], exact[..., 3])
        self.assertFalse(np.array_equal(covariates[..., :3], exact[..., :3]))
        # The lookback is clean
        np.testing.assert_array_equal(lookback[0], self.year2[: self.lookback])

    def test_load_forecast_windows_failures(self):
        """Non-windowed pairs, noisy pairs without a noisy file and unknown covariate settings raise."""
        with self.assertRaises(ValueError) as context:
            load_forecast_windows("bld", 30)
        self.assertIn("is not a windowed pair", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_forecast_windows("bld", 20)
        self.assertIn("noisy_weather", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_forecast_windows("bld", 21)
        self.assertIn("Unknown covariates setting", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_forecast_windows("bld", 999)
        self.assertIn("does not exist", str(context.exception))

    # Building IDs

    def test_load_building_ids(self):
        """building_ids.txt is read per set, in column order."""
        ids = load_building_ids("bld")
        self.assertListEqual(ids["sources"], self.source_ids)
        self.assertListEqual(ids["targets_PI"], ["tgt_0", "tgt_1", "tgt_2"])

    def test_load_building_ids_failures(self):
        """A missing file, a wrong header and non-contiguous columns raise."""
        root = self.top_dir / "data" / "bld_ids"
        root.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            load_building_ids("bld_ids")
        for content, message in (
            ("sources\t0\ta\n", "must start with the header"),
            ("set\tcolumn\tbuilding_id\nsources\t0\n", "expected 3 tab-separated fields"),
            ("set\tcolumn\tbuilding_id\nsources\t0\ta\nsources\t2\tb\n", "are not 0..1"),
            ("set\tcolumn\tbuilding_id\nsources\t0\ta\nsources\t1\tb\nsources\t0\tc\n", "column 0 twice"),
        ):
            (root / "building_ids.txt").write_text(content)
            with self.assertRaises(ValueError) as context:
                load_building_ids("bld_ids")
            self.assertIn(message, str(context.exception))

    # Validation loader

    def test_validation_generalization_holds_out_building_ids(self):
        """Generalization pairs hold out whole building IDs (every variant), absent from train."""
        n_holdout = 2
        train, lookback, covariates, truth = load_validation_forecast_windows("bld", 3, n_holdout=n_holdout)
        assert covariates is not None
        self.assertEqual(len(train), 1)
        n_val_cols = n_holdout * self.n_variants
        self.assertEqual(truth.shape, (self.source_rows, n_val_cols, 6))
        self.assertEqual(train[0].shape, (self.source_rows, len(self.source_ids) - n_val_cols, 6))

        val_ids = set(self._source_ids_of(truth))
        train_ids = set(self._source_ids_of(train[0]))
        self.assertEqual(len(val_ids), n_holdout)
        self.assertTrue(val_ids.isdisjoint(train_ids))
        self.assertEqual(val_ids | train_ids, set(self.source_ids))

        # Windows are cut from the held-out series as for the test set
        n_windows = (self.source_rows - self.lookback - 4) // self.stride + 1
        self.assertEqual(lookback.shape, (n_windows, self.lookback, n_val_cols, 6))
        self.assertEqual(covariates.shape, (n_windows, 4, n_val_cols, 4))
        self.assertTrue(np.shares_memory(lookback, truth))
        np.testing.assert_array_equal(
            covariates[1], truth[self.stride + self.lookback : self.stride + 8][..., [0, 1, 2, 5]]
        )

        # The same seed gives the same split
        _, _, _, truth_again = load_validation_forecast_windows("bld", 3, n_holdout=n_holdout)
        np.testing.assert_array_equal(truth, truth_again)

    def test_validation_generalization_noisy_and_no_covariates(self):
        """G3 generalization covariates come from sources_noisy_weather.npz; G1 has none."""
        _, _, covariates, truth = load_validation_forecast_windows("bld", 5, n_holdout=1, seed=3)
        assert covariates is not None
        columns = (truth[0, :, 0] // 10000).astype(int)
        horizon_rows = slice(self.lookback, self.lookback + 4)
        np.testing.assert_array_equal(covariates[0, :, :, :3], self.sources_noisy[horizon_rows][:, columns])
        np.testing.assert_array_equal(covariates[0, :, :, 3], truth[horizon_rows, :, 5])

        _, lookback, covariates, _ = load_validation_forecast_windows("bld", 1, n_holdout=1, stride=1)
        self.assertIsNone(covariates)
        self.assertEqual(lookback.shape[0], self.source_rows - self.lookback)  # stride 1, horizon 1

    def test_validation_forecasting_splits_in_time(self):
        """Forecasting pairs keep all sources and split the target data in time, with no shared row."""
        n_val_rows = 16
        train, lookback, covariates, truth = load_validation_forecast_windows(
            "bld", 9, n_holdout=999, n_val_rows=n_val_rows
        )
        assert covariates is not None
        self.assertEqual(len(train), 2)
        np.testing.assert_array_equal(train[0], self.sources)
        split = self.octdec_rows - n_val_rows
        np.testing.assert_array_equal(train[1], self.octdec[:split])
        np.testing.assert_array_equal(truth, self.octdec[split:])
        train_rows = set((train[1][:, 0, 0] % 1000).astype(int))
        val_rows = set((truth[:, 0, 0] % 1000).astype(int))
        self.assertTrue(train_rows.isdisjoint(val_rows))
        self.assertEqual(len(train_rows) + len(val_rows), self.octdec_rows)

        n_windows = (n_val_rows - self.lookback - 4) // self.stride + 1
        self.assertEqual(lookback.shape, (n_windows, self.lookback, self.n_targets, 6))
        self.assertEqual(covariates.shape, (n_windows, 4, self.n_targets, 4))
        np.testing.assert_array_equal(lookback[0], truth[: self.lookback])

    def test_validation_forecasting_noisy_covariates(self):
        """G3 forecasting covariates come from the last rows of targets_*_octdec_noisy_weather.npz."""
        n_val_rows = 16
        _, _, covariates, truth = load_validation_forecast_windows("bld", 11, n_holdout=1, n_val_rows=n_val_rows)
        assert covariates is not None
        split = self.octdec_rows - n_val_rows
        horizon_rows = slice(split + self.lookback, split + self.lookback + 4)
        np.testing.assert_array_equal(covariates[0, :, :, :3], self.octdec_noisy[horizon_rows])
        np.testing.assert_array_equal(covariates[0, :, :, 3], truth[self.lookback : self.lookback + 4, :, 5])

    def test_validation_tuning_subset(self):
        """With tuning_subset the buildings come from tuning_subset.yaml, in column order, cached or not."""
        with tempfile.TemporaryDirectory() as cache:
            for env in ({}, {"CTF4SCIENCE_CACHE_DIR": cache}, {"CTF4SCIENCE_CACHE_DIR": cache}):
                with patch.dict("os.environ", env):
                    train, lookback, covariates, truth = load_validation_forecast_windows(
                        "bld", 5, tuning_subset=True, stride=2
                    )
                    np.testing.assert_array_equal(train[0], self.sources[:, [0, 4, 5, 9]])
                    np.testing.assert_array_equal(truth, self.sources[:, [2, 7]])
                    self.assertEqual(lookback.shape, ((self.source_rows - 8) // 2 + 1, 4, 2, 6))
                    assert covariates is not None
                    np.testing.assert_array_equal(covariates[0, ..., :3], self.sources_noisy[4:8][:, [2, 7]])

                    train, lookback, covariates, truth = load_validation_forecast_windows(
                        "bld", 11, n_val_rows=16, tuning_subset=True
                    )
                    np.testing.assert_array_equal(train[0], self.sources[:, [0, 4, 5, 9]])
                    np.testing.assert_array_equal(train[1], self.octdec[:24][:, [0, 2]])
                    np.testing.assert_array_equal(truth, self.octdec[24:][:, [0, 2]])
                    assert covariates is not None
                    np.testing.assert_array_equal(covariates[0, ..., :3], self.octdec_noisy[28:32][:, [0, 2]])
            self.assertEqual(len(list(Path(cache).iterdir())), 5)
        with self.assertRaisesRegex(ValueError, "not both"):
            load_validation_forecast_windows("bld", 3, n_holdout=1, tuning_subset=True)

    def test_tuning_subset_failures(self):
        """A missing file, unknown or repeated IDs and overlapping source lists raise."""
        with self.assertRaises(FileNotFoundError):
            load_tuning_subset("no_such_dataset")
        path = self.top_dir / "data" / "bld" / "tuning_subset.yaml"
        original = path.read_text()
        try:
            for change, message in (
                ({"source_validation_ids": ["src_0"]}, "both training and validation"),
                ({"target_ids": []}, "non-empty"),
                ({"target_ids": ["tgt_0", "tgt_0"]}, "distinct"),
                ({"source_train_ids": ["src_99"]}, "not in set"),
            ):
                path.write_text(yaml.dump(self.subset | change))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                    load_validation_forecast_windows("bld", 3, tuning_subset=True)
        finally:
            path.write_text(original)

    def test_validation_failures(self):
        """Bad hold-out sizes, short validation series and malformed pairs raise."""
        for n_holdout in (0, self.n_sources):
            with self.assertRaises(ValueError) as context:
                load_validation_forecast_windows("bld", 3, n_holdout=n_holdout)
            self.assertIn("n_holdout", str(context.exception))
        for n_val_rows in (0, self.octdec_rows):
            with self.assertRaises(ValueError) as context:
                load_validation_forecast_windows("bld", 9, n_holdout=1, n_val_rows=n_val_rows)
            self.assertIn("n_val_rows", str(context.exception))
        # Non-integers (e.g. 45.0 read from a YAML file) are rejected up front
        for name, n_holdout, n_val_rows in (("n_holdout", 2.0, 16), ("n_val_rows", 1, 16.0), ("n_holdout", True, 16)):
            for pair_id in (3, 9):
                with (
                    self.subTest(pair_id=pair_id, n_holdout=n_holdout, n_val_rows=n_val_rows),
                    self.assertRaises(ValueError) as context,
                ):
                    load_validation_forecast_windows("bld", pair_id, n_holdout=n_holdout, n_val_rows=n_val_rows)  # pyrefly: ignore
                self.assertIn(f"{name} must be an integer", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_validation_forecast_windows("bld", 9, n_holdout=1, n_val_rows=self.lookback + 3)
        self.assertIn("shorter than lookback + horizon", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_validation_forecast_windows("bld", 22, n_holdout=1)
        self.assertIn("one train file", str(context.exception))
        with self.assertRaises(ValueError) as context:
            load_validation_forecast_windows("bld", 30, n_holdout=1)
        self.assertIn("is not a windowed pair", str(context.exception))
