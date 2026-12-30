# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
import yaml

from llmb_run.run_config import (
    config_to_bytes,
    create_llmb_config,
    find_experiment_config_file,
    generate_experiment_id,
    normalize_run_metadata,
    remove_nsys_callback_from_config,
    resolve_container_images,
)
from llmb_run.tasks import WorkloadTask

# ============================================================================
# Fixtures for code reuse
# ============================================================================


@pytest.fixture
def temp_repo():
    """Create temporary directory with release.yaml."""
    with tempfile.TemporaryDirectory() as temp_dir:
        release_yaml_path = os.path.join(temp_dir, 'release.yaml')
        with open(release_yaml_path, 'w') as f:
            yaml.dump({'llmb_version': '25.10'}, f)
        yield temp_dir


@pytest.fixture
def mock_cluster_config(temp_repo, cluster_config_factory):
    """Create standard mock cluster config."""
    return cluster_config_factory(
        {
            'launcher': {
                'llmb_install': '/test/llmb_install',
                'cluster_name': 'test_cluster',
                'gpu_type': 'h100',
                'llmb_repo': temp_repo,
            },
            'slurm': {
                'account': 'test_account',
                'gpu_partition': 'test_partition',
                'gpu_gres': '8',
            },
        }
    )


@pytest.fixture
def mock_workloads():
    """Create standard mock workloads structure."""
    return {
        'test_workload': {
            'metadata': {
                'general': {'framework': 'nemo2', 'gsw_version': '25.07'},
                'container': {'images': ['nvcr.io#nvidia/nemo:25.04.01']},
            },
            'workload': 'test_model',
            'workload_type': 'train',
            'synthetic_dataset': True,
        }
    }


def create_experiment_config(temp_dir):
    """Helper to create experiment config directory and file."""
    configs_dir = os.path.join(temp_dir, 'configs')
    os.makedirs(configs_dir)

    config_data = {
        'trainer': {'callbacks': [{'_target_': 'nemo.utils.exp_manager.TimingCallback'}]},
        'model': {'hidden_size': 1024},
    }

    config_file_path = os.path.join(configs_dir, 'test_config.yaml')
    with open(config_file_path, 'w') as f:
        yaml.dump(config_data, f)

    return configs_dir


def test_find_experiment_config_file_success():
    """Test successful finding of experiment config file."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create configs directory and config file
        configs_dir = os.path.join(temp_dir, 'configs')
        os.makedirs(configs_dir)

        config_file_path = os.path.join(configs_dir, 'test_experiment_config.yaml')
        with open(config_file_path, 'w') as f:
            f.write("test: config")

        result = find_experiment_config_file(temp_dir)
        assert result == config_file_path


def test_find_experiment_config_file_no_configs_dir():
    """Test when configs directory doesn't exist."""
    with tempfile.TemporaryDirectory() as temp_dir:
        result = find_experiment_config_file(temp_dir)
        assert result is None


def test_find_experiment_config_file_no_config_file():
    """Test when configs directory exists but no *_config.yaml file."""
    with tempfile.TemporaryDirectory() as temp_dir:
        configs_dir = os.path.join(temp_dir, 'configs')
        os.makedirs(configs_dir)

        # Create non-matching file
        with open(os.path.join(configs_dir, 'other.yaml'), 'w') as f:
            f.write("other: file")

        result = find_experiment_config_file(temp_dir)
        assert result is None


def test_remove_nsys_callback_from_config():
    """Test removal of NsysCallback from trainer callbacks."""
    config_data = {
        'trainer': {
            'callbacks': [
                {'_target_': 'nemo.utils.exp_manager.TimingCallback'},
                {
                    '_target_': 'nemo.lightning.pytorch.callbacks.nsys.NsysCallback',
                    'start_step': 45,
                    'end_step': 50,
                    'ranks': [0, 1, 2],
                },
                {
                    '_target_': 'nemo.lightning.pytorch.callbacks.garbage_collection.GarbageCollectionCallback',
                    'gc_interval_train': 100,
                },
            ]
        }
    }

    # Function modifies in place and returns None
    result = remove_nsys_callback_from_config(config_data)
    assert result is None

    # Should have 2 callbacks remaining in the original dict (removed NsysCallback)
    assert len(config_data['trainer']['callbacks']) == 2

    # Verify NsysCallback was removed
    callback_targets = [cb['_target_'] for cb in config_data['trainer']['callbacks']]
    assert 'nemo.lightning.pytorch.callbacks.nsys.NsysCallback' not in callback_targets
    assert 'nemo.utils.exp_manager.TimingCallback' in callback_targets
    assert 'nemo.lightning.pytorch.callbacks.garbage_collection.GarbageCollectionCallback' in callback_targets


def test_remove_nsys_callback_no_trainer():
    """Test when config has no trainer section."""
    config_data = {'other': 'data'}
    original_data = config_data.copy()
    result = remove_nsys_callback_from_config(config_data)
    assert result is None
    assert config_data == original_data


def test_remove_nsys_callback_no_callbacks():
    """Test when trainer has no callbacks."""
    config_data = {'trainer': {'other': 'setting'}}
    original_data = config_data.copy()
    result = remove_nsys_callback_from_config(config_data)
    assert result is None
    assert config_data == original_data


def test_config_to_bytes():
    """Test config conversion to normalized bytes."""
    config1 = {'b': 2, 'a': 1, 'c': {'z': 3, 'y': 4}}
    config2 = {'a': 1, 'c': {'y': 4, 'z': 3}, 'b': 2}

    # Both should produce the same normalized bytes
    bytes1 = config_to_bytes(config1)
    bytes2 = config_to_bytes(config2)

    assert bytes1 == bytes2
    assert bytes1 == b'{"a":1,"b":2,"c":{"y":4,"z":3}}'


def test_generate_experiment_id_success():
    """Test successful experiment ID generation with required fw_version."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create configs directory and config file
        configs_dir = os.path.join(temp_dir, 'configs')
        os.makedirs(configs_dir)

        config_data = {
            'trainer': {
                'callbacks': [
                    {'_target_': 'nemo.utils.exp_manager.TimingCallback'},
                    {
                        '_target_': 'nemo.lightning.pytorch.callbacks.nsys.NsysCallback',
                        'start_step': 45,
                        'end_step': 50,
                    },
                ]
            },
            'model': {'hidden_size': 1024},
        }

        config_file_path = os.path.join(configs_dir, 'test_config.yaml')
        with open(config_file_path, 'w') as f:
            yaml.dump(config_data, f)

        experiment_id = generate_experiment_id(temp_dir, fw_version='25.04.01')

        # Should return a valid SHA256 hash
        assert experiment_id is not None
        assert len(experiment_id) == 64  # SHA256 hex length
        assert all(c in '0123456789abcdef' for c in experiment_id)


def test_generate_experiment_id_byte_concatenation():
    """Test that the byte concatenation approach works correctly."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create configs directory and config file
        configs_dir = os.path.join(temp_dir, 'configs')
        os.makedirs(configs_dir)

        config_data = {
            'trainer': {'callbacks': [{'_target_': 'nemo.utils.exp_manager.TimingCallback'}]},
            'model': {'hidden_size': 1024},
        }

        config_file_path = os.path.join(configs_dir, 'test_config.yaml')
        with open(config_file_path, 'w') as f:
            yaml.dump(config_data, f)

        # Test that the byte concatenation produces different results for different fw_versions
        experiment_id_1 = generate_experiment_id(temp_dir, fw_version='25.04.01')
        experiment_id_2 = generate_experiment_id(temp_dir, fw_version='25.05.01')

        # Should return valid SHA256 hashes that are different
        assert experiment_id_1 is not None
        assert experiment_id_2 is not None
        assert len(experiment_id_1) == 64  # SHA256 hex length
        assert len(experiment_id_2) == 64  # SHA256 hex length
        assert all(c in '0123456789abcdef' for c in experiment_id_1)
        assert all(c in '0123456789abcdef' for c in experiment_id_2)
        assert experiment_id_1 != experiment_id_2


def test_generate_experiment_id_no_config():
    """Test experiment ID generation when config file doesn't exist."""
    with tempfile.TemporaryDirectory() as temp_dir:
        experiment_id = generate_experiment_id(temp_dir, fw_version='25.04.01')
        assert experiment_id is None


def test_generate_experiment_id_consistency():
    """Test that same config produces same experiment ID."""
    config_data = {
        'trainer': {
            'callbacks': [
                {'_target_': 'nemo.utils.exp_manager.TimingCallback'},
                {'_target_': 'nemo.lightning.pytorch.callbacks.nsys.NsysCallback', 'start_step': 45},
            ]
        },
        'model': {'size': 'large'},
    }

    experiment_ids = []

    for _ in range(2):
        with tempfile.TemporaryDirectory() as temp_dir:
            configs_dir = os.path.join(temp_dir, 'configs')
            os.makedirs(configs_dir)

            config_file_path = os.path.join(configs_dir, 'test_config.yaml')
            with open(config_file_path, 'w') as f:
                yaml.dump(config_data, f)

            experiment_id = generate_experiment_id(temp_dir, fw_version='25.04.01')
            experiment_ids.append(experiment_id)

    # Both should be the same
    assert experiment_ids[0] == experiment_ids[1]


def test_generate_experiment_id_fw_version_affects_hash():
    """Test that different fw_versions produce different experiment IDs."""
    config_data = {
        'trainer': {'callbacks': [{'_target_': 'nemo.utils.exp_manager.TimingCallback'}]},
        'model': {'size': 'large'},
    }

    experiment_ids = []

    for fw_version in ['25.04.01', '25.05.01']:
        with tempfile.TemporaryDirectory() as temp_dir:
            configs_dir = os.path.join(temp_dir, 'configs')
            os.makedirs(configs_dir)

            config_file_path = os.path.join(configs_dir, 'test_config.yaml')
            with open(config_file_path, 'w') as f:
                yaml.dump(config_data, f)

            experiment_id = generate_experiment_id(temp_dir, fw_version=fw_version)
            experiment_ids.append(experiment_id)

    # Different fw_versions should produce different hashes
    assert experiment_ids[0] != experiment_ids[1]


def test_generate_experiment_id_nsys_removal():
    """Test that NsysCallback removal affects the hash as expected."""
    base_config = {
        'trainer': {'callbacks': [{'_target_': 'nemo.utils.exp_manager.TimingCallback'}]},
        'model': {'size': 'large'},
    }

    config_with_nsys = {
        'trainer': {
            'callbacks': [
                {'_target_': 'nemo.utils.exp_manager.TimingCallback'},
                {'_target_': 'nemo.lightning.pytorch.callbacks.nsys.NsysCallback', 'start_step': 45, 'end_step': 50},
            ]
        },
        'model': {'size': 'large'},
    }

    experiment_ids = []

    for config_data in [base_config, config_with_nsys]:
        with tempfile.TemporaryDirectory() as temp_dir:
            configs_dir = os.path.join(temp_dir, 'configs')
            os.makedirs(configs_dir)

            config_file_path = os.path.join(configs_dir, 'test_config.yaml')
            with open(config_file_path, 'w') as f:
                yaml.dump(config_data, f)

            experiment_id = generate_experiment_id(temp_dir, fw_version='25.04.01')
            experiment_ids.append(experiment_id)

    # Both should produce the same hash since NsysCallback is removed
    assert experiment_ids[0] == experiment_ids[1]


def test_resolve_container_images_simple_list():
    """Test resolving images from a simple list of strings."""
    images_field = ['nvcr.io#nvidia/nemo:25.04.01', 'nvcr.io#nvidia/pytorch:24.12-py3']
    result = resolve_container_images(images_field, 'h100')
    assert result == ['nvcr.io#nvidia/nemo:25.04.01', 'nvcr.io#nvidia/pytorch:24.12-py3']


def test_resolve_container_images_dict_with_url():
    """Test resolving images from a list of dicts with 'url' key."""
    images_field = [
        {'url': 'nvcr.io#nvidia/nemo:25.04.01', 'name': 'my-custom-name.sqsh'},
        {'url': 'nvcr.io#nvidia/pytorch:24.12-py3'},
    ]
    result = resolve_container_images(images_field, 'h100')
    assert result == ['nvcr.io#nvidia/nemo:25.04.01', 'nvcr.io#nvidia/pytorch:24.12-py3']


def test_resolve_container_images_by_gpu_specific_match():
    """Test resolving images with by_gpu structure when GPU type matches."""
    images_field = {
        'by_gpu': {
            'h100': ['nvcr.io#nvidia/nemo:25.01'],
            'gb200': ['nvcr.io#nvidia/nemo:25.05'],
            'default': ['nvcr.io#nvidia/nemo:25.07.01'],
        }
    }
    result = resolve_container_images(images_field, 'h100')
    assert result == ['nvcr.io#nvidia/nemo:25.01']

    result = resolve_container_images(images_field, 'gb200')
    assert result == ['nvcr.io#nvidia/nemo:25.05']


def test_resolve_container_images_by_gpu_default_fallback():
    """Test resolving images with by_gpu structure falling back to default."""
    images_field = {
        'by_gpu': {
            'h100': ['nvcr.io#nvidia/nemo:25.01'],
            'gb200': ['nvcr.io#nvidia/nemo:25.05'],
            'default': ['nvcr.io#nvidia/nemo:25.07.01'],
        }
    }
    # b200 not in the dict, should fall back to default
    result = resolve_container_images(images_field, 'b200')
    assert result == ['nvcr.io#nvidia/nemo:25.07.01']


def test_resolve_container_images_by_gpu_no_default():
    """Test resolving images with by_gpu structure when no match and no default."""
    images_field = {'by_gpu': {'h100': ['nvcr.io#nvidia/nemo:25.01'], 'gb200': ['nvcr.io#nvidia/nemo:25.05']}}
    # b200 not in the dict and no default key
    result = resolve_container_images(images_field, 'b200')
    assert result == []


def test_resolve_container_images_by_gpu_with_dict_items():
    """Test resolving images with by_gpu structure containing dict items."""
    images_field = {
        'by_gpu': {
            'h100': [{'url': 'nvcr.io#nvidia/nemo:25.01', 'name': 'nemo-h100.sqsh'}],
            'default': [{'url': 'nvcr.io#nvidia/nemo:25.07.01'}],
        }
    }
    result = resolve_container_images(images_field, 'h100')
    assert result == ['nvcr.io#nvidia/nemo:25.01']

    result = resolve_container_images(images_field, 'b200')
    assert result == ['nvcr.io#nvidia/nemo:25.07.01']


def test_resolve_container_images_empty_input():
    """Test resolving images with empty/None input."""
    assert resolve_container_images(None, 'h100') == []
    assert resolve_container_images([], 'h100') == []
    assert resolve_container_images({}, 'h100') == []


def test_resolve_container_images_mixed_list():
    """Test resolving images from a list with mixed string and dict items."""
    images_field = [
        'nvcr.io#nvidia/nemo:25.04.01',
        {'url': 'nvcr.io#nvidia/pytorch:24.12-py3', 'name': 'custom.sqsh'},
    ]
    result = resolve_container_images(images_field, 'h100')
    assert result == ['nvcr.io#nvidia/nemo:25.04.01', 'nvcr.io#nvidia/pytorch:24.12-py3']


@pytest.mark.parametrize(
    ('env_submitter', 'expected'),
    [
        (' env-user ', 'env-user'),
        ('', 'ci-user'),
        ('  ', 'ci-user'),
        (None, 'ci-user'),
    ],
)
def test_create_llmb_config_submitter(
    temp_repo, mock_cluster_config, mock_workloads, monkeypatch, env_submitter, expected
):
    monkeypatch.setenv('GITLAB_USER_LOGIN', 'ci-user')
    if env_submitter is None:
        monkeypatch.delenv('LLMB_SUBMITTER', raising=False)
    else:
        monkeypatch.setenv('LLMB_SUBMITTER', env_submitter)

    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8)
    path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert path is not None
    with open(path) as f:
        assert yaml.safe_load(f)['run']['user'] == expected


def test_create_llmb_config_includes_experiment_id(temp_repo, mock_cluster_config, mock_workloads):
    """Test that create_llmb_config includes experiment_id in run metadata."""
    create_experiment_config(temp_repo)

    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None
    assert os.path.exists(config_file_path)

    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify experiment_id is present and is a valid SHA256 hash
    experiment_id = llmb_config_data['run']['experiment_id']
    assert experiment_id is not None
    assert len(experiment_id) == 64
    assert all(c in '0123456789abcdef' for c in experiment_id)


def test_create_llmb_config_no_experiment_config(temp_repo, mock_cluster_config, mock_workloads):
    """Test create_llmb_config when experiment config is not found."""
    # No experiment config created - should result in experiment_id being None
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None
    assert os.path.exists(config_file_path)

    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # experiment_id should be None when config is not found
    assert llmb_config_data['run']['experiment_id'] is None


def test_create_llmb_config_with_model_attribute(temp_repo, mock_cluster_config):
    """Test that general.model attribute is used for model_name when present."""
    # Create workloads with model attribute different from workload
    workloads = {
        'test_workload': {
            'metadata': {
                'general': {
                    'framework': 'nemo2',
                    'gsw_version': '25.07',
                    'model': 'llama3',  # Override model name
                },
                'container': {'images': ['nvcr.io#nvidia/nemo:25.04.01']},
            },
            'workload': 'llama3.3',  # Different from model
            'workload_type': 'pretrain',
            'synthetic_dataset': True,
        }
    }

    task = WorkloadTask(workload_key="test_workload", model_size="70b", dtype="fp8", scale=64, profile=False)
    config_file_path = create_llmb_config(task, "55555", temp_repo, mock_cluster_config, workloads)

    assert config_file_path is not None
    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify model_name uses the 'model' attribute instead of 'workload'
    assert llmb_config_data['workload']['model']['name'] == 'llama3'


def test_create_llmb_config_without_model_attribute(temp_repo, mock_cluster_config):
    """Test that workload is used for model_name when general.model is not present."""
    # Create workloads WITHOUT model attribute - should fall back to workload
    workloads = {
        'test_workload': {
            'metadata': {
                'general': {
                    'framework': 'nemo2',
                    'gsw_version': '25.07',
                    # No 'model' attribute here
                },
                'container': {'images': ['nvcr.io#nvidia/nemo:25.04.01']},
            },
            'workload': 'llama3.1',
            'workload_type': 'pretrain',
            'synthetic_dataset': True,
        }
    }

    task = WorkloadTask(workload_key="test_workload", model_size="405b", dtype="bf16", scale=512, profile=False)
    config_file_path = create_llmb_config(task, "66666", temp_repo, mock_cluster_config, workloads)

    assert config_file_path is not None
    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify model_name falls back to 'workload'
    assert llmb_config_data['workload']['model']['name'] == 'llama3.1'


def test_create_llmb_config_with_by_gpu_images(temp_repo, cluster_config_factory):
    """Test create_llmb_config with by_gpu image structure."""
    create_experiment_config(temp_repo)

    # Override only gpu_type for this scenario.
    config = cluster_config_factory({'launcher': {'gpu_type': 'gb200', 'cluster_name': 'test_cluster'}})

    # Create workloads with by_gpu image structure
    workloads = {
        'test_workload': {
            'metadata': {
                'general': {'framework': 'nemo2', 'gsw_version': '25.10'},
                'container': {
                    'images': {
                        'by_gpu': {
                            'default': ['nvcr.io#nvidia/nemo:25.09'],
                            'gb200': ['nvcr.io#nvidia/nemo:25.07.01'],
                            'b200': ['nvcr.io#nvidia/nemo:25.07.01'],
                        }
                    }
                },
            },
            'workload': 'nemotron4',
            'workload_type': 'pretrain',
            'synthetic_dataset': True,
        }
    }

    task = WorkloadTask(workload_key="test_workload", model_size="340b", dtype="bf16", scale=256, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, config, workloads)

    assert config_file_path is not None
    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify resolved images for gb200
    assert llmb_config_data['containers']['images'] == ['nvcr.io#nvidia/nemo:25.07.01']
    assert llmb_config_data['workload']['fw_version'] == '25.07.01'
    assert llmb_config_data['run']['experiment_id'] is not None


def test_create_llmb_config_with_by_gpu_images_default_fallback(temp_repo, mock_cluster_config):
    """Test create_llmb_config with by_gpu falling back to default."""
    # Create workloads with by_gpu structure (h100 not in list, should use default)
    workloads = {
        'test_workload': {
            'metadata': {
                'general': {'framework': 'nemo2', 'gsw_version': '25.10'},
                'container': {
                    'images': {
                        'by_gpu': {
                            'default': ['nvcr.io#nvidia/nemo:25.09'],
                            'gb200': ['nvcr.io#nvidia/nemo:25.07.01'],
                            'b200': ['nvcr.io#nvidia/nemo:25.07.01'],
                        }
                    }
                },
            },
            'workload': 'nemotron4',
            'workload_type': 'pretrain',
            'synthetic_dataset': True,
        }
    }

    task = WorkloadTask(workload_key="test_workload", model_size="340b", dtype="bf16", scale=256, profile=False)
    config_file_path = create_llmb_config(task, "12346", temp_repo, mock_cluster_config, workloads)

    assert config_file_path is not None
    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify it used the default image for h100
    assert llmb_config_data['containers']['images'] == ['nvcr.io#nvidia/nemo:25.09']
    assert llmb_config_data['workload']['fw_version'] == '25.09'


def test_create_llmb_config_with_proxy_true(temp_repo, mock_cluster_config, mock_workloads):
    """Test that create_llmb_config includes proxy: true in workload metadata."""
    create_experiment_config(temp_repo)

    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False, proxy=True)
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None
    assert os.path.exists(config_file_path)

    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify workload.proxy is true
    assert llmb_config_data['workload']['proxy'] is True


def test_create_llmb_config_with_proxy_false(temp_repo, mock_cluster_config, mock_workloads):
    """Test that create_llmb_config includes proxy: false in workload metadata."""
    create_experiment_config(temp_repo)

    task = WorkloadTask(
        workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False, proxy=False
    )
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None
    assert os.path.exists(config_file_path)

    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    # Verify workload.proxy is false
    assert llmb_config_data['workload']['proxy'] is False


def test_create_llmb_config_includes_mbridge_args(temp_repo, mock_cluster_config, mock_workloads):
    """Persist raw MBridge arguments for debugging and reproducibility."""
    create_experiment_config(temp_repo)

    task = WorkloadTask(
        workload_key="test_workload",
        model_size="1b",
        dtype="bf16",
        scale=8,
        mbridge_args=("--micro_batch_size=2", "model.hidden_size=4096"),
    )
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None
    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    assert llmb_config_data['run']['mbridge_args'] == [
        '--micro_batch_size=2',
        'model.hidden_size=4096',
    ]


def test_create_llmb_config_slurm_fields(temp_repo, mock_cluster_config, mock_workloads):
    """Test that the Slurm section contains account and target partitions."""
    create_experiment_config(temp_repo)

    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)

    assert config_file_path is not None

    with open(config_file_path, 'r') as f:
        llmb_config_data = yaml.safe_load(f)

    assert llmb_config_data['slurm']['account'] == 'test_account'
    assert llmb_config_data['slurm']['gpu_partition'] == 'test_partition'
    assert 'gpus_per_node' not in llmb_config_data['run']
    assert llmb_config_data['run']['llmb_install'] == '/test/llmb_install'
    assert llmb_config_data['run']['llmb_repo'] == temp_repo


def test_create_llmb_config_records_submitted_account(temp_repo, mock_cluster_config, mock_workloads):
    create_experiment_config(temp_repo)

    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(
        task, "12345", temp_repo, mock_cluster_config, mock_workloads, submission_env={'SBATCH_ACCOUNT': 'cpu_account'}
    )

    with open(config_file_path, 'r') as f:
        assert yaml.safe_load(f)['slurm']['account'] == 'cpu_account'


def test_create_llmb_config_cluster_info_nvlink_fields(temp_repo, cluster_config_factory, mock_workloads):
    config = cluster_config_factory(
        {
            "launcher": {
                "gpu_type": "gb200",
                "llmb_install": "/test/llmb_install",
                "llmb_repo": temp_repo,
                "cluster_name": "test_cluster",
            },
            "nvl_domain": 72,
            "nvl_block_sizes": [18],
        }
    )
    create_experiment_config(temp_repo)
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, config, mock_workloads)
    with open(config_file_path, 'r') as f:
        cluster = yaml.safe_load(f)['cluster']
    assert cluster['nvl_domain'] == 72
    assert cluster['nvl_block_sizes'] == [18]


def test_create_llmb_config_omits_unset_nvlink_fields(temp_repo, mock_cluster_config, mock_workloads):
    create_experiment_config(temp_repo)
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)
    config_file_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)
    with open(config_file_path, 'r') as f:
        cluster = yaml.safe_load(f)['cluster']
    assert 'nvl_domain' not in cluster
    assert 'nvl_block_sizes' not in cluster


def test_create_llmb_config_requires_cluster_name_on_slurm(temp_repo, cluster_config_factory, mock_workloads):
    """On Slurm a missing cluster name must refuse the run, not silently skip submission."""
    config = cluster_config_factory(
        {
            'launcher': {
                'llmb_install': '/test/llmb_install',
                'cluster_name': None,
                'gpu_type': 'h100',
                'llmb_repo': temp_repo,
            }
        }
    )
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)

    with (
        patch('llmb_run.run_config.get_cluster_name', return_value=None),
        patch('llmb_run.run_config._internal_modules_available', return_value=True),
    ):
        assert create_llmb_config(task, "12345", temp_repo, config, mock_workloads) is None


def test_create_llmb_config_allows_missing_cluster_name_without_internal_modules(
    temp_repo, cluster_config_factory, mock_workloads
):
    config = cluster_config_factory(
        {
            'launcher': {
                'llmb_install': '/test/llmb_install',
                'cluster_name': None,
                'gpu_type': 'h100',
                'llmb_repo': temp_repo,
            }
        }
    )
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)

    with (
        patch('llmb_run.run_config.get_cluster_name', return_value=None),
        patch('llmb_run.run_config._internal_modules_available', return_value=False),
    ):
        config_file_path = create_llmb_config(task, "12345", temp_repo, config, mock_workloads)

    with open(config_file_path, 'r') as f:
        assert 'name' not in yaml.safe_load(f)['cluster']


def test_create_llmb_config_allows_missing_cluster_name_on_kubernetes(
    temp_repo, cluster_config_factory, mock_workloads
):
    """A Kubernetes install has no Slurm cluster name; the run must proceed."""
    config = cluster_config_factory(
        {
            'launcher': {
                'llmb_install': '/test/llmb_install',
                'cluster_name': None,
                'gpu_type': 'gb300',
                'llmb_repo': temp_repo,
            },
            'execution_target': 'kubernetes',
            'kubernetes': {'namespace': 'ns'},
        }
    )
    task = WorkloadTask(workload_key="test_workload", model_size="1b", dtype="bf16", scale=8, profile=False)

    with patch('llmb_run.run_config.get_cluster_name', side_effect=AssertionError('Kubernetes must not probe Slurm')):
        config_file_path = create_llmb_config(task, "12345", temp_repo, config, mock_workloads)

    assert config_file_path is not None


def test_create_llmb_config_emits_v2_kubernetes_metadata(temp_repo, cluster_config_factory, mock_workloads):
    """Write target-specific Kubernetes metadata from the actual NVCre submission environment."""
    config = cluster_config_factory(
        {
            "launcher": {
                "llmb_install": "/test/llmb_install",
                "llmb_repo": temp_repo,
                "gpu_type": "gb300",
                "cluster_name": None,
            },
            "execution_target": "kubernetes",
            "kubernetes": {
                "namespace": "cluster-default",
                "image_pull_secrets": ["configured-secret", "unused-secret"],
                "workdir_pvc": "configured-pvc",
                "node_selector_json": '{"pool": "configured"}',
                "timeout_per_job": "30m",
                "gang_scheduler_name": "configured-scheduler",
                "hf_token_secret_name": "hf-auth",
                "hf_token_secret_key": "token",
            },
        }
    )
    task = WorkloadTask(
        workload_key="test_workload",
        model_size="1b",
        dtype="bf16",
        scale=8,
        profile=True,
        proxy=True,
        env_overrides={"RUN_MODE": "debug"},
        model_overrides={"tp": 2},
        mbridge_args=("--micro_batch_size=2",),
    )
    registry = {
        "submission": {
            "workloadrun_name": "train-run-001",
            "job_dir": temp_repo,
        }
    }
    with open(os.path.join(temp_repo, ".nvcre_jobs.json"), "w") as f:
        import json

        json.dump(registry, f)

    submitted_at = datetime(2026, 11, 12, 10, 0, tzinfo=timezone.utc)
    submission_env = {
        "NVCRE_NAMESPACE": "submitted-ns",
        "NVCRE_IMAGE_PULL_SECRET": "selected-secret",
        "NVCRE_WORKDIR_PVC": "submitted-pvc",
        "NVCRE_NODE_SELECTOR_JSON": '{"pool": "gb300", "rack": "r1"}',
        "NVCRE_TIMEOUT_PER_JOB": "12h",
        "NVCRE_GANG_SCHEDULER_NAME": "submitted-scheduler",
        "NVCRE_HF_TOKEN_SECRET_NAME": "submitted-hf-auth",
        "NVCRE_HF_TOKEN_SECRET_KEY": "hf-token",
        "HF_TOKEN": "must-not-be-archived",
        "NVCRE_API_TOKEN": "must-not-be-archived",
    }

    with patch("llmb_run.run_config.get_cluster_name", side_effect=AssertionError("must not probe Slurm")):
        config_path = create_llmb_config(
            task,
            "1794477600000000",
            temp_repo,
            config,
            mock_workloads,
            submission_env=submission_env,
            submitted_at=submitted_at,
        )

    assert config_path is not None
    with open(config_path) as f:
        result = yaml.safe_load(f)

    assert result["schema_version"] == 2
    assert result["execution_target"] == "kubernetes"
    assert "job_info" not in result and "slurm" not in result
    assert result["run"]["id"] == "1794477600000000"
    assert result["run"]["scale"] == 8
    assert result["run"]["gpu_type"] == "gb300"
    assert result["run"]["submitted_at"] == "2026-11-12T10:00:00Z"
    assert result["run"]["env_overrides"] == {"RUN_MODE": "debug"}
    assert result["run"]["mbridge_args"] == ["--micro_batch_size=2"]
    assert result["workload"]["proxy"] is True
    assert result["workload"]["model"]["overrides"] == {"tp": 2}
    assert "model_overrides" not in result["workload"]
    assert "name" not in result["cluster"]
    assert result["kubernetes"] == {
        "namespace": "submitted-ns",
        "image_pull_secrets": ["selected-secret"],
        "workdir_pvc": "submitted-pvc",
        "timeout_per_job": "12h",
        "gang_scheduler_name": "submitted-scheduler",
        "hf_token_secret_name": "submitted-hf-auth",
        "hf_token_secret_key": "hf-token",
        "node_selector": {"pool": "gb300", "rack": "r1"},
        "workload_reference": {"kind": "WorkloadRun", "name": "train-run-001"},
    }
    serialized = open(config_path).read()
    assert "must-not-be-archived" not in serialized


def test_create_llmb_config_survives_malformed_kubernetes_registry(temp_repo, cluster_config_factory, mock_workloads):
    """Optional workload-reference lookup must not lose the submitted run record."""
    config = cluster_config_factory(
        {
            "launcher": {"llmb_repo": temp_repo, "cluster_name": None},
            "execution_target": "kubernetes",
            "kubernetes": {"namespace": "benchmarks"},
        }
    )
    # A malformed entry is skipped rather than aborting the lookup.
    with open(os.path.join(temp_repo, ".nvcre_jobs.json"), "w") as f:
        f.write('{"unrelated": {"job_dir": 42, "workloadrun_name": "other-run"}}')
    task = WorkloadTask("test_workload", "1b", "bf16", 8)

    config_path = create_llmb_config(task, "12345", temp_repo, config, mock_workloads)

    assert config_path is not None
    with open(config_path) as f:
        result = yaml.safe_load(f)
    assert result["schema_version"] == 2
    assert result["execution_target"] == "kubernetes"
    assert result["run"]["id"] == "12345"
    assert result["kubernetes"]["namespace"] == "benchmarks"
    assert "workload_reference" not in result["kubernetes"]


def test_create_llmb_config_only_records_explicit_gpus_per_node_override(
    temp_repo, mock_cluster_config, mock_workloads
):
    task = WorkloadTask(
        workload_key="test_workload",
        model_size="1b",
        dtype="bf16",
        scale=8,
        profile=False,
        env_overrides={"GPUS_PER_NODE": "4"},
    )
    config_path = create_llmb_config(
        task,
        "12345",
        temp_repo,
        mock_cluster_config,
        mock_workloads,
        submission_env={"GPUS_PER_NODE": "4"},
    )
    with open(config_path) as f:
        result = yaml.safe_load(f)
    assert result["run"]["gpus_per_node"] == 4


def test_create_llmb_config_emits_complete_slurm_v2_contract(temp_repo, mock_cluster_config, mock_workloads):
    task = WorkloadTask(
        workload_key="test_workload",
        model_size="1b",
        dtype="bf16",
        scale=8,
        profile=True,
        proxy=True,
        env_overrides={"DEBUG": "true"},
        model_overrides={"tp": 2},
        mbridge_args=("--micro_batch_size=2",),
    )
    config_path = create_llmb_config(task, "12345", temp_repo, mock_cluster_config, mock_workloads)
    with open(config_path) as f:
        result = yaml.safe_load(f)

    assert result["schema_version"] == 2
    assert result["execution_target"] == "slurm"
    assert set(result) == {"schema_version", "execution_target", "run", "workload", "cluster", "containers", "slurm"}
    assert result["run"]["id"] == "12345"
    assert result["run"]["scale"] == 8
    assert result["run"]["gpu_type"] == "h100"
    assert result["run"]["profile_enabled"] is True
    assert result["run"]["env_overrides"] == {"DEBUG": "true"}
    assert result["run"]["mbridge_args"] == ["--micro_batch_size=2"]
    assert result["workload"]["model"] == {"name": "test_model", "size": "1b", "overrides": {"tp": 2}}
    assert result["workload"]["proxy"] is True
    assert result["workload"]["model"]["overrides"] == {"tp": 2}
    assert "model_overrides" not in result["workload"]
    assert result["cluster"]["name"] == "test_cluster"
    assert "gpus_per_node" not in result["cluster"]
    assert result["slurm"] == {
        "job_id": "12345",
        "account": "test_account",
        "gpu_partition": "test_partition",
        "cpu_partition": "test_partition",
    }
    assert result["run"]["submitted_at"].endswith("Z")
    assert datetime.fromisoformat(result["run"]["submitted_at"]).utcoffset() == timezone.utc.utcoffset(None)


def test_normalize_legacy_model_overrides_without_modifying_input():
    legacy = {"job_config": {"model_overrides": {"tp": 2}}}

    result = normalize_run_metadata(legacy)

    assert result["workload"]["model"]["overrides"] == {"tp": 2}
    assert "model_overrides" not in result["workload"]
    assert legacy == {"job_config": {"model_overrides": {"tp": 2}}}


@pytest.mark.parametrize("target", ["slurm", "kubernetes"])
@pytest.mark.parametrize("override_gpus_per_node", [False, True])
def test_create_llmb_config_readable_key_order(
    temp_repo, cluster_config_factory, mock_workloads, target, override_gpus_per_node, monkeypatch
):
    monkeypatch.delenv("GPUS_PER_NODE", raising=False)
    config = cluster_config_factory(
        {
            "launcher": {"llmb_repo": temp_repo, "cluster_name": "test-cluster"},
            "execution_target": target,
            **({"kubernetes": {"namespace": "benchmarks"}} if target == "kubernetes" else {}),
        }
    )
    task = WorkloadTask(
        "test_workload",
        "1b",
        "bf16",
        8,
        env_overrides={"GPUS_PER_NODE": "4"} if override_gpus_per_node else {},
    )
    config_path = create_llmb_config(
        task,
        "12345",
        temp_repo,
        config,
        mock_workloads,
        submission_env={"GPUS_PER_NODE": "4" if override_gpus_per_node else "8"},
    )
    with open(config_path) as f:
        result = yaml.safe_load(f)

    assert list(result) == ["schema_version", "execution_target", "run", "workload", "cluster", target, "containers"]
    assert list(result["run"]) == [
        "id",
        "experiment_id",
        "submitted_at",
        "user",
        "launcher_type",
        "gpu_type",
        "scale",
        *(["gpus_per_node"] if override_gpus_per_node else []),
        "profile_enabled",
        "llmb_install",
        "llmb_repo",
        "env_overrides",
        "mbridge_args",
    ]
    assert list(result["workload"]) == [
        "type",
        "framework",
        "fw_version",
        "llmb_version",
        "model",
        "dtype",
        "synthetic_dataset",
        "proxy",
        "strong_scaling",
    ]
    assert list(result["workload"]["model"]) == ["name", "size", "overrides"]
