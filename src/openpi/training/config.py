"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.openvitac_policy as openvitac_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Multi-task training: several LeRobot datasets concatenated into one. `repo_id` then only names the assets
    # directory (normalization stats, computed over the union). Each sample carries `dataset_index` (position here).
    repo_ids: Sequence[str] = ()
    # With `repo_ids`: draw every dataset equally often instead of in proportion to its number of frames.
    balance_datasets: bool = False
    # With `balance_datasets`: relative sampling weight per dataset (default: equal).
    dataset_weights: Sequence[float] = ()

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotOpenViTacDataConfig(DataConfigFactory):
    """OpenViTac sim/real data converted by examples/openvitac/convert_openvitac.py.

    tactile_mode=None trains vision-only pi0.5; otherwise frozen AnyTouch2 tokens (cached) are fed to the model.
    """

    tactile_mode: str | None = None
    anytouch2_checkpoint: str = "checkpoint-4frames.pth"
    repeat_current_frame: bool = False
    # Multi-task: the datasets trained together (`repo_id` then names the assets directory only), and whether every
    # task is drawn equally often.
    repo_ids: tuple[str, ...] = ()
    balance_datasets: bool = True
    # Train on joint deltas relative to the current state (gripper stays absolute); the server converts back, so the
    # client always receives absolute joint targets.
    delta_joint_actions: bool = True
    # With `repo_ids` and `balance_datasets`: relative sampling weight per dataset (default: equal).
    dataset_weights: tuple[float, ...] = ()
    # Per-frame tactile event labels for the tactile event head (`tactile/event_<name>.npy` next to the AnyTouch2
    # cache; datasets without the file get label 0, see OpenViTacInputs.event_cache). None -> no labels.
    event_name: str | None = None
    # Event label for datasets without an event file (the scripted demonstrations): 0 = "no event" (right for onset
    # failure events, which never happen in the demos), -1 = unknown/masked (needed for dense labels).
    event_default: float = 0.0
    # Touch-based contact detector (src/openpi/tactile/contact_probes/<task>.npz) that sets the per-frame `contact`
    # gate of the contact-only augmentations (Pi0Config.vision_view_drop_prob). None -> contact cache / always 1.
    contact_probe: str | None = None

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack = {
            "observation/image": "image",
            "observation/wrist_image": "wrist_image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
        cache = None
        contact_cache = None
        event_cache = None
        # Vision-only models with a touch contact gate (camera dropout control) read the AnyTouch2 cache for the gate only.
        if self.tactile_mode is not None or self.contact_probe:
            repack["observation/tactile_index"] = "index"
            if self.repo_ids:  # one AnyTouch2 cache per dataset, chosen by the sample's dataset_index
                repack["observation/tactile_dataset"] = "dataset_index"
                cache = tuple(
                    openvitac_policy.default_tactile_cache(r, self.anytouch2_checkpoint) for r in self.repo_ids
                )
            else:
                cache = openvitac_policy.default_tactile_cache(self.repo_id, self.anytouch2_checkpoint)
                contact_cache = openvitac_policy.default_contact_cache(self.repo_id, self.anytouch2_checkpoint)
            if self.event_name is not None:
                event_cache = tuple(
                    openvitac_policy.default_event_cache(r, self.event_name) for r in (self.repo_ids or (self.repo_id,))
                )
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(repack)])
        data_transforms = _transforms.Group(
            inputs=[
                openvitac_policy.OpenViTacInputs(
                    model_type=model_config.model_type,
                    tactile_mode=self.tactile_mode,
                    tactile_cache=cache,
                    anytouch2_checkpoint=self.anytouch2_checkpoint,
                    repeat_current_frame=self.repeat_current_frame,
                    contact_cache=contact_cache,
                    event_cache=event_cache,
                    event_default=self.event_default,
                    contact_probe=self.contact_probe,
                    contact_probe_mode="cls_pool2",
                )
            ],
            outputs=[openvitac_policy.OpenViTacOutputs()],
        )
        if self.delta_joint_actions:
            mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(mask)],
                outputs=[_transforms.AbsoluteActions(mask)],
            )
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            repo_ids=self.repo_ids,
            balance_datasets=self.balance_datasets and bool(self.repo_ids),
            dataset_weights=self.dataset_weights,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of micro-batches the global batch is split into (gradient accumulation). The effective batch for each
    # optimizer update is still `batch_size`; per-step activation memory scales with batch_size / grad_accum_steps.
    grad_accum_steps: int = 1
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")

# ---------------------------------------------------------------------------------------------------------------------
# OpenViTac: pi0.5 (vision only) and pi0.5 + AnyTouch2 (OpenVTLA-style token concat) baselines.
# Paper recipe: single-task, 100 sim demos, 20k steps, global batch 64, final checkpoint. Here: LoRA (24 GB GPU) with
# gradient accumulation to reach batch 64.
# ---------------------------------------------------------------------------------------------------------------------
OPENVITAC_TASKS = ("insert_USB", "grasp_chip", "gear_assembly", "empty_can_selection", "hardness_classify")


def _openvitac_config(
    name: str,
    task: str,
    *,
    tasks: tuple[str, ...] = (),
    tactile_mode: str | None,
    action_horizon: int = 50,
    repeat_current_frame: bool = False,
    tactile_projector: str = "mlp",
    tactile_margin_weight: float = 0.0,
    tactile_margin_base: float = 0.1,
    tactile_neg_mode: str = "batch_far",
    tactile_dref_pct: float = 50.0,
    vision_feature_noise_std: float = 0.0,
    vision_feature_mask_prob: float = 0.0,
    tactile_align_weight: float = 0.0,
    tactile_align_temp: float = 0.1,
) -> TrainConfig:
    from openpi.tactile import anytouch2 as _at2

    tokens = 0 if tactile_mode is None else 2 * _at2.TOKEN_MODES[tactile_mode]
    model = pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=action_horizon,
        discrete_state_input=False,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        tactile_tokens=tokens,
        tactile_projector=tactile_projector,
        tactile_margin_weight=tactile_margin_weight,
        tactile_margin_base=tactile_margin_base,
        tactile_neg_mode=tactile_neg_mode,
        tactile_dref_pct=tactile_dref_pct,
        vision_feature_noise_std=vision_feature_noise_std,
        vision_feature_mask_prob=vision_feature_mask_prob,
        tactile_align_weight=tactile_align_weight,
        tactile_align_temp=tactile_align_temp,
    )
    return TrainConfig(
        name=name,
        project_name="tactile_base",
        model=model,
        data=LeRobotOpenViTacDataConfig(
            repo_id=f"openvitac/{task}_gelsight" if not tasks else f"openvitac/{task}",
            repo_ids=tuple(f"openvitac/{t}_gelsight" for t in tasks),
            base_config=DataConfig(prompt_from_task=True),
            tactile_mode=tactile_mode,
            repeat_current_frame=repeat_current_frame,
        ),
        batch_size=64,
        grad_accum_steps=4,
        num_train_steps=20_000,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1_000, peak_lr=5e-5, decay_steps=20_000, decay_lr=5e-6),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        freeze_filter=model.get_freeze_filter(),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        save_interval=2_000,
        keep_period=10_000,
        log_interval=50,
        num_workers=8,
    )


for _task in OPENVITAC_TASKS:
    _CONFIGS.append(_openvitac_config(f"pi05_vision_{_task}", _task, tactile_mode=None))
    _CONFIGS.append(_openvitac_config(f"openvtla_{_task}", _task, tactile_mode="cls_pool2"))
_CONFIGS.append(_openvitac_config("openvtla_debug", "debug", tactile_mode="cls_pool2"))

# Multi-task: one policy for the four main tasks, every task drawn equally often (the paper trains single-task; same
# 20k x 64 budget as one single-task run unless overridden with --num-train-steps).
OPENVITAC_MULTITASK = ("insert_USB", "grasp_chip", "gear_assembly", "empty_can_selection")
_CONFIGS.append(_openvitac_config("pi05_vision_multitask", "multitask4", tasks=OPENVITAC_MULTITASK, tactile_mode=None))
_CONFIGS.append(
    _openvitac_config("openvtla_multitask", "multitask4", tasks=OPENVITAC_MULTITASK, tactile_mode="cls_pool2")
)

# Ours = OpenVTLA (base, openvtla_<task>) + three training-only additions; same model, data and cached features:
#   (1) distance-adaptive contrastive tactile margin (negative = in-batch farthest tactile; one extra LLM forward/step),
#   (2) vision feature masking on post-SigLIP image tokens (p=0.1),
#   (3) InfoNCE alignment of pooled tactile tokens to the clean wrist-camera (eef view) tokens.
# Inference is identical to the base model.
_CONFIGS.extend(
    _openvitac_config(
        f"openvtla_{_task}_margin",
        _task,
        tactile_mode="cls_pool2",
        tactile_margin_weight=1.0,
        tactile_margin_base=0.1,
        tactile_neg_mode="batch_far",
        tactile_dref_pct=50.0,
        vision_feature_noise_std=0.0,
        vision_feature_mask_prob=0.1,
        tactile_align_weight=0.1,
        tactile_align_temp=0.1,
    )
    for _task in OPENVITAC_TASKS
)


# DAgger fine-tuning of a base OpenVTLA model (see docs/dagger.md). Data: the task's scripted demonstrations plus
# `openvitac/<task>_dagger_gelsight` (scripted-expert recoveries from failure states the base policy itself reached + its
# successful rollouts), collected with examples/openvitac/openvitac_client/policy/openpi_dagger and converted by
# examples/openvitac/convert_dagger.py. Starts from the base checkpoint and keeps its normalization stats; expected local
# layout: checkpoints/openvtla_<task>/baseline/19999 (HF yrpark/openvtla-<task>). `_event` adds the tactile event head
# trained on the task's failure-mode labels (tactile/event_<event_name>.npy).
# task -> (event label name, BCE positive weight, label for demo frames): onset failure labels are rare (weight 5) and
# never occur in the demos (0); empty_can_selection's dense "lifted can is the empty one" label is defined only in the
# DAgger data (weight 1, demos -1 = masked).
DAGGER_TASKS = {
    "insert_USB": ("jam", 5.0, 0.0),
    "gear_assembly": ("blocked", 5.0, 0.0),
    # r1+r2 labels: 11,270 empty (1) vs 1,638 heavy (0) frames -> positive weight ~0.15 balances the two classes
    "empty_can_selection": ("empty", 0.15, -1.0),
    # held chip coming down onto the plate too fast to stop before contact (onset label)
    "grasp_chip": ("impact", 5.0, 0.0),
}


def _dagger_base_ckpt(task: str) -> str:
    return f"./checkpoints/openvtla_{task}/baseline/19999"


CONTACT_PROBES = pathlib.Path(__file__).resolve().parents[1] / "tactile" / "contact_probes"


def _openvitac_dagger_config(
    name: str,
    task: str,
    *,
    event_name: str,
    tactile_event_weight: float = 0.0,
    event_pos_weight: float = 5.0,
    event_default: float = 0.0,
    dagger_weight: float = 1.0,
    dagger_repo: str | None = None,
    event_classes: int = 1,
    event_class_weights: tuple[float, ...] | None = None,
    tactile_mode: str | None = "cls_pool2",
    base_ckpt: str | None = None,
    state_token: bool = False,
    state_teacher: float = 0.5,
    vision_noise_classes: tuple[int, ...] = (),
    vision_mask_prob: float = 0.0,
    view_drop_prob: float = 0.0,
    view_drop_views: tuple[str, ...] = (),
    view_drop_one: bool = False,
    contact_cut_views: tuple[str, ...] = (),
    attn_floor_weight: float = 0.0,
    attn_floor: float = 0.04,
    moe: dict[str, Any] | None = None,  # tactile_moe_* fields of Pi0Config (docs/moe.md)
    sense_drop_prob: float = 0.0,
    tactile_prefix: bool = True,
):
    base = _openvitac_config(name, task, tactile_mode=tactile_mode, vision_feature_mask_prob=vision_mask_prob)
    dagger_repo = dagger_repo or f"openvitac/{task}_dagger_gelsight"
    model = dataclasses.replace(
        base.model,
        tactile_event_weight=tactile_event_weight,
        tactile_event_pos_weight=event_pos_weight,
        tactile_event_classes=event_classes,
        tactile_event_class_weights=event_class_weights,
        tactile_state_token=state_token,
        tactile_state_teacher=state_teacher,
        tactile_state_vision_noise_classes=vision_noise_classes,
        vision_view_drop_prob=view_drop_prob,
        vision_view_drop_views=view_drop_views,
        vision_view_drop_one=view_drop_one,
        vision_contact_cut_views=contact_cut_views,
        tactile_attn_floor_weight=attn_floor_weight,
        tactile_attn_floor=attn_floor,
        **({} if moe is None else {"tactile_moe": True, **{f"tactile_moe_{k}": v for k, v in moe.items()}}),
        sense_drop_prob=sense_drop_prob,
        tactile_prefix=tactile_prefix,
    )
    ckpt = base_ckpt or _dagger_base_ckpt(task)
    demos = f"openvitac/{task}_gelsight"
    return dataclasses.replace(
        base,
        model=model,
        freeze_filter=model.get_freeze_filter(),
        data=dataclasses.replace(
            base.data,
            repo_id=demos,  # assets id = the base model's norm stats
            repo_ids=(demos, dagger_repo),
            balance_datasets=True,
            dataset_weights=(1.0, dagger_weight),
            event_name=event_name if tactile_event_weight > 0 else None,
            event_default=event_default,
            contact_probe=str(CONTACT_PROBES / f"{task}.npz") if (view_drop_prob > 0 or attn_floor_weight > 0 or contact_cut_views or moe is not None) else None,
            assets=AssetsConfig(assets_dir=f"{ckpt}/assets", asset_id=demos),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{ckpt}/params"),
        num_train_steps=5_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200, peak_lr=2.5e-5, decay_steps=5_000, decay_lr=2.5e-6
        ),
        save_interval=1_000,
        keep_period=None,
    )


for _task, (_event, _pos_weight, _default) in DAGGER_TASKS.items():
    _CONFIGS.append(_openvitac_dagger_config(f"openvtla_{_task}_dagger", _task, event_name=_event))
    _CONFIGS.append(
        _openvitac_dagger_config(
            f"openvtla_{_task}_dagger_event",
            _task,
            event_name=_event,
            tactile_event_weight=0.1,
            event_pos_weight=_pos_weight,
            event_default=_default,
        )
    )

# gear_assembly r3: same r1+r2 rollouts, converted with the recovery's settle-delay (stationary) frames cut
# (convert_dagger.py --still-keep 3 --still-joint-eps 5e-5) -> openvitac/gear_assembly_dagger_still_gelsight. The r1/r2
# models trained on the uncut data learned to stop at the inserted pose instead of turning (docs/dagger.md).
for _suffix, _ev_weight in (("dagger_still", 0.0), ("dagger_event_still", 0.1)):
    _CONFIGS.append(
        _openvitac_dagger_config(
            f"openvtla_gear_assembly_{_suffix}",
            "gear_assembly",
            event_name="blocked",
            tactile_event_weight=_ev_weight,
            event_pos_weight=5.0,
            event_default=0.0,
            dagger_repo="openvitac/gear_assembly_dagger_still_gelsight",
        )
    )

# Event labels v2 (docs/dagger.md "event 라벨 v2"): contact states recomputed on every DAgger frame from the recorded
# privileged diagnostics (scripts/label_probe.py --save v2 -> tactile/event_v2_<name>.npy), chosen by how well touch
# alone predicts them (held-out linear probe on the frozen AnyTouch2 tokens). Multi-class labels use softmax CE with
# inverse-sqrt-frequency class weights (mean 1); demo frames have no label (event_default -1, masked).
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_insert_USB_dagger_event_v2_jam", "insert_USB", event_name="v2_jam_dense",
    tactile_event_weight=0.1, event_pos_weight=5.0, event_default=0.0))  # rim contact misaligned, on every frame
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_insert_USB_dagger_event_v2_phase", "insert_USB", event_name="v2_phase",
    tactile_event_weight=0.1, event_default=-1.0, event_classes=4,
    # free / rim_misaligned / sliding_in / inserted (58 / 8 / 23 / 11 %)
    event_class_weights=(0.53, 1.42, 0.84, 1.21)))
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_grasp_chip_dagger_event_v2_phase5", "grasp_chip", event_name="v2_phase5",
    tactile_event_weight=0.1, event_default=-1.0, event_classes=5,
    # not_held / held_in_air / held_on_plate / released_on_plate / held_squeezed (17 / 61 / 10 / 9 / 3 %)
    event_class_weights=(0.75, 0.40, 1.00, 1.02, 1.83)))

# gear_assembly r5 (contact-state contrast, docs/dagger.md "r5"): r1+r2 (stationary frames cut) + r5 rollouts in one
# dataset openvitac/gear_assembly_dagger_r5_gelsight, label tactile/event_v2_contact.npy (0 not held / 1 held in air /
# 2 held, blocked on the teeth / 3 held, seated; -1 unknown). All four conditions use exactly the same data:
#   dagger_r5          BC only (control: more data)
#   vision_dagger_r5   vision-only pi0.5 from the pi05_vision base (control: no touch)
#   dagger_event_r5    + 4-class tactile event head
#   dagger_state_r5    + event head, action conditioned on the predicted contact state (one prefix token), and image
#                      tokens dropped (p=0.5) on blocked/seated frames in training so the cameras cannot decide there
_R5 = "openvitac/gear_assembly_dagger_r5_gelsight"
_R5_W = (1.43, 1.04, 0.67, 0.87)  # inverse-sqrt class frequency (mean 1) of the converted r5 labels (10 / 19 / 45 / 27 %)
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_gear_assembly_dagger_r5", "gear_assembly", event_name="v2_contact", dagger_repo=_R5))
_CONFIGS.append(_openvitac_dagger_config(
    "pi05_vision_gear_assembly_dagger_r5", "gear_assembly", event_name="v2_contact", dagger_repo=_R5,
    tactile_mode=None, base_ckpt="./checkpoints/pi05_vision_gear_assembly/baseline/19999"))
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_gear_assembly_dagger_event_r5", "gear_assembly", event_name="v2_contact", dagger_repo=_R5,
    tactile_event_weight=0.1, event_default=-1.0, event_classes=4, event_class_weights=_R5_W))
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_gear_assembly_dagger_state_r5", "gear_assembly", event_name="v2_contact", dagger_repo=_R5,
    tactile_event_weight=0.1, event_default=-1.0, event_classes=4, event_class_weights=_R5_W,
    state_token=True, state_teacher=0.5, vision_noise_classes=(2, 3), vision_mask_prob=0.5))

# gear_assembly r1+r2 with false takeovers removed (docs/dagger.md "gear 데이터 선별"): r1/r2 took over whenever the
# held gear paused 2.5-10 mm above the shaft, but a normally seating gear plateaus at 2.0-2.5 mm before the turn, so
# 29 of the 39 recovery segments started from a normal seating pause (takeover height < 3.5 mm) and taught lift /
# re-insert / wiggle in a normal state. Kept: the 10 recoveries that started truly blocked (>= 3.5 mm) + the 5
# policy-only successes (4,551 frames).
_SEL = "openvitac/gear_assembly_dagger_sel_gelsight"
_SEL_W = (0.98, 0.55, 1.55, 0.92)  # inverse-sqrt class frequency (mean 1) of its v2_contact labels (17 / 56 / 7 / 20 %)
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_gear_assembly_dagger_sel", "gear_assembly", event_name="v2_contact", dagger_repo=_SEL))
_CONFIGS.append(_openvitac_dagger_config(
    "pi05_vision_gear_assembly_dagger_sel", "gear_assembly", event_name="v2_contact", dagger_repo=_SEL,
    tactile_mode=None, base_ckpt="./checkpoints/pi05_vision_gear_assembly/baseline/19999"))
_CONFIGS.append(_openvitac_dagger_config(
    "openvtla_gear_assembly_dagger_event_sel", "gear_assembly", event_name="v2_contact", dagger_repo=_SEL,
    tactile_event_weight=0.1, event_default=-1.0, event_classes=4, event_class_weights=_SEL_W))

# Contact-gated camera dropout (docs/dagger.md "접촉 구간 카메라 차단"): same data, base checkpoint and steps as the plain
# DAgger model (`openvtla_<task>_dagger`, gear: `_dagger_sel`); the only change is that on frames the touch contact
# detector (src/openpi/tactile/contact_probes/<task>.npz) marks as in contact, a camera is removed from the input as a
# whole with probability p (per sample and camera), so the action must also be decidable from touch. No extra loss;
# inference unchanged. `_vdrop`: both cameras, p=0.3; `_vdrop_wrist` / `_vdrop_head`: only that camera, p=0.5.
_HEAD, _WRIST = "base_0_rgb", "left_wrist_0_rgb"
for _task, _repo in (("empty_can_selection", None), ("insert_USB", None), ("grasp_chip", None),
                     ("gear_assembly", _SEL)):
    _pre = f"openvtla_{_task}_dagger" + ("_sel" if _task == "gear_assembly" else "")
    for _suf, _p, _views in (("vdrop", 0.3, ()), ("vdrop_wrist", 0.5, (_WRIST,)), ("vdrop_head", 0.5, (_HEAD,))):
        _CONFIGS.append(_openvitac_dagger_config(
            f"{_pre}_{_suf}", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
            view_drop_prob=_p, view_drop_views=_views))
    # Tactile attention floor ("use touch a bit more", not "depend on it"): same data, cameras untouched; in contact,
    # a hinge lifts the action tokens' attention share on touch to >= 4% (DAgger models sit at ~1%). Inference unchanged.
    _CONFIGS.append(_openvitac_dagger_config(
        f"{_pre}_tacattn", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
        attn_floor_weight=1.0, attn_floor=0.04))
    # One random camera dropped in contact (task-agnostic version of the single-camera variants, which helped can
    # (wrist) / USB, gear (head)): p=0.5, exactly one of head/wrist per selected sample.
    _CONFIGS.append(_openvitac_dagger_config(
        f"{_pre}_vdrop_one", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
        view_drop_prob=0.5, view_drop_views=(_HEAD, _WRIST), view_drop_one=True))
    # Same with a lighter DAgger mix (demo:DAgger = 3:1 instead of 1:1): keeps more of the base behaviour, for tasks
    # whose base model is already strong (grasp_chip 92%, gear 84%).
    _CONFIGS.append(_openvitac_dagger_config(
        f"{_pre}_mix25_vdrop_one", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo, dagger_weight=1 / 3,
        view_drop_prob=0.5, view_drop_views=(_HEAD, _WRIST), view_drop_one=True))

# Vision-only control for contact-gated camera dropout: the same dropout (same touch-based contact gate, computed from
# the dataset's AnyTouch2 cache, never given to the model) on the vision-only DAgger model with the same data. If the
# vision-only model gains as much as OpenVTLA, the gain is regularization, not better use of touch.
for _task, _repo in (("empty_can_selection", None), ("insert_USB", None), ("grasp_chip", None), ("gear_assembly", _SEL)):
    _vpre = f"pi05_vision_{_task}_dagger" + ("_sel" if _task == "gear_assembly" else "")
    _vb = f"./checkpoints/pi05_vision_{_task}/baseline/19999"
    for _suf, _p, _views, _one in (("vdrop_head", 0.5, (_HEAD,), False), ("vdrop_wrist", 0.5, (_WRIST,), False),
                                   ("vdrop_one", 0.5, (_HEAD, _WRIST), True)):
        _CONFIGS.append(_openvitac_dagger_config(
            f"{_vpre}_{_suf}", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo, tactile_mode=None,
            base_ckpt=_vb, view_drop_prob=_p, view_drop_views=_views, view_drop_one=_one))


# Contact camera cut (follow-up of the head-camera dropout, docs/results.md): during contact the head camera is removed
# ALWAYS, in training and at inference (contact gate computed online from touch + gripper), and the wrist camera is
#   _hcut          kept,
#   _hcut_wflick   dropped intermittently in training only (p=0.5 per contact frame; inference keeps it),
#   _hcut_wcut     also removed always (touch + proprio only while in contact).
# Vision-only controls use the same touch-based gate but never see touch. pi05_vision_*_hcut_wcut = proprio(+language)-
# only during contact: against openvtla_*_hcut_wcut the ONLY input difference in contact is touch.
for _task, _repo in (("empty_can_selection", None), ("insert_USB", None), ("grasp_chip", None), ("gear_assembly", _SEL)):
    _sfx = "_sel" if _task == "gear_assembly" else ""
    for _kind in ("openvtla", "pi05_vision"):
        _vis = _kind == "pi05_vision"
        _kw = dict(tactile_mode=None, base_ckpt=f"./checkpoints/pi05_vision_{_task}/baseline/19999") if _vis else {}
        for _suf, _cut, _p in (("hcut", (_HEAD,), 0.0), ("hcut_wflick", (_HEAD,), 0.5), ("hcut_wcut", (_HEAD, _WRIST), 0.0)):
            _CONFIGS.append(_openvitac_dagger_config(
                f"{_kind}_{_task}_dagger{_sfx}_{_suf}", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
                contact_cut_views=_cut, view_drop_prob=_p, view_drop_views=(_WRIST,) if _p else (), **_kw))


# Same follow-up for empty_can, whose better single camera to drop was the WRIST (head-cut variants above are for the
# tasks where dropping the head was better: gear, USB; chip showed no difference): wrist removed always in contact, head
#   _wcut          kept,
#   _wcut_hflick   dropped intermittently in training only (p=0.5),
#   (both removed = _hcut_wcut above).
for _kind in ("openvtla", "pi05_vision"):
    _kw = dict(tactile_mode=None, base_ckpt="./checkpoints/pi05_vision_empty_can_selection/baseline/19999") if _kind == "pi05_vision" else {}
    for _suf, _p in (("wcut", 0.0), ("wcut_hflick", 0.5)):
        _CONFIGS.append(_openvitac_dagger_config(
            f"{_kind}_empty_can_selection_dagger_{_suf}", "empty_can_selection", event_name=DAGGER_TASKS["empty_can_selection"][0],
            contact_cut_views=(_WRIST,), view_drop_prob=_p, view_drop_views=(_HEAD,) if _p else (), **_kw))


# Contact-state-conditioned action on the existing DAgger data (docs/dagger.md "접촉 상태 토큰"): the event head
# classifies the *current* contact state from the current tactile input (4-frame history), and its predicted state
# distribution enters the action expert as one prefix token (ground truth with p=0.5 in training). For each task:
#   pi05_vision_<task>_dagger      vision-only control on the same data (from the pi05_vision base)
#   openvtla_<task>_dagger_event_v2  v2 contact-state labels, event head only
#   openvtla_<task>_dagger_state_v2  + contact-state token (no vision masking)
# Class weights: inverse-sqrt class frequency of the label (mean 1). Demo frames have no label (-1).
_V2 = {  # task: (dagger repo, label, classes, class weights)
    "empty_can_selection": ("openvitac/empty_can_selection_dagger_gelsight", "v2_state", 3, (0.74, 0.62, 1.64)),
    # no can held / holding the empty can / holding the heavy can
    "grasp_chip": ("openvitac/grasp_chip_dagger_gelsight", "v2_phase5", 5, (0.75, 0.40, 1.00, 1.02, 1.83)),
    "insert_USB": ("openvitac/insert_USB_dagger_gelsight", "v2_phase", 4, (0.53, 1.42, 0.84, 1.21)),
    "gear_assembly": ("openvitac/gear_assembly_dagger_still_gelsight", "v2_contact", 4, (1.03, 0.64, 1.47, 0.86)),
}
for _task, (_repo, _label, _k, _w) in _V2.items():
    _CONFIGS.append(_openvitac_dagger_config(
        f"pi05_vision_{_task}_dagger", _task, event_name=_label, dagger_repo=_repo, tactile_mode=None,
        base_ckpt=f"./checkpoints/pi05_vision_{_task}/baseline/19999"))
    if _task in ("grasp_chip", "insert_USB"):  # their event-only v2 configs are defined above
        pass
    else:
        _CONFIGS.append(_openvitac_dagger_config(
            f"openvtla_{_task}_dagger_event_v2", _task, event_name=_label, dagger_repo=_repo,
            tactile_event_weight=0.1, event_default=-1.0, event_classes=_k, event_class_weights=_w))
    _CONFIGS.append(_openvitac_dagger_config(
        f"openvtla_{_task}_dagger_state_v2", _task, event_name=_label, dagger_repo=_repo,
        tactile_event_weight=0.1, event_default=-1.0, event_classes=_k, event_class_weights=_w,
        state_token=True, state_teacher=0.5))

# Evidence-typed mixture of experts (docs/moe.md, models/tactile_moe.py): same data, base checkpoint and steps as the
# plain DAgger model; a zero-initialized residual MoE is added between the action expert and the action head. No state
# input and no other loss is added, so the comparison with `openvtla_<task>_dagger[_sel]` isolates the fusion.
#   _moe           proposed: experts head / wrist / touch / all, top-2 router, contact-phase mutual-information loss
#   _moe_nomi      without the mutual-information loss (routing learned from the flow loss only)
#   _moe_untyped   every expert reads all evidence (ForceVLA-style interchangeable experts)
#   _moe_dense     same experts, no router (equal weights): is it routing, or just extra fusion capacity?
#   pi05_vision_*_moe   vision-only control: no touch in experts or router (touch only labels the phase in training)
_MOE = {"mi_weight": 0.01, "balance_weight": 0.001}
_MOE_VARIANTS = {
    "moe": _MOE,
    "moe_nomi": {**_MOE, "mi_weight": 0.0},
    "moe_untyped": {**_MOE, "typed": False},
    "moe_dense": {"router": "uniform"},
}
for _task, _repo in (("empty_can_selection", None), ("insert_USB", None), ("grasp_chip", None), ("gear_assembly", _SEL)):
    _sfx = "_sel" if _task == "gear_assembly" else ""
    for _suf, _m in _MOE_VARIANTS.items():
        _CONFIGS.append(_openvitac_dagger_config(
            f"openvtla_{_task}_dagger{_sfx}_{_suf}", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo, moe=_m))
    _CONFIGS.append(_openvitac_dagger_config(
        f"pi05_vision_{_task}_dagger{_sfx}_moe", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
        tactile_mode=None, base_ckpt=f"./checkpoints/pi05_vision_{_task}/baseline/19999", moe=_MOE))

# Per-sense MoE (docs/moe.md): one expert per sense (top camera, gripper camera, touch), router taught by the measured reduction of the action error, and random sense subsets in training so that each
# sense's contribution can be measured on the trained policy (scripts/sense_contribution.py).
#   _sense         main model
#   _sense_nodrop  without random subsets: does making the policy measurable cost success?
#   pi05_vision_*_sense   same with the two cameras only
_SENSE = {"per_sense": True, "solo_weight": 0.1, "utility_weight": 0.01, "balance_weight": 0.001}
for _task, _repo in (("empty_can_selection", None), ("insert_USB", None), ("grasp_chip", None), ("gear_assembly", _SEL)):
    _sfx = "_sel" if _task == "gear_assembly" else ""
    for _pre, _suf, _drop, _kw in (
        ("openvtla", "sense", 0.3, {}),
        ("openvtla", "sense_nodrop", 0.0, {}),
        # dense routing: all three experts mixed by the router softmax (top-2 of 3 starved the touch expert of gradient)
        ("openvtla", "sense_nodrop_dense", 0.0, {"moe": {**_SENSE, "top_k": 3}}),
        ("pi05_vision", "sense", 0.3,
         {"tactile_mode": None, "base_ckpt": f"./checkpoints/pi05_vision_{_task}/baseline/19999"}),
        # from 2026-12-13 only the no-dropout variant is trained (it was better on USB, equal elsewhere)
        ("pi05_vision", "sense_nodrop", 0.0,
         {"tactile_mode": None, "base_ckpt": f"./checkpoints/pi05_vision_{_task}/baseline/19999"}),
    ):
        _CONFIGS.append(_openvitac_dagger_config(
            f"{_pre}_{_task}_dagger{_sfx}_{_suf}", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
            **{"moe": _SENSE, **_kw}, sense_drop_prob=_drop))

# Touch only through the MoE (docs/moe.md, v2): the backbone is the vision-only model and never sees touch; the AnyTouch2
# tokens reach the action only through the touch expert (with the two camera experts, dense routing). So the router weight
# of touch IS the policy's use of touch, and the gain over the vision-only model is what the MoE adds with touch.
#   pi05_vision_<task>_dagger[_sel]_touchmoe   vision backbone + per-sense MoE (top, gripper, touch), top_k 3
for _task, _repo in (("insert_USB", None), ("empty_can_selection", None), ("gear_assembly", _SEL), ("grasp_chip", None)):
    _sfx = "_sel" if _task == "gear_assembly" else ""
    _CONFIGS.append(_openvitac_dagger_config(
        f"pi05_vision_{_task}_dagger{_sfx}_touchmoe", _task, event_name=DAGGER_TASKS[_task][0], dagger_repo=_repo,
        tactile_mode="cls_pool2", tactile_prefix=False, base_ckpt=f"./checkpoints/pi05_vision_{_task}/baseline/19999",
        moe={**_SENSE, "top_k": 3, "balance_weight": 0.0}, sense_drop_prob=0.0))  # no balance loss: the dense USB run (balance 0.001) went uniform (1/3 each)

_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
