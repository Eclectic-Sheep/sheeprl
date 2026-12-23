# How to control logging and checkpointing in SheepRL

## Logging

By default the logging of metrics is enabled with the following settings:

```yaml
# ./sheeprl/configs/metric/default.yaml

defaults:
  - _self_
  - /logger@logger: tensorboard

log_every: 5000
disable_timer: False

# Level of Logging:
#   0: No log
#   1: Log everything
log_level: 1

# Metric related parameters. Please have a look at
# https://torchmetrics.readthedocs.io/en/stable/references/metric.html#torchmetrics.Metric
# for more information
sync_on_compute: False

aggregator:
  _target_: sheeprl.utils.metric.MetricAggregator
  raise_on_missing: False
  metrics:
    Rewards/rew_avg: 
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
    Game/ep_len_avg: 
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
```
where 

* `logger` is the configuration of the logger you want to use for logging. There are two possible values: `tensorboard` (default) and `mlflow`, but one can define and choose its own logger.
* `log_every` is the number of policy steps (number of steps played in the environment, e.g. if one has 2 processes with 4 environments per process then the policy steps are 2*4=8) between two consecutive logging operations. The metrics are logged at the end of an iteration of the training loop (and at the end of the training), so if `log_every` is not a multiple of the policy steps played in an iteration, they are logged at the nearest greater multiple of it. For more info about the policy steps and the iterations, check the [Work with Steps Tutorial](./work_with_steps.md).
* `disable_timer` is a boolean flag that enables/disables the timer to measure both the time spent in the environment and the time spent during the agent training. The timer class used can be found [here](../sheeprl/utils/timer.py). With the timer, the training loops log `Time/sps_train`, the gradient steps per second of training, and `Time/sps_env_interaction`, the environment steps (policy steps times `env.action_repeat`) per second of interaction, both of all the processes (they play and train at the same time), like the policy steps.
* `log_level` is the level of logging: $0$ means no log (it disables also the timer), whereas $1$ means logging everything.
* `sync_on_compute` is a boolean flag that enables/disables the synchronization of the metrics on compute.
* `aggregator` is the aggregator of the metrics, `raise_on_missing` is a boolean flag that enables/disables the raising of an exception when a metric to be logged is missing, and `metrics` is a dictionary that contains the metrics to log. Every metric should be an instance of a class that inherits from `torchmetrics.Metric` (for more information, check [here](https://torchmetrics.readthedocs.io/en/stable/references/metric.html#torchmetrics.Metric)). The aggregation metrics (e.g. `torchmetrics.MeanMetric`) keep the NaN values (`nan_strategy` is set to `disable`): a NaN loss is logged as NaN, not dropped. A metric that got no value between two logs (e.g. `Rewards/rew_avg` when no episode ended) is not logged.

So, if one wants to disable everything related to logging, he/she can set `log_level` to $0$ if one wants to disable the timer, he/she can set `disable_timer` to `True`.

### Loggers
Two loggers are made available: the Tensorboard logger and the MLFlow one. In any case, it is possible to define or choose another logger.
The configurations of the loggers are under the `./sheeprl/configs/logger/` folder.

#### Tensorboard
Let us start with the Tensorboard logger, which is the default logger used in SheepRL.

```yaml
# ./sheeprl/configs/logger/tensorboard.yaml

# For more information, check https://lightning.ai/docs/fabric/stable/api/generated/lightning.fabric.loggers.TensorBoardLogger.html
_target_: lightning.fabric.loggers.TensorBoardLogger
name: ${run_name}
root_dir: ${log_root}/${root_dir}
version: null
default_hp_metric: True
prefix: ""
sub_dir: null
```
As shown in the configurations, it is necessary to specify the `_target_` class to instantiate. For the Tensorboard logger, it is necessary to specify the `name` and the `root_dir` arguments equal to the `run_name` and `logs/runs/<root_dir>` parameters, respectively, because we want that all the logs and files (configs, checkpoint, videos, ...) are under the same folder for a specific experiment.

> [!NOTE]
>
> In general we want the path of the logs files to be in the same folder created by Hydra when the experiment is launched, so make sure to properly define the `root_dir` and `name` parameters of the logger so that it is within the folder created by hydra (defined by the `hydra.run.dir` parameter). The tensorboard logger will save the logs in the `<root_dir>/<name>/<version>/<sub_dir>/` folder (if `sub_dir` is defined, otherwise in the `<root_dir>/<name>/<version>/` folder).

The documentation of the TensorboardLogger class can be found [here](https://lightning.ai/docs/fabric/stable/api/generated/lightning.fabric.loggers.TensorBoardLogger.html).

#### MLFlow
Another possibility provided by SheepRL is [MLFlow](https://mlflow.org/docs/2.8.0/index.html).

```yaml
# ./sheeprl/configs/logger/mlflow.yaml

# For more information, check https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html#lightning.pytorch.loggers.mlflow.MLFlowLogger
_target_: lightning.pytorch.loggers.MLFlowLogger
experiment_name: ${exp_name}
tracking_uri: ${oc.env:MLFLOW_TRACKING_URI}
run_name: ${algo.name}_${env.id}_${now:%Y-%m-%d_%H-%M-%S}
tags: null
save_dir: null
prefix: ""
artifact_location: null
run_id: null
log_model: false
```

The parameters that can be specified for creating the MLFlow logger are explained [here](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.mlflow.html#lightning.pytorch.loggers.mlflow.MLFlowLogger).

You can specify the MLFlow logger instead of the Tensorboard one in the CLI, by adding the `logger@metric.logger=mlflow` argument. In this way, hydra will take the configurations defined in the `./sheeprl/configs/logger/mlflow.yaml` file.

```bash
python sheeprl.py exp=ppo exp_name=ppo-cartpole logger@metric.logger=mlflow
```

> [!NOTE]
>
> If you are using an MLFlow server, you can specify the `tracking_uri` in the config file or with the `MLFLOW_TRACKING_URI` environment variable (that is the default value in the configs).

### Logged metrics

Every algorithm should specify a set of default metrics to log, called `AGGREGATOR_KEYS`, under its own `utils.py` file. For instance, the default metrics logged by DreamerV2 are the following:

```python
AGGREGATOR_KEYS = {
    "Rewards/rew_avg",
    "Game/ep_len_avg",
    "Loss/world_model_loss",
    "Loss/value_loss",
    "Loss/policy_loss",
    "Loss/observation_loss",
    "Loss/reward_loss",
    "Loss/state_loss",
    "Loss/continue_loss",
    "State/post_entropy",
    "State/prior_entropy",
    "State/kl",
    "Grads/world_model",
    "Grads/actor",
    "Grads/critic",
}
```

These keys refer to the metrics that will be updated in the code (i.e., `aggregator.update(key, value)`): the metrics returned by the `train_step` method of the algorithm at every gradient step and the statistics of the episodes (`Rewards/rew_avg` and `Game/ep_len_avg`). Moreover, these keys will be used as filters for the metrics specified in the `metric.aggregator.metrics` config. In particular, only the metrics present in both the `metric.aggregator.metrics` and the `AGGREGATOR_KEYS` will be logged.

For example, let us suppose we have defined the following metrics in the config file:
```yaml
aggregator:
  _target_: sheeprl.utils.metric.MetricAggregator
  raise_on_missing: False
  metrics:
    key0:
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
    key1:
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
    key2:
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
    key3:
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
    key4:
      _target_: torchmetrics.MeanMetric
      sync_on_compute: ${metric.sync_on_compute}
```

And the `AGGREGATOR_KEYS` set of the algorithm is defined as follows:
```python
AGGREGATOR_KEYS = {"key0", "key2", "key5"}
```

Then, the metrics that will be logged are the `key0` and the `key2`. The `key5` is not logged because it is not in the configs; instead, the `key1`, `key3`, and `key4` are not logged because they are not in the `AGGREGATOR_KEYS` set of the algorithm.

Besides the aggregated metrics, the training loop logs:
* `Time/sps_train` and `Time/sps_env_interaction`, the speed of the training and of the interaction with the environments, if the timer is enabled: the gradient steps per second of training and the environment steps (policy steps times `env.action_repeat`) per second of interaction, both of all the processes (they play and train at the same time), like the policy steps.
* `Params/replay_ratio`, the gradient steps (of all the processes) per policy step, for the off-policy algorithms.
* The values returned by the `end_iteration` method of the algorithm, at every iteration (e.g. `Info/learning_rate`, `Info/clip_coef` and `Info/ent_coef` for PPO and PPO Recurrent).

## Checkpointing

By default the checkpointing is enabled with the following settings:

```yaml
# sheeprl/configs/checkpoint/default.yaml

every: 100
resume_from: null
save_last: True
keep_last: 5
```

meaning that:

* `every` is the number of policy steps (number of steps played in the environment, e.g. if one has 2 processes with 4 environments per process then the policy steps are 2*4=8) between two consecutive checkpointing operations. As for the logging, the checkpoints are saved at the end of an iteration of the training loop. If it is not greater than 0, only the last checkpoint is saved (if `save_last` is `True`). For more info about the policy steps, check the [Work with Steps Tutorial](./work_with_steps.md).
* `resume_from` is the path of the checkpoint to resume from. If `null`, then the checkpointing is not resumed.
* `save_last` is a boolean flag that enables/disables the saving of the last checkpoint, at the end of the training.
* `keep_last` is the number of checkpoints you want to keep during the experiment. If `null`, all the checkpoints are kept.

The checkpoints are saved in the `checkpoint` folder of the log directory of the experiment, in the `ckpt_<policy_step>_<rank>.ckpt` files (e.g. `ckpt_1024_0.ckpt`), by the `on_checkpoint` method of the `sheeprl.utils.callback.CheckpointCallback` callback (defined in the `fabric` config). A checkpoint contains:

* one entry for every field of the training state of the algorithm (a subclass of `sheeprl.core.TrainState`), with the name of the field: the models, the optimizers and the other values that change during the training (e.g. the annealed `clip_coef` and `ent_coef` of PPO);
* `iter_num`: the last iteration done, multiplied by the number of processes;
* `batch_size`: the `algo.per_rank_batch_size` multiplied by the number of processes;
* `per_rank_gradient_steps`: the gradient steps done by every process;
* `last_log` and `last_checkpoint`: the policy steps of the last logging and checkpointing operations;
* `ratio`: the state of the replay ratio, only for the off-policy algorithms;
* `rb`: the replay buffer (with more processes, the list of the buffers of all of them), only for the off-policy algorithms when `buffer.checkpoint=True` (see [below](#buffer-checkpoint)).

> [!NOTE]
>
> When restarting an experiment from a specific checkpoint (`checkpoint.resume_from=/path/to/checkpoint.ckpt`), it is **mandatory** to pass as arguments the same configurations of the experiment you want to restart. This is due to the way Hydra creates the folder in which it saves configs: if you do not pass the same configurations, you may have an unexpected log directory (i.e., the folder is created in the wrong folder). Moreover, the `env.id` and the `algo.name` must be the ones of the stopped experiment, otherwise an error is raised.
>
> All the other parameters are taken from the configuration of the stopped experiment (the `config.yaml` file next to its `checkpoint` folder), except for `algo.total_steps` and `algo.learning_starts`, which are the ones of the command used to resume it: for example, one can resume an experiment to train it for more steps. The resumed experiment starts from the iteration after the one in which the checkpoint was saved and it is logged in a new folder. For more info about how the steps are counted in a resumed experiment, check the [Work with Steps Tutorial](./work_with_steps.md#resume-an-experiment).

### Buffer checkpoint

For off-policy algorithms like SAC or Dreamer there is the possibility to save the replay buffer in the checkpoint by setting `buffer.checkpoint=True` from the CLI or by setting the corresponding parameter in the buffer yaml config:

```yaml
# sheeprl/configs/buffer/default.yaml

size: ???
memmap: True
validate_args: False
from_numpy: False
checkpoint: True  # Used only for off-policy algorithms
```

There can be few scenarios to pay attention to:

* If the buffer is memory-mapped (i.e. `buffer.memmap=True`) and one saves the buffer in the checkpoint then one **mustn't delete the buffer folder** of the stopped experiment before resuming it: if the buffer is memory-mapped a file for every key saved in the replay buffer is created on disk (`observations.memmap`, `rewards.memmap` for example) and the checkpoint refers to those files. When the experiment is resumed, the rows written so far are copied to the buffer folder of the new experiment, which needs as much space on its disk: more than one experiment can be resumed from the same checkpoint, also while the first one is still running, and none of them changes the files of the others. The buffer folder of the stopped experiment can be deleted once no other experiment has to be resumed from its checkpoints
* If the buffer is memory-mapped (i.e. `buffer.memmap=True`), one saves the buffer in the checkpoint and the buffer has been filled completely during the previous experiment (meaning that the olders trajectories have been overwritten by newer ones) then it could happen that the agent will be trained from "future" trajectories coming from a "future" policy. To be more precise the buffer (`sheeprl.data.buffers.ReplayBuffer`) is simply a pre-allocated numpy-array with a position `pos` for every environment that points to its first free slot to be written; with a `sheeprl.data.samplers.SequenceSampler` we sample sequences of an environment in `[0, pos - sequence_length) ∪ [pos, buffer_size)` or simply `[0, pos - sequence_length)` depending on whether its rows have been filled or not respectively. When we save the buffer into the checkpoint we save all the relevant information regarding it (the positions and the path to the memory-mapped files, which represents the buffer content to be retrieved upon resuming). Suppose that we have saved a checkpoint at step `N` and the experiment have gone further for `K < N` steps before it stops, with the buffer that had already been filled at least one time. When we resume the buffer is laoded from the checkpoint, meaning that the `pos` attribute points at the same position it was pointing at step `N` and because we have memory-mapped our buffer we find in `[pos, pos + K]` a bunch of trajectories that comes from a "future" policy: the one that we were training in the previous experiment and stopped! Currently we don't know if this can cause problems to the agent and neither we have found a nice solution to mitigate this problem. We have thought at a bunch of ways to solve this problem: one is to memmap the buffer metadata like the current `pos`: in this way when we load the buffer from the checkpoint we can remove all the unwanted trajectories in `[old_pos, current_pos]`; this could potentially erase a lot of the buffer content if for example one has a checkpoint at step `N` and the experiment stopped at step `2N - 1`. Another solution could be to employ an online queue to save the trajectories momentarily into and flush the queue to the replay buffer only upon checkpointing; the problem with this solution is that one has to maintain in memory a lot of info and the RAM could explode easily if one is working with images (this can be avoided by also memory-mapping the online queue). With `checkpoint.memmap_buffer=copy` the problem doesn't arise: the checkpoints save the data of the buffer too (see [below](#without-a-shared-filesystem)), and the resumed experiment starts from them.
* A resumed experiment continues as the stopped one: it doesn't play random actions again (unless it was stopped before `algo.learning_starts`), and if the buffer is saved in the checkpoint it trains from its first step, as the stopped experiment would have. If the buffer is not saved in the checkpoint (`buffer.checkpoint=False`), the resumed experiment **fills a new buffer for `algo.learning_starts` steps** with trajectories conditioned by the resumed agent before training again. If you don't want to fill the buffer first set `algo.learning_starts=0`

### Without a shared filesystem

The runs are logged in `<log_root>/<root_dir>/<run_name>` (`log_root: logs/runs` by default). `log_root` can be the URL of a remote filesystem that every node of a multi-node training reaches, through [fsspec](https://filesystem-spec.readthedocs.io), with its package installed (e.g. `s3fs` for `s3://`): the configurations, the checkpoints and their cleanup (`checkpoint.keep_last`), the resume, the evaluation and the registration of the models read and write there.

```bash
python sheeprl.py exp=dreamer_v3 log_root=s3://bucket/runs buffer.memmap_dir=/scratch checkpoint.memmap_buffer=copy
```

The memory-mapped buffers need a local directory: with a remote `log_root`, `buffer.memmap_dir` sets it (their files are in the path of the log directory under it, which keeps the runs apart). A checkpoint saves the paths of their files (`checkpoint.memmap_buffer=reference`), which a resume needs on the same nodes: with `checkpoint.memmap_buffer=copy` it also saves their data (much larger checkpoints, all of whose buffers are loaded in memory by every process at a resume), from which a resume writes the files of the new run, e.g. on other nodes. The buffers that are not memory-mapped are always saved with their data.

With `buffer.checkpoint=True`, every process saves its own buffer next to the checkpoint, in `<log_dir>/checkpoint_buffers/ckpt_<step>_buffer_rank_<rank>.pt`, instead of sending it to the first process: the checkpoint references these files, and a resume loads only the one of its process. The videos of a run logged on a remote filesystem (`env.capture_video`) are recorded in a local temporary directory and copied to the log directory at the end of every recording.
