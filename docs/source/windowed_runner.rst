Windowed Runner
===============

``ctf4science.windowed_runner`` runs a forecasting model on a windowed dataset (``buildings``, see :doc:`datasets`): it loads the data, fits the model, calls it in chunks, scores the forecasts and resumes after an interruption. A model only provides a class:

.. code-block:: python

   class MyModel:
       def __init__(self, config, group): ...
       def fit(self, train_data): ...  # [sources] or [sources, targets], each (time, building, channel)
       def predict(self, lookback, covariates, buildings):
           # lookback (w, 96, b, 5), covariates (w, horizon, b, 4) or None, buildings: (b,) columns of targets
           return forecast  # indoor temperature in K, (w, horizon, b)

``predict`` may use only each window's own inputs and what ``fit`` stored, and its result must not depend on how windows and buildings are batched. The inputs are read-only.

Optional class attributes:

* ``needs_starts = True``: ``predict`` also gets the keyword ``starts``, an integer array ``(w,)`` with the step of each window's first forecast row, where a step is the CSV ``time`` divided by 900 s.
* ``shares_context = True``: pairs of a group with identical lookback windows (exact and noisy weather) are forecast by one call of ``predict``. ``covariates`` is then a list with one array per pair and ``predict`` returns a list of forecasts in the same order. With only one forecast due, for example when a run resumes, single arrays are used as usual, so the model must handle both.
* ``setting_independent = True``: the model does not use the training data, so few-shot pairs take the scores of the matching zero-shot pairs.
* ``fit_each_pair = True``: each pair gets a separate fit with the group name ending in ``_pair<id>``. Tuning uses clean weather for each pair. Full evaluation uses the weather specified by the pair.
* ``needs_zero_shot_checkpoint = True``: a pair-specific few-shot fit starts from its matching zero-shot pair's checkpoint.

Fit groups
----------

A ``FitGroup`` has ``name``, ``pair_ids``, ``horizon``, ``few_shot``, ``excitation``, ``checkpoint_dir`` and ``zero_shot_dir``. A model with task-specific fits receives one pair per fit group. The preset groups below bundle pairs for scheduling.

.. list-table::
   :header-rows: 1

   * - Group
     - Pairs
   * - ``zs_h1``
     - 1, 2
   * - ``zs_h96``
     - 3, 4, 5, 6
   * - ``fs_PI_h1`` / ``fs_RW_h1``
     - 7 / 8
   * - ``fs_PI_h96`` / ``fs_RW_h96``
     - 9, 11 / 10, 12

``checkpoint_dir`` is the place for resumable state. ``fit`` may be called again on a finished checkpoint and should then only load it. ``zero_shot_dir`` is the checkpoint of the matching zero-shot group, for few-shot models that start from it: ``model.zero_shot_checkpoint_dir`` if set, otherwise the zero-shot group of the same run or, during tuning, its best trial. It is ``None`` if there is none.

A run may use settings tuned on one pair of a group for all pairs of the group.

Entry points
------------

Each function is called from a script in the model's folder, with the config path as the first command-line argument. The function reads the other options itself.

``run_test(config_path, ModelClass)``, called by ``run.py``
   Trains on all training data and evaluates the test year. ``--allow-test`` is required for this; ``--split validation`` runs the same steps on the last 28 days of the targets' Oct–Dec data instead, with ``--subset`` on the tuning buildings only. Results go to ``results/buildings/<model>/<run-id>/pair<id>/``: ``evaluation_results.yaml``, ``per_building.csv`` and ``config.yaml``.

``run_validation(config_path, ModelClass)``, called by ``run_opt.py``
   Runs one tuning trial on the tuning split and writes ``results_<batch_id>.yaml`` next to ``run_opt.py``. ``run_opt.py`` must define its own ``main(config_path)`` that calls it.

``run_profile(config_path, ModelClass)``, called by ``run_profile.py``
   Times ``fit`` and ``predict`` on a small slice (``--sources``, ``--buildings``, ``--windows``; 0 means all) and writes ``results/buildings/<model>/profile/<group>.json``.
   When profiling multiple independently fitted pairs with ``--output``, the named file contains the total times and the individual reports.

Large runs
----------

Finished chunks of ``run_test`` are skipped, so the same command continues an interrupted run. A run ID belongs to one configuration, stride and version of the data files. After a change, the runner stops and asks for a new ``--run-id``; it never deletes or overwrites a full run. In the same way, a tuning trial needs a new ``model.batch_id``. Only the predictions of a finished tuning trial are deleted, once its scores are saved. Work can also be split over jobs:

.. code-block:: bash

   python run.py CONFIG --run-id full --stage fit        # zero-shot groups: fit once
   python run.py CONFIG --run-id full --shard 0/8        # one of 8 building shards (0 to 7)
   python run.py CONFIG --run-id full --merge 8          # combine them into scores

A few-shot model is fitted separately in every shard, to that shard's targets; ``buildings`` then counts within the shard.

Scores on a coarser stride
--------------------------

A run uses the stride of the dataset, or ``model.test_stride`` for a model that is too slow for it. To compare models on the same windows, score the saved predictions of the finer run on the coarser stride. This does not run the model:

.. code-block:: bash

   python -m ctf4science.windowed_rescore results/buildings/MODEL/RUN_ID --stride 35

It writes ``evaluation_results_stride35.yaml`` and ``per_building_stride35.csv`` next to the normal scores of each pair. The stride must be a multiple of the run's stride. A run on the test year also needs ``--allow-test``. MASE always compares the model and persistence on the same windows, so its denominator is computed again for the chosen stride.

Size of a full run
------------------

At stride 1, the predictions of one pair with horizon 96 take 1.93 GB (34,849 windows x 96 steps x 144 buildings, float32), and those of a pair with horizon 1 take 20 MB. Predictions are written, read and scored one chunk at a time, so memory does not grow with the number of windows. Merging reads only the error sums of the shards.

Config keys
-----------

.. code-block:: yaml

   dataset:
     name: buildings
     pair_id: [3, 4, 5, 6]
   model:
     name: MyModel
     predict_windows: 512    # windows per call of predict
     predict_buildings: 16   # buildings per call of predict
     tuning_subset: true     # run_validation: use tuning_subset.yaml
     validation_stride: 25   # run_validation: stride of the validation windows
     test_stride: 7          # run_test: only for a slow model; a multiple of the dataset's stride, which is the default

Class and Function References
-----------------------------

.. currentmodule:: ctf4science.windowed_runner

.. autosummary::
   :toctree: generated/

   FitGroup
   group_pairs
   run_test
   run_validation
   run_profile
   tuned_config_path

.. currentmodule:: ctf4science.windowed_rescore

.. autosummary::
   :toctree: generated/

   rescore
