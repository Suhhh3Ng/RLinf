LLM On-Policy Distillation
==========================

Train a Student on its own math-reasoning responses with scores from a frozen
Teacher. The recipes cover synchronous FSDP and asynchronous MC4 training.

Overview
--------

The Student generates each response. The Teacher scores those same contexts,
and the Actor updates only the Student. You can train from Teacher scores alone
or combine distillation with the task's reinforcement-learning objective.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen2.5 Student and a tokenizer-compatible Teacher

   .. grid-item-card:: Algorithm
      :text-align: center

      On-policy distillation, optionally combined with task rewards

   .. grid-item-card:: Data
      :text-align: center

      AReaL-boba math prompts

   .. grid-item-card:: Hardware
      :text-align: center

      6 GPUs for sync FSDP, 8 for sync MC4, or 4 for async MC4

| **Prerequisites:** :doc:`Installation <../../../start/installation>` · One node with the GPUs listed in the recipe.

.. list-table:: Tasks
   :header-rows: 1
   :widths: 25 40 35

   * - Task
     - Config
     - Training
   * - Math reasoning
     - ``qwen2.5-1.5b-opd-fsdp``
     - FSDP Actor, vLLM rollout and Teacher; synchronous updates

How Distillation Works
----------------------

With ``runner.execution_mode: sync``, each round generates responses with the
current Student, obtains Teacher scores, and finishes the Student update
before the next rollout. Teachers keep their checkpoints throughout training.
When several Teachers are configured, the sample's routing key selects one.

For distribution objectives, ``topk_source`` chooses the model that ranks candidates. Each position selects the K highest-ranked valid IDs. The other model scores those IDs. Student ranking uses candidates from the original rollout.

Teacher and Student each normalize over their physical output head. Full targets combine the head columns outside the effective vocabulary into a padding bucket. Tail objectives use the same bucket when K equals the effective vocabulary size. For a KL denominator with an empty bucket, training uses ``tail_mass_eps`` for that side. Tensor-parallel alignment columns sit outside the physical head.

Teacher and Student share the complete token-to-ID mapping. IDs are contiguous and start at zero. Each output head covers every ID in the mapping. EOS settings, chat templates, and physical head widths can differ. Use the Student tokenizer for Actor and rollout. Allow one extra token in the Teacher context beyond the longest prompt and response.

Allocate Teacher Devices
------------------------

Reserve explicit devices for the frozen Teacher alongside the Student
allocation. The supplied config uses GPU ranks 0–3 for Actor, rollout, and
reward, and ranks 4–5 for one tensor-parallel Teacher replica:

.. code-block:: yaml

   cluster:
     component_placement:
       actor,rollout,reward: 0-3
       teacher_default: 4-5
   distillation:
     enabled: true
     teacher_models:
       default:
         model_path: /path/to/teacher
         num_replicas: 1
         inference:
           backend: vllm
           tensor_parallel_size: 2
           pipeline_parallel_size: 1
           max_model_len: 32768

The placement key is ``teacher_<model key>``. Allocate
``num_replicas × tensor_parallel_size × pipeline_parallel_size`` GPUs, with
each replica on one node. Teacher devices must be disjoint from every Student
component; use explicit ranges in place of ``all``. Keep
``cluster.auto_scheduler: false`` if you configure that option. See
:doc:`Component placement <../../../concepts/placement>` for placement
syntax.

Choose the Objective
--------------------

Start with the example's ``forward_kl_topk`` objective and ``topk: 64``. The
following modes are selected under ``distillation.distillation_loss``:

.. list-table:: Supported Objectives
   :header-rows: 1
   :widths: 35 65

   * - ``loss_mode``
     - Requirements
   * - ``forward_kl_topk``, ``forward_kl_topk_tail``
     - Requires ``use_policy_gradient: false``. Positive ``topk`` uses Teacher or Student ranking. ``topk: -1`` covers the full vocabulary.
   * - ``reverse_kl_topk``, ``reverse_kl_topk_tail``
     - Requires ``use_policy_gradient: false``. Positive ``topk`` uses Student ranking. ``topk: -1`` covers the full vocabulary.
   * - ``k1`` (``kl``)
     - Sampled-token objective; requires ``use_policy_gradient: true``.
   * - ``k2`` (``mse``), ``k3`` (``low_var_kl``), ``abs``
     - Sampled-token objectives; support direct or policy-gradient training.

Tail modes account for probability mass outside the selected support. Full
vocabulary targets can require substantial host memory and transfer bandwidth;
``inference.max_payload_bytes`` bounds each Teacher request. Reverse, tail, and
full-vocabulary modes require ``log_prob_min_clamp: null``. All modes currently
use ``policy_loss_mode: vanilla`` and text-only inputs.

Set ``use_policy_gradient: true`` to use policy gradients with a sampled-token
objective. Use these settings in ``algorithm.sampling_params``:

.. code-block:: yaml

   do_sample: true
   temperature: 1.0
   top_p: 1.0
   top_k: -1
   min_new_tokens: 0
   repetition_penalty: 1.0

Use the same values in rollout and per-request SGLang sampling overrides.
``top_k: 0`` also disables top-k sampling. The Actor uses the algorithm
temperature even with rollout overrides. The Teacher scores raw model
probabilities.

Policy-gradient training also requires old Student logprobs. For synchronous
single-sample training, set either
``rollout.return_logprobs: true`` to collect them during generation or
``algorithm.recompute_logprobs: true`` to recompute them before the Actor update.
The supplied config disables both for direct distillation.

For joint training, set ``use_task_rewards: true`` and configure the task's
reward, advantage, and PPO settings as in :doc:`reasoning`. The objective is
the task loss plus ``distillation_loss_coef`` times the distillation loss;
pure distillation uses coefficient one. Task and Teacher masks have independent
normalization. Entropy and reference-KL regularizers retain task token weighting
when ``algorithm.use_valid_token_scale: true``. If rejection sampling removes
every sequence on any Actor rank, all Actor ranks skip that round's update and
report ``rollout/skipped_empty_batch``.

Sample Multiple Tokens per Position
-----------------------------------

For sampled-token policy gradients, ``distillation.distillation_loss.mc_k`` sets the number of candidates per position and defaults to 1. MC4 keeps the token SGLang emits and draws three more with replacement from the Student distribution conditioned on valid IDs. Only the emitted token extends the context.

Each candidate keeps its full-head behavior logprob. Teacher scoring, advantages, and PPO ratios also use full-head scores. The Actor gives each draw equal weight without a correction for the mass of valid IDs.

If generation emits an out-of-range ID, training keeps the valid prefix and marks the turn unfinished. Multi-turn agents skip subsequent turns that depend on the truncated suffix. Independent branches can still train.

Run with Separate Actor and Rollout GPUs
----------------------------------------

Use ``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang`` for continuous generation.
It sets ``runner.execution_mode: separate_async`` and places the FSDP Actor
on GPU 0, the SGLang rollout server on GPU 1, and the frozen Teacher on GPUs
2 and 3. Use either MC-K or the single sampled token for policy gradients.
Finite Student top-k requires synchronous execution.

Once Teacher scoring finishes for every retained response in a prompt group,
the buffer queues that group for training. The Actor takes batches in completion
order while rollout and the Teacher continue on later groups. Set
``rollout.return_logprobs: true`` and ``algorithm.recompute_logprobs: false``.
Long responses may span weight updates, and each candidate keeps the behavior
logprob from the Student version that drew it.

``algorithm.staleness_threshold`` caps unfinished groups at
``(staleness_threshold + 1) * data.rollout_batch_size``. Each group holds a slot
from rollout start through Teacher scoring, buffering, and training until the
updated weights are published. A threshold of 1 admits at most two batches. Set
``agentloop.max_actor_accept_staleness`` to drop groups whose version age
exceeds that limit; by default, completed older groups remain eligible for
training.

Setup and Run
-------------

Run your chosen recipe from the RLinf root. See :doc:`Installation <../../../start/installation>` for system requirements. MC4 uses SGLang ``0.5.12.post1`` with the scoring patch. The installer applies it automatically. For manual installations, run ``bash requirements/patches/apply_sglang.sh``.

.. tab-set::

   .. tab-item:: Sync FSDP (6 GPUs)

      Actor, rollout, and reward use GPUs 0–3. The Teacher uses GPUs 4–5.

      Install and activate the training environment.

      .. code-block:: bash

         bash requirements/install.sh agentic --engine vllm --venv .venv-opd-vllm
         source .venv-opd-vllm/bin/activate

      Download the models and training data.

      .. code-block:: bash

         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ./DeepSeek-R1-Distill-Qwen-1.5B
         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --local-dir ./DeepSeek-R1-Distill-Qwen-7B
         hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
           --repo-type dataset --local-dir ./AReaL-boba-Data

      Launch training.

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen2.5-1.5b-opd-fsdp

   .. tab-item:: Sync MC4 (8 GPUs)

      The Student uses GPUs 2–7. The Teacher uses GPUs 0–1.

      Install and activate the training environment.

      .. code-block:: bash

         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      Download the Student and Teacher models.

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      Convert DAPO to JSONL, preserving the nested prompt and reference answer.

      .. code-block:: bash

         hf download BytedTsinghua-SIA/DAPO-Math-17k data/dapo-math-17k.parquet \
           --repo-type dataset --local-dir ./DAPO-Math-17k
         python - <<'PY' > DAPO-17K.jsonl
         import json
         import pyarrow.parquet as pq

         for batch in pq.ParquetFile("DAPO-Math-17k/data/dapo-math-17k.parquet").iter_batches():
             for row in batch.to_pylist():
                 print(json.dumps(row, ensure_ascii=False))
         PY

      Launch training.

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

   .. tab-item:: Async MC4 (4 GPUs)

      The Actor uses GPU 0, rollout uses GPU 1, and the Teacher uses GPUs 2–3. You can reuse the SGLang environment and downloads.

      Install and activate the training environment.

      .. code-block:: bash

         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      Download the Student and Teacher models.

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      Convert DAPO to JSONL, preserving the nested prompt and reference answer.

      .. code-block:: bash

         hf download BytedTsinghua-SIA/DAPO-Math-17k data/dapo-math-17k.parquet \
           --repo-type dataset --local-dir ./DAPO-Math-17k
         python - <<'PY' > DAPO-17K.jsonl
         import json
         import pyarrow.parquet as pq

         for batch in pq.ParquetFile("DAPO-Math-17k/data/dapo-math-17k.parquet").iter_batches():
             for row in batch.to_pylist():
                 print(json.dumps(row, ensure_ascii=False))
         PY

      Launch training.

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

Training loads the frozen Teacher, generates responses, and updates the Actor. Both MC4 recipes leave the validation dataset unset.

Visualization and Results
-------------------------

Watch ``actor/training/distillation/loss`` and
``actor/training/distillation/token_count`` for synchronous runs, or
``train/distillation/loss`` and ``train/distillation/token_count`` for
separate-GPU async runs, in the configured TensorBoard log directory. The first
measures the configured objective, and the second confirms how many response
tokens contribute. Compare validation task rewards against the Student
checkpoint under the same evaluation settings; this example does not prescribe
an expected improvement. See :doc:`Training metrics
<../../../reference/metrics>` for the shared rollout and training metrics.
