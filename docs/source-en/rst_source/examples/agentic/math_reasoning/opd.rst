LLM On-Policy Distillation (OPD)
================================

Train a Student on its own math-reasoning responses using scores from a frozen Teacher. This page covers three runnable recipes: 6-GPU synchronous FSDP (top-k KL), 8-GPU synchronous MC4 (4-candidate Monte Carlo policy gradient), and 4-GPU asynchronous MC4.

Overview
--------

The Student generates responses, one or more frozen Teachers score those same contexts, and the Actor updates only the Student. You can train from Teacher scores alone or combine distillation with task rewards; for multi-teacher tool-calling and math distillation, see :doc:`EnvScaler <../envscaler>`.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      DeepSeek-R1-Distill-Qwen (1.5B / 7B) · Qwen3.5 (2B / 35B-A3B)

   .. grid-item-card:: Algorithm
      :text-align: center

      On-policy distillation, optionally combined with task rewards

   .. grid-item-card:: Data
      :text-align: center

      AReaL-boba · DAPO-Math-17k

   .. grid-item-card:: Hardware
      :text-align: center

      6×GPU (sync FSDP) · 8×GPU (sync MC4) · 4×GPU (async MC4)

| **What you'll do:** install the vLLM or SGLang stack → download the Student, Teacher, and dataset → launch sync or async OPD → export and evaluate checkpoints.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · One node with 4, 6, or 8 GPUs depending on the recipe (80 GB GPUs recommended for Qwen3.5-35B-A3B) · Custom Teacher/Student pairs must share token IDs.

.. list-table:: Tasks
   :header-rows: 1
   :widths: 17 28 29 26

   * - Recipe
     - Config
     - Models & Data
     - Backend & GPUs
   * - Sync FSDP (top-k KL)
     - ``qwen2.5-1.5b-opd-fsdp``
     - DeepSeek-R1-Distill-Qwen-1.5B ← 7B · AReaL-boba
     - FSDP + vLLM · 6 GPUs (0–3 Student, 4–5 Teacher)
   * - Sync MC4 (4-candidate PG)
     - ``qwen3.5-2b-opd-mc4-pg-fsdp2-sglang``
     - Qwen3.5-2B ← Qwen3.5-35B-A3B · DAPO-Math-17k
     - FSDP2 + SGLang · 8 GPUs (2–7 Student, 0–1 Teacher)
   * - Async MC4 (4-candidate PG)
     - ``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang``
     - Qwen3.5-2B ← Qwen3.5-35B-A3B · DAPO-Math-17k
     - FSDP2 + SGLang · 4 GPUs (0 Actor, 1 Rollout, 2–3 Teacher)

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.

.. _opd-sglang-patch:

Multi-candidate MC-K (such as MC4) and Student top-k objectives use SGLang ``0.5.12.post1`` with the per-position scoring patch. ``requirements/install.sh`` applies it automatically; for manual installations, run ``bash requirements/patches/apply_sglang.sh``.

.. tab-set::

   .. tab-item:: Sync FSDP (6 GPUs)

      Actor, rollout, and reward use GPUs 0–3; the frozen Teacher uses GPUs 4–5.

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine vllm --venv .venv-opd-vllm
         source .venv-opd-vllm/bin/activate

      **2. Download**

      Download the Student, Teacher, and AReaL-boba prompts. ``qwen2.5-1.5b-opd-fsdp.yaml`` points directly to these ``./`` paths, so no path overrides are required at launch:

      .. code-block:: bash

         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ./DeepSeek-R1-Distill-Qwen-1.5B
         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --local-dir ./DeepSeek-R1-Distill-Qwen-7B
         hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
           --repo-type dataset --local-dir ./AReaL-boba-Data

      **3. Launch**

      Launch with the math reasoning script:

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen2.5-1.5b-opd-fsdp

   .. tab-item:: Sync MC4 (8 GPUs)

      Actor, rollout, and reward use GPUs 2–7; the frozen Teacher uses GPUs 0–1.

      **1. Install**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      **2. Download**

      Download the Student and Teacher models:

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      .. include:: ../_dapo_prepare.rst

      **3. Launch**

      Pass the local model and dataset paths via Hydra overrides to the math reasoning script:

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

   .. tab-item:: Async MC4 (4 GPUs)

      Actor uses GPU 0, SGLang rollout uses GPU 1, and the frozen Teacher uses GPUs 2–3.

      **1. Reuse Environment and Data**

      Reuse ``.venv-opd-sglang``, ``./Qwen3.5-2B``, ``./Qwen3.5-35B-A3B``, and ``./DAPO-17K.jsonl`` from the **Sync MC4 (8 GPUs)** tab, then activate the environment:

      .. code-block:: bash

         source .venv-opd-sglang/bin/activate

      **2. Launch**

      Start separate-GPU asynchronous MC4 training:

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

.. _opd-eval:

Evaluate Qwen3.5 MC4 Checkpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both MC4 presets leave ``data.val_data_paths`` unset, and async runs require offline evaluation. Export an FSDP2 checkpoint with ``examples/reasoning/export_qwen3_5_to_hf.py`` and evaluate the base and trained models with ``examples/reasoning/run_eval_math.sh`` under identical sampling settings.

.. dropdown:: Export and run standalone math evaluation

   ``eval_qwen3.5-2b-dapo`` uses GPUs 0–3 and evaluates the first 200 questions of ``./DAPO-17K.jsonl`` with 4 samples per question at temperature 1.0 (seed 42). Evaluate the base Student first:

   .. code-block:: bash

      bash examples/reasoning/run_eval_math.sh eval_qwen3.5-2b-dapo \
        rollout.model.model_path=./Qwen3.5-2B \
        'data.val_data_paths=[./DAPO-17K.jsonl]' \
        runner.experiment_name=qwen3.5-2b-base

   Both MC4 configs train for 160 steps and save every 40 steps, writing ``full_weights.pt`` at steps 40, 80, 120, and 160. Set ``EXPERIMENT_NAME`` to ``qwen3.5-2b-opd-mc4-pg`` (sync) or ``qwen3.5-2b-async-opd-mc4-pg`` (async) and export a checkpoint:

   .. code-block:: bash

      EXPERIMENT_NAME=qwen3.5-2b-opd-mc4-pg
      OPD_STEP=160
      python examples/reasoning/export_qwen3_5_to_hf.py \
        --base-model ./Qwen3.5-2B \
        --weights "./logs/${EXPERIMENT_NAME}/checkpoints/global_step_${OPD_STEP}/actor/model_state_dict/full_weights.pt" \
        --output-dir "./${EXPERIMENT_NAME}-step${OPD_STEP}"

   Evaluate the exported model on the same validation set:

   .. code-block:: bash

      bash examples/reasoning/run_eval_math.sh eval_qwen3.5-2b-dapo \
        rollout.model.model_path="./${EXPERIMENT_NAME}-step${OPD_STEP}" \
        'data.val_data_paths=[./DAPO-17K.jsonl]' \
        runner.experiment_name="${EXPERIMENT_NAME}-step${OPD_STEP}"

   The script writes aggregated results to ``./logs/math-eval/summary.json`` and ``./logs/math-eval/summary.csv``, and per-question outputs to ``./logs/math-eval/<experiment_name>/DAPO-17K.jsonl``.

   For external benchmarks, switch the config name to ``eval_qwen3.5-2b`` (AIME2025), ``eval_qwen3.5-2b-aime2026``, or ``eval_qwen3.5-2b-math500`` and pass a local Parquet or JSONL benchmark file through ``data.val_data_paths``.

Configuration Reference
~~~~~~~~~~~~~~~~~~~~~~~

.. dropdown:: Teacher device placement and compatibility (optional)

   Reserve explicit GPUs for each frozen Teacher under ``cluster.component_placement`` using the key ``teacher_<model key>``. In the 6-GPU FSDP recipe, GPUs 0–3 run Student components and GPUs 4–5 run one tensor-parallel Teacher replica:

   .. code-block:: yaml

      cluster:
        component_placement:
          actor,rollout,reward: 0-3
          teacher_default: 4-5
      distillation:
        enabled: true
        teacher_models:
          default:
            model_path: ./DeepSeek-R1-Distill-Qwen-7B
            num_replicas: 1
            inference:
              backend: vllm
              tensor_parallel_size: 2
              pipeline_parallel_size: 1
              max_model_len: 32768

   - **Device allocation:** allocate ``num_replicas × tensor_parallel_size × pipeline_parallel_size`` GPUs with each replica on one node. Teacher devices must be disjoint from every Student component (use explicit ranges instead of ``all``). Keep ``cluster.auto_scheduler: false`` if present. See :doc:`Component placement </rst_source/concepts/placement>` for syntax.
   - **Multi-teacher routing:** configure multiple entries under ``distillation.teacher_models`` and route each sample by ``distillation.teacher_key``.
   - **Tokenizer compatibility:** Teacher and Student must share the full contiguous token-to-ID mapping starting at 0. Each output head may be wider (for example, padded) as long as it covers every mapped ID, and EOS settings and chat templates may differ. Actor and rollout use the Student tokenizer, and the Teacher's ``max_model_len`` must allow at least one extra token beyond the longest prompt plus response.

.. dropdown:: Distillation objectives, sampling, and joint RL training (optional)

   All objective keys below live under ``distillation.distillation_loss`` unless another prefix is shown. The 6-GPU recipe starts with ``loss_mode: forward_kl_topk`` and ``topk: 64``:

   .. list-table:: Supported Objectives
      :header-rows: 1
      :widths: 35 65

      * - ``loss_mode``
        - Requirements
      * - ``forward_kl_topk``, ``forward_kl_topk_tail``
        - Direct distillation (``use_policy_gradient: false``). Positive ``topk`` uses Teacher or Student ranking (``topk_source``); ``topk: -1`` covers the full vocabulary.
      * - ``reverse_kl_topk``, ``reverse_kl_topk_tail``
        - Direct distillation (``use_policy_gradient: false``). Positive ``topk`` uses Student ranking; ``topk: -1`` covers the full vocabulary.
      * - ``k1`` (``kl``)
        - Sampled-token objective; requires ``use_policy_gradient: true``.
      * - ``k2`` (``mse``), ``k3`` (``low_var_kl``), ``abs``
        - Sampled-token objectives; support direct or policy-gradient training.

   Tail modes include probability mass outside the top-k support. Full-vocabulary targets can consume large host memory and transfer bandwidth, bounded per request by ``inference.max_payload_bytes``. Reverse, tail, and full-vocabulary modes require ``log_prob_min_clamp: null``. All modes use ``policy_loss_mode: vanilla`` and text-only inputs.

   When ``use_policy_gradient: true``, configure ``algorithm.sampling_params`` (and any rollout or per-request SGLang sampling overrides) as below (``top_k: 0`` also disables top-k):

   .. code-block:: yaml

      do_sample: true
      temperature: 1.0
      top_p: 1.0
      top_k: -1
      min_new_tokens: 0
      repetition_penalty: 1.0

   Policy-gradient training requires old Student logprobs: for synchronous single-sample runs, enable either ``rollout.return_logprobs: true`` or ``algorithm.recompute_logprobs: true`` (the direct-distillation FSDP recipe disables both).

   To combine distillation with task RL, set ``distillation.distillation_loss.use_task_rewards: true`` and configure the reward, advantage, and PPO fields as in :doc:`Qwen2.5 Math (PPO) <reasoning_ppo>` and :doc:`Training configuration </rst_source/reference/configuration>`. The combined objective adds ``distillation_loss_coef`` times the distillation loss to the task loss, while ``algorithm.use_valid_token_scale: true`` keeps task token weighting on entropy and reference-KL regularizers.

.. dropdown:: Multi-sample MC-K and asynchronous staleness tuning (optional)

   - **Multi-sample MC-K:** for sampled-token policy gradients, ``distillation.distillation_loss.mc_k`` sets the number of candidate tokens scored per position (default ``1``). With ``mc_k: 4`` (MC4), SGLang keeps the emitted token to extend the context and draws three more candidates with replacement from the Student distribution over valid IDs; the Actor averages all ``mc_k`` candidates with equal weight.
   - **Separate-GPU async execution:** ``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang`` sets ``runner.execution_mode: separate_async`` and overlaps rollout, Teacher scoring, and Actor updates. Async mode supports sampled-token policy-gradient objectives (single-sample or MC-K) and requires ``rollout.return_logprobs: true`` with ``algorithm.recompute_logprobs: false``; direct top-k distribution objectives require synchronous execution.
   - **Staleness control:** ``algorithm.staleness_threshold`` caps unfinished prompt groups at ``(staleness_threshold + 1) * data.rollout_batch_size`` (a threshold of 1 allows at most two in-flight batches). Set ``agentloop.max_actor_accept_staleness`` to drop completed groups whose weight version gap exceeds that limit. See :doc:`Async Agentic RL </rst_source/guides/async_agentic>` for async tuning concepts.

Visualization and Results
-------------------------

Inspect distillation metrics in TensorBoard: run ``tensorboard --logdir ./logs`` for the Sync MC4 and Async MC4 recipes, or ``tensorboard --logdir ../results`` for the Sync FSDP recipe.

- **Sync recipes:** watch ``actor/training/distillation/loss`` and ``actor/training/distillation/token_count``.
- **Async MC4:** watch ``train/distillation/loss`` and ``train/distillation/token_count``.

In a healthy run, ``token_count`` stays positive across steps and the distillation loss trends downward. To compare base and distilled accuracy, follow :ref:`Evaluate Qwen3.5 MC4 Checkpoints <opd-eval>` and compare ``pass@1`` and ``pass@4`` in ``./logs/math-eval/summary.json`` under the same validation set and sampling settings. See :doc:`Training metrics </rst_source/reference/metrics>` for shared rollout and training metrics.
