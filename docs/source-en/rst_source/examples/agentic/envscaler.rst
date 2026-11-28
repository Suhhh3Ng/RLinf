EnvScaler Tool-Calling RL and Multi-Teacher OPD
===============================================

Train Qwen3 policies on `EnvScaler <https://github.com/RUC-NLPIR/EnvScaler>`__'s 2,550 multi-turn tool-calling scenarios with GRPO, or distill Qwen3-8B jointly across EnvScaler tool use and DAPO math reasoning using two specialized frozen Teachers. Each EnvScaler episode starts from an isolated business database, executes one tool call per turn, and scores the final state against the task checklist.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Model
      :text-align: center

      Qwen3-1.7B · Qwen3-8B (FSDP2 + SGLang)

   .. grid-item-card:: Algorithm
      :text-align: center

      GRPO · Multi-Teacher OPD

   .. grid-item-card:: Environment
      :text-align: center

      191 EnvScaler environments, including 51 with 2,550 RL scenarios

   .. grid-item-card:: Hardware
      :text-align: center

      1–8×GPU (GRPO) · 8×GPU (MOPD)

| **What you'll do:** install the agentic stack and EnvScaler checkout → download checkpoints → launch GRPO, multi-teacher OPD, or stratified evaluation.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · Make the trusted EnvScaler checkout and its bundled JSON files available at the same path on every node (EnvScaler executes Python environment definitions and checklist validators from those files).

Tasks and Modes
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Workflow
     - Config
     - Description
   * - GRPO (non-conversational)
     - ``examples/agent/envscaler/config/train.yaml``
     - The policy reads the full task up front, calls local business tools across turns, and submits a final reply scored by the environment checklist.
   * - GRPO (conversational)
     - ``train.yaml`` + ``agentloop.mode=conversational``
     - An OpenAI-compatible simulated user holds the private goal, answers clarifying questions, and ends the episode with ``###STOP###``; the same checklist scores the final database state.
   * - Multi-Teacher OPD (MOPD)
     - ``examples/agent/envscaler/config/train_qwen3_8b_mopd.yaml``
     - Distills Qwen3-8B jointly on EnvScaler tool use (``teacher_tooluse``) and DAPO math reasoning (``teacher_math``); supports ``train_qwen3_8b_mopd_k1_pg`` and ``train_qwen3_8b_mopd_student_top64_bp`` variants.
   * - Evaluation
     - ``examples/agent/envscaler/config/eval_qwen3_8b.yaml``
     - The repository has 191 environments. The default ``rl_scenario_metadata.json`` covers 2,550 scenarios across 51 RL environments. Evaluation draws ``tasks_per_environment`` tasks from each of those 51 environments.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.

.. tab-set::

   .. tab-item:: GRPO (Qwen3-1.7B)

      **1. Install**

      Install the RLinf agentic environment with SGLang, check out the pinned EnvScaler revision, and add its environment package to ``PYTHONPATH``:

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang && source .venv/bin/activate
         git clone https://github.com/RUC-NLPIR/EnvScaler.git ../EnvScaler
         git -C ../EnvScaler checkout 7ab81e557c5992d62d4533e81bfec3d2ca0ae24b
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"
         uv pip install openai python-dotenv

      **2. Download**

      Download the base Qwen3-1.7B checkpoint:

      .. code-block:: bash

         hf download Qwen/Qwen3-1.7B --local-dir ./Qwen3-1.7B

      **3. Launch**

      Start non-conversational GRPO training from the repository root:

      .. code-block:: bash

         python examples/agent/envscaler/train.py \
           rollout.model.model_path=./Qwen3-1.7B \
           runner.experiment_name=envscaler-grpo

      .. dropdown:: Conversational mode (optional)

         For conversational rollouts, export the simulated user endpoint on every node before starting Ray, then pass ``agentloop.mode=conversational``:

         .. code-block:: bash

            export USER_OPENAI_BASE_URL=http://user-model-host:8000/v1
            export USER_OPENAI_API_KEY="YOUR_KEY"
            python examples/agent/envscaler/train.py \
              rollout.model.model_path=./Qwen3-1.7B \
              agentloop.mode=conversational \
              agentloop.user_model=YOUR_SERVED_MODEL

      .. dropdown:: Evaluate before and after training

         Evaluate the base model.

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B \
              runner.experiment_name=envscaler-grpo-base

         Set ``GRPO_STEP`` to the training step of the checkpoint to export.

         .. code-block:: bash

            GRPO_STEP=200
            GRPO_WEIGHTS="./logs/envscaler-grpo/checkpoints/global_step_${GRPO_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-1.7B \
              --weights "$GRPO_WEIGHTS" --output-dir ./Qwen3-1.7B-envscaler

         Evaluate the exported model with the same sampling settings and seed. Compare the two ``summary.json`` files.

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B-envscaler \
              runner.experiment_name=envscaler-grpo-trained

   .. tab-item:: Multi-Teacher OPD (Qwen3-8B)

      **1. Install**

      Use the same SGLang agentic environment and pinned EnvScaler checkout as the GRPO tab. For the Student top-k variant (``train_qwen3_8b_mopd_student_top64_bp``), ensure the SGLang per-position scoring patch is applied (see :doc:`LLM On-Policy Distillation <math_reasoning/opd>`).

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang && source .venv/bin/activate
         git clone https://github.com/RUC-NLPIR/EnvScaler.git ../EnvScaler
         git -C ../EnvScaler checkout 7ab81e557c5992d62d4533e81bfec3d2ca0ae24b
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"
         uv pip install openai python-dotenv

      **2. Download**

      Download the Student and both Teachers. The config uses these model directories directly.

      .. code-block:: bash

         hf download Qwen/Qwen3-8B --local-dir ./Qwen3-8B
         hf download dongguanting/Agent-Reflex-8B --local-dir ./Agent-Reflex-8B
         hf download xx18/Composition-RL-8B --local-dir ./Composition-RL-8B

      Download and convert the DAPO math dataset to ``DAPO-17K.jsonl`` for ``data.math_data_path``.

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

      **3. Launch**

      ``train_qwen3_8b_mopd.yaml`` places the FSDP2 Actor and SGLang rollout on GPUs 0–5, ``teacher_tooluse`` on GPU 6, and ``teacher_math`` on GPU 7:

      .. code-block:: bash

         python examples/agent/envscaler/train_mopd.py \
           --config-name train_qwen3_8b_mopd

      .. dropdown:: Alternative MOPD loss presets (optional)

         Switch ``--config-name`` to ``train_qwen3_8b_mopd_k1_pg`` for sampled-token policy-gradient OPD, or ``train_qwen3_8b_mopd_student_top64_bp`` for Student top-64 distribution distillation.

      .. dropdown:: Evaluate before and after training

         Evaluate the base model.

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B \
              runner.experiment_name=envscaler-mopd-base

         Set ``MOPD_STEP`` to the training step of the checkpoint to export.

         .. code-block:: bash

            MOPD_STEP=125
            MOPD_WEIGHTS="./logs/MOPD/qwen3-8b-envscaler-dapo-mopd/checkpoints/global_step_${MOPD_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-8B \
              --weights "$MOPD_WEIGHTS" --output-dir ./Qwen3-8B-envscaler

         Evaluate the exported model with the same sampling settings and seed. Compare the two ``summary.json`` files.

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B-envscaler \
              runner.experiment_name=envscaler-mopd-trained

Visualization and Results
-------------------------

Inspect reward, turn count, and per-teacher distillation curves in TensorBoard (``tensorboard --logdir ./logs``). For GRPO, watch rollout checklist rewards and response lengths; for MOPD, watch ``train/distillation/loss`` alongside per-source metrics under ``train/distillation/tooluse/*`` and ``train/distillation/math/*``.

Compare ``pass@1`` and ``pass@4`` in the two evaluation summaries. See :doc:`Training metrics </rst_source/reference/metrics>` for shared rollout and training metrics.
