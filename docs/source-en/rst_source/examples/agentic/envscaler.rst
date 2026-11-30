EnvScaler Tool-Calling RL and Multi-Teacher OPD
===============================================

Train Qwen3 policies on `EnvScaler <https://github.com/RUC-NLPIR/EnvScaler>`__'s 2,550 multi-turn tool-calling scenarios with GRPO, or distill Qwen3-8B jointly across EnvScaler tool use and DAPO math reasoning using two specialized frozen Teachers (multi-teacher on-policy distillation, MOPD; see :doc:`LLM On-Policy Distillation (OPD) <math_reasoning/opd>`). Each EnvScaler episode starts from an isolated business database, executes one tool call per turn, and scores the final state against the task checklist.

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

| **What you'll do:** install the agentic stack and EnvScaler checkout → download checkpoints → launch GRPO, multi-teacher OPD, or evaluation.
| **Prerequisites:** :doc:`Installation & Hardware </rst_source/start/installation>` · Place the EnvScaler checkout and its bundled JSON files at the same path on every node (and export ``ENVSCALER_ROOT`` and ``PYTHONPATH`` on every node before starting Ray).

.. warning::

   EnvScaler executes Python environment definitions and checklist validators loaded from its bundled JSON files. Use only a trusted EnvScaler checkout.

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
     - Distills Qwen3-8B with Teacher top-32 forward KL (``forward_kl_topk``) on EnvScaler tool use (``teacher_tooluse``) and DAPO math reasoning (``teacher_math``); also includes ``train_qwen3_8b_mopd_k1_pg`` and ``train_qwen3_8b_mopd_student_top64_bp``.
   * - Evaluation
     - ``examples/agent/envscaler/config/eval_qwen3_8b.yaml``
     - Evaluates across the 51 RL environments (2,550 scenarios) from the 191-environment checkout, drawing ``evaluation.tasks_per_environment`` tasks (default ``1``) from each environment.

Setup and Run
-------------

In mainland China, append ``--use-mirror`` to ``install.sh`` and run ``export HF_ENDPOINT=https://hf-mirror.com`` before ``hf download``. Prebuilt images are available on `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__.

.. tab-set::

   .. tab-item:: GRPO (Qwen3-1.7B)

      **1. Install**

      Install the RLinf agentic environment with SGLang, check out the pinned EnvScaler revision, and export ``ENVSCALER_ROOT`` and ``PYTHONPATH`` (re-export both in any new training or evaluation shell):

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

      ``train.yaml`` uses all visible GPUs on one node by default (1–8 GPUs via ``cluster.component_placement`` set to ``all``). Launch from the repository root:

      .. code-block:: bash

         python examples/agent/envscaler/train.py \
           rollout.model.model_path=./Qwen3-1.7B \
           runner.experiment_name=envscaler-grpo

      .. dropdown:: Conversational mode (optional)

         For conversational rollouts, export the OpenAI-compatible simulated user endpoint (``USER_OPENAI_BASE_URL``) and API key (``USER_OPENAI_API_KEY``) on every node before starting Ray, then pass ``agentloop.mode=conversational`` and ``agentloop.user_model``.

         Replace ``<user-model-host>``, ``<your-api-key>``, and ``<served-model-name>`` with your service settings:

         .. code-block:: bash

            export USER_OPENAI_BASE_URL="http://<user-model-host>:8000/v1"
            export USER_OPENAI_API_KEY="<your-api-key>"
            python examples/agent/envscaler/train.py \
              rollout.model.model_path=./Qwen3-1.7B \
              agentloop.mode=conversational \
              agentloop.user_model="<served-model-name>" \
              runner.experiment_name=envscaler-grpo-conv

      .. dropdown:: Evaluate before and after training

         ``eval_qwen3_8b`` is shared across Qwen3 sizes, uses GPUs 0–1 by default (change ``rollout,reward: 0-1`` to ``0`` on a 1-GPU host), and writes results to ``./logs/<experiment_name>/summary.json`` and ``trajectories.jsonl``. Evaluate the base model:

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B \
              runner.experiment_name=envscaler-grpo-base

         Default 1-epoch training over 2,550 scenarios with batch size 16 runs 159 steps and saves every 25 steps, so step ``150`` is the latest saved checkpoint. Set ``EXPERIMENT_NAME`` to the ``runner.experiment_name`` from your training run (for example, ``envscaler-grpo-conv`` for conversational mode) and ``GRPO_STEP`` to the checkpoint step to export:

         .. code-block:: bash

            EXPERIMENT_NAME=envscaler-grpo
            GRPO_STEP=150
            GRPO_WEIGHTS="./logs/${EXPERIMENT_NAME}/checkpoints/global_step_${GRPO_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-1.7B \
              --weights "$GRPO_WEIGHTS" --output-dir ./Qwen3-1.7B-envscaler

         Evaluate the exported model with the same sampling settings and seed, then compare ``./logs/envscaler-grpo-base/summary.json`` and ``./logs/envscaler-grpo-trained/summary.json``:

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B-envscaler \
              runner.experiment_name=envscaler-grpo-trained

   .. tab-item:: Multi-Teacher OPD (Qwen3-8B)

      **1. Install**

      Reuse the SGLang agentic environment and pinned EnvScaler checkout from the **GRPO (Qwen3-1.7B)** tab. In any new shell, activate ``.venv`` and export ``ENVSCALER_ROOT`` and ``PYTHONPATH``:

      .. code-block:: bash

         source .venv/bin/activate
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"

      For the Student top-k variant (``train_qwen3_8b_mopd_student_top64_bp``), confirm the :ref:`SGLang per-position scoring patch <opd-sglang-patch>` is applied.

      **2. Download**

      Download the Student (Qwen3-8B), the tool-use Teacher (Agent-Reflex-8B for ``teacher_tooluse``), and the math Teacher (Composition-RL-8B for ``teacher_math``). ``train_qwen3_8b_mopd.yaml`` reads these directories directly:

      .. code-block:: bash

         hf download Qwen/Qwen3-8B --local-dir ./Qwen3-8B
         hf download dongguanting/Agent-Reflex-8B --local-dir ./Agent-Reflex-8B
         hf download xx18/Composition-RL-8B --local-dir ./Composition-RL-8B

      .. include:: _dapo_prepare.rst

      **3. Launch**

      ``train_qwen3_8b_mopd.yaml`` places the FSDP2 Actor and SGLang rollout on GPUs 0–5, ``teacher_tooluse`` on GPU 6, and ``teacher_math`` on GPU 7:

      .. code-block:: bash

         python examples/agent/envscaler/train_mopd.py \
           --config-name train_qwen3_8b_mopd

      .. dropdown:: Alternative MOPD loss presets (optional)

         All MOPD presets write checkpoints and logs under ``./logs/MOPD/<experiment_name>``. Pass ``--config-name`` to pick an objective:

         - ``train_qwen3_8b_mopd`` (default): Teacher top-32 ``forward_kl_topk`` (``qwen3-8b-envscaler-dapo-mopd``).
         - ``train_qwen3_8b_mopd_k1_pg``: sampled-token policy-gradient OPD (``qwen3-8b-envscaler-dapo-mopd-k1-pg``).
         - ``train_qwen3_8b_mopd_student_top64_bp``: Student top-64 distribution distillation (``qwen3-8b-envscaler-dapo-mopd-student-top64-bp``).

      .. dropdown:: Evaluate before and after training

         Evaluate the base model (writes ``./logs/envscaler-mopd-base/summary.json``):

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B \
              runner.experiment_name=envscaler-mopd-base

         MOPD trains for 130 steps and saves every 25 steps, so step 125 is the latest saved checkpoint. Set ``EXPERIMENT_NAME`` to the experiment name of your MOPD preset above (default ``qwen3-8b-envscaler-dapo-mopd``) and ``MOPD_STEP`` to the checkpoint step to export:

         .. code-block:: bash

            EXPERIMENT_NAME=qwen3-8b-envscaler-dapo-mopd
            MOPD_STEP=125
            MOPD_WEIGHTS="./logs/MOPD/${EXPERIMENT_NAME}/checkpoints/global_step_${MOPD_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-8B \
              --weights "$MOPD_WEIGHTS" --output-dir ./Qwen3-8B-envscaler

         Evaluate the exported model with the same sampling settings and seed, then compare ``./logs/envscaler-mopd-base/summary.json`` and ``./logs/envscaler-mopd-trained/summary.json``:

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B-envscaler \
              runner.experiment_name=envscaler-mopd-trained

Visualization and Results
-------------------------

Inspect reward, turn count, and per-teacher distillation curves in TensorBoard with ``tensorboard --logdir ./logs``.

- **GRPO:** watch rollout checklist rewards and turn counts; in a healthy run, checklist rewards remain non-zero and trend upward as turns stabilize.
- **MOPD:** watch ``train/distillation/loss`` and ``train/distillation/token_count`` alongside per-source curves under ``train/distillation/tooluse/*`` and ``train/distillation/math/*``. In a healthy run, ``token_count`` stays positive, distillation loss trends downward, and both task sources log active updates.

Compare ``pass@1`` and ``pass@4`` across the base and trained ``./logs/<experiment_name>/summary.json`` files. See :doc:`Training metrics </rst_source/reference/metrics>` for shared rollout and training metrics.
