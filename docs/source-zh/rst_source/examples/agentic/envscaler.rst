EnvScaler 工具调用 RL 与多 Teacher OPD
======================================

在 `EnvScaler <https://github.com/RUC-NLPIR/EnvScaler>`__ 的 2,550 个多轮工具调用场景上用 GRPO 训练 Qwen3 policy，或用两个领域专精的冻结 Teacher 在工具调用与 DAPO 数学任务上对 Qwen3-8B 做多 Teacher on-policy 蒸馏（MOPD，详见 :doc:`LLM On-Policy 蒸馏（OPD） <math_reasoning/opd>`）。每条 EnvScaler 轨迹都在独立业务数据库上运行，policy 每轮调用一个工具，结束后按任务检查清单对最终状态评分。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen3-1.7B · Qwen3-8B（FSDP2 + SGLang）

   .. grid-item-card:: 算法
      :text-align: center

      GRPO · 多 Teacher OPD

   .. grid-item-card:: 环境
      :text-align: center

      EnvScaler 共 191 个环境，RL 数据覆盖 51 个环境的 2,550 个场景

   .. grid-item-card:: 硬件
      :text-align: center

      1–8×GPU（GRPO）· 8×GPU（MOPD）

| **你将完成：** 安装 agentic 环境与 EnvScaler 代码 → 下载模型权重 → 启动 GRPO 训练、多 Teacher OPD 或评测。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · 各节点须在相同路径下放置 EnvScaler 仓库及其附带的 JSON 文件（多节点启动 Ray 前需在各节点导出 ``ENVSCALER_ROOT`` 与 ``PYTHONPATH``）。

.. warning::

   EnvScaler 环境与评分器会执行附带 JSON 文件中的 Python 代码，请仅使用可信的 EnvScaler 仓库版本。

任务与模式
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - 工作流
     - 配置文件
     - 说明
   * - GRPO（非对话模式）
     - ``examples/agent/envscaler/config/train.yaml``
     - policy 一开始接收完整任务，逐步调用本地业务工具，提交最终回复后由检查清单评分。
   * - GRPO（对话模式）
     - ``train.yaml`` + ``agentloop.mode=conversational``
     - 兼容 OpenAI Chat Completions 的用户模拟服务掌握隐藏目标，在对话中回答模型的追问并以 ``###STOP###`` 结束对话；最终状态使用相同的本地检查清单评分。
   * - 多 Teacher OPD（MOPD）
     - ``examples/agent/envscaler/config/train_qwen3_8b_mopd.yaml``
     - 以 Teacher top-32 forward KL（``forward_kl_topk``）在 EnvScaler 工具调用（``teacher_tooluse``）和 DAPO 数学推理（``teacher_math``）上联合蒸馏 Qwen3-8B；另提供 ``train_qwen3_8b_mopd_k1_pg`` 与 ``train_qwen3_8b_mopd_student_top64_bp`` 预设。
   * - 评测
     - ``examples/agent/envscaler/config/eval_qwen3_8b.yaml``
     - 从仓库 191 个环境中的 51 个 RL 环境（共 2,550 个场景）各抽取 ``evaluation.tasks_per_environment`` 条任务（默认为 ``1``）。

安装与运行
----------

中国大陆用户在 ``install.sh`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。

.. tab-set::

   .. tab-item:: GRPO（Qwen3-1.7B）

      **1. 安装环境**

      安装带 SGLang 的 agentic 环境，检出固定版本的 EnvScaler，并导出 ``ENVSCALER_ROOT`` 和 ``PYTHONPATH``\ （每次新开训练或评测终端时重新导出）：

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang && source .venv/bin/activate
         git clone https://github.com/RUC-NLPIR/EnvScaler.git ../EnvScaler
         git -C ../EnvScaler checkout 7ab81e557c5992d62d4533e81bfec3d2ca0ae24b
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"
         uv pip install openai python-dotenv

      **2. 下载模型**

      下载基础 Qwen3-1.7B checkpoint：

      .. code-block:: bash

         hf download Qwen/Qwen3-1.7B --local-dir ./Qwen3-1.7B

      **3. 启动训练**

      ``train.yaml`` 默认使用单节点上的全部可见 GPU（1–8 张，``cluster.component_placement`` 设为 ``all``）。在仓库根目录运行：

      .. code-block:: bash

         python examples/agent/envscaler/train.py \
           rollout.model.model_path=./Qwen3-1.7B \
           runner.experiment_name=envscaler-grpo

      .. dropdown:: 对话模式（可选）

         对话模式需在各节点启动 Ray 前导出兼容 OpenAI 的用户模拟服务地址（``USER_OPENAI_BASE_URL``）和密钥（``USER_OPENAI_API_KEY``），并传入 ``agentloop.mode=conversational`` 与 ``agentloop.user_model``。

         按实际服务替换 ``<user-model-host>``、``<your-api-key>`` 与 ``<served-model-name>``：

         .. code-block:: bash

            export USER_OPENAI_BASE_URL="http://<user-model-host>:8000/v1"
            export USER_OPENAI_API_KEY="<your-api-key>"
            python examples/agent/envscaler/train.py \
              rollout.model.model_path=./Qwen3-1.7B \
              agentloop.mode=conversational \
              agentloop.user_model="<served-model-name>" \
              runner.experiment_name=envscaler-grpo-conv

      .. dropdown:: 评测训练前后的模型

         ``eval_qwen3_8b`` 适用于各尺寸的 Qwen3 模型，默认使用 GPU 0–1（单卡主机将配置中的 ``rollout,reward: 0-1`` 改为 ``0``），结果写入 ``./logs/<experiment_name>/summary.json`` 和 ``trajectories.jsonl``。先评测基座模型：

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B \
              runner.experiment_name=envscaler-grpo-base

         默认 1 个 epoch 在 2,550 个场景上以 batch 16 训练 159 步、每 25 步保存一次，最新 checkpoint 为第 ``150`` 步。将 ``EXPERIMENT_NAME`` 设为训练时的 ``runner.experiment_name``\ （例如对话模式为 ``envscaler-grpo-conv``），并设置待导出的 ``GRPO_STEP``：

         .. code-block:: bash

            EXPERIMENT_NAME=envscaler-grpo
            GRPO_STEP=150
            GRPO_WEIGHTS="./logs/${EXPERIMENT_NAME}/checkpoints/global_step_${GRPO_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-1.7B \
              --weights "$GRPO_WEIGHTS" --output-dir ./Qwen3-1.7B-envscaler

         用相同的采样参数和种子评测导出后的模型，再对比 ``./logs/envscaler-grpo-base/summary.json`` 与 ``./logs/envscaler-grpo-trained/summary.json``：

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B-envscaler \
              runner.experiment_name=envscaler-grpo-trained

   .. tab-item:: 多 Teacher OPD（Qwen3-8B）

      **1. 安装环境**

      复用 **GRPO（Qwen3-1.7B）** 标签页中的 SGLang agentic 环境和固定版本 EnvScaler。在新终端激活 ``.venv`` 并导出 ``ENVSCALER_ROOT`` 与 ``PYTHONPATH``：

      .. code-block:: bash

         source .venv/bin/activate
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"

      使用 Student top-k 预设（``train_qwen3_8b_mopd_student_top64_bp``）时，确认已应用 :ref:`SGLang 逐位置评分补丁 <opd-sglang-patch>`。

      **2. 下载模型与数据**

      下载 Student（Qwen3-8B）、工具调用 Teacher（Agent-Reflex-8B，对应 ``teacher_tooluse``）和数学 Teacher（Composition-RL-8B，对应 ``teacher_math``）。``train_qwen3_8b_mopd.yaml`` 会直接读取这三个模型目录：

      .. code-block:: bash

         hf download Qwen/Qwen3-8B --local-dir ./Qwen3-8B
         hf download dongguanting/Agent-Reflex-8B --local-dir ./Agent-Reflex-8B
         hf download xx18/Composition-RL-8B --local-dir ./Composition-RL-8B

      .. include:: _dapo_prepare.rst

      **3. 启动训练**

      ``train_qwen3_8b_mopd.yaml`` 将 FSDP2 Actor 与 SGLang rollout 放在 GPU 0–5，``teacher_tooluse`` 放在 GPU 6，``teacher_math`` 放在 GPU 7：

      .. code-block:: bash

         python examples/agent/envscaler/train_mopd.py \
           --config-name train_qwen3_8b_mopd

      .. dropdown:: 其他 MOPD Loss 预设（可选）

         所有 MOPD 预设均把日志和 checkpoint 写入 ``./logs/MOPD/<experiment_name>``。通过 ``--config-name`` 切换训练目标：

         - ``train_qwen3_8b_mopd``\ （默认）：Teacher top-32 的 ``forward_kl_topk``\ （实验名 ``qwen3-8b-envscaler-dapo-mopd``）。
         - ``train_qwen3_8b_mopd_k1_pg``：采样 token policy-gradient OPD（实验名 ``qwen3-8b-envscaler-dapo-mopd-k1-pg``）。
         - ``train_qwen3_8b_mopd_student_top64_bp``：Student top-64 分布蒸馏（实验名 ``qwen3-8b-envscaler-dapo-mopd-student-top64-bp``）。

      .. dropdown:: 评测训练前后的模型

         先评测基座模型（结果写入 ``./logs/envscaler-mopd-base/summary.json``）：

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B \
              runner.experiment_name=envscaler-mopd-base

         MOPD 共训练 130 步、每 25 步保存一次，最新 checkpoint 为第 125 步。将 ``EXPERIMENT_NAME`` 设为上方对应预设的实验名（默认为 ``qwen3-8b-envscaler-dapo-mopd``），并设置待导出的 ``MOPD_STEP``：

         .. code-block:: bash

            EXPERIMENT_NAME=qwen3-8b-envscaler-dapo-mopd
            MOPD_STEP=125
            MOPD_WEIGHTS="./logs/MOPD/${EXPERIMENT_NAME}/checkpoints/global_step_${MOPD_STEP}/actor/model_state_dict/full_weights.pt"
            python examples/agent/envscaler/export_hf.py --base-model ./Qwen3-8B \
              --weights "$MOPD_WEIGHTS" --output-dir ./Qwen3-8B-envscaler

         用相同的采样参数和种子评测导出后的模型，再对比 ``./logs/envscaler-mopd-base/summary.json`` 与 ``./logs/envscaler-mopd-trained/summary.json``：

         .. code-block:: bash

            python examples/agent/envscaler/eval.py --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-8B-envscaler \
              runner.experiment_name=envscaler-mopd-trained

可视化与结果
------------

运行 ``tensorboard --logdir ./logs`` 查看奖励、轮数与各 Teacher 蒸馏曲线。

- **GRPO**：关注 rollout 检查清单奖励与交互轮数；正常训练时，检查清单奖励保持非零并逐步上升，交互轮数趋于稳定。
- **MOPD**：同时关注 ``train/distillation/loss``、``train/distillation/token_count``，以及 ``train/distillation/tooluse/*`` 和 ``train/distillation/math/*`` 各任务来源的指标。正常训练时，``token_count`` 持续为正、蒸馏 loss 呈下降趋势，两类任务来源均有持续更新。

对比训练前后 ``./logs/<experiment_name>/summary.json`` 中的 ``pass@1`` 和 ``pass@4``。通用指标说明见 :doc:`训练指标 </rst_source/reference/metrics>`。
