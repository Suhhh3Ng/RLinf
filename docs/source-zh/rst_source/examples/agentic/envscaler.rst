EnvScaler 工具调用 RL 与多 Teacher OPD
======================================

在 `EnvScaler <https://github.com/RUC-NLPIR/EnvScaler>`__ 的 2,550 个多轮工具调用场景上用 GRPO 训练 Qwen3 policy，或用两个领域专精的冻结 Teacher 在 EnvScaler 工具调用与 DAPO 数学推理混合任务上对 Qwen3-8B 做多 Teacher 在线策略蒸馏（MOPD）。每条 EnvScaler 轨迹从独立的业务数据库出发，policy 每轮调用一个工具，结束后按任务检查清单对最终状态评分。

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

      EnvScaler（191 个环境 · 2,550 个场景）

   .. grid-item-card:: 硬件
      :text-align: center

      1–8×GPU（GRPO）· 8×GPU（MOPD）

| **你将完成：** 安装 agentic 环境与 EnvScaler 代码 → 下载模型权重 → 启动 GRPO 训练、多 Teacher OPD 或分层评测。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · 各节点需通过相同路径读取可信的 EnvScaler 仓库与随仓库提供的 JSON 文件（环境与评分器会执行其中的 Python 代码）。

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
     - policy 开局拿到完整任务，逐步调用本地业务工具，提交最终回复后由检查清单评分。
   * - GRPO（对话模式）
     - ``train.yaml`` + ``agentloop.mode=conversational``
     - 兼容 OpenAI Chat Completions 的用户模拟服务持有隐藏目标，回答追问并以 ``###STOP###`` 结束对话；最终状态使用相同的本地检查清单评分。
   * - 多 Teacher OPD（MOPD）
     - ``examples/agent/envscaler/config/train_qwen3_8b_mopd.yaml``
     - 在 EnvScaler 工具调用（``teacher_tooluse``）和 DAPO 数学推理（``teacher_math``）上联合蒸馏 Qwen3-8B；另提供 ``train_qwen3_8b_mopd_k1_pg`` 与 ``train_qwen3_8b_mopd_student_top64_bp`` 预设。
   * - 评测
     - ``examples/agent/envscaler/config/eval_qwen3_8b.yaml``
     - 对所有 EnvScaler 环境分层采样并评测，在 ``summary.json`` 输出 ``pass@1`` 与 ``pass@4``。

安装与运行
----------

中国大陆用户在 ``install.sh`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。

.. tab-set::

   .. tab-item:: GRPO（Qwen3-1.7B）

      **1. 安装环境**

      安装带 SGLang 的 agentic 环境，检出固定版本的 EnvScaler，并将其环境目录加入 ``PYTHONPATH``：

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

      在仓库根目录启动非对话模式 GRPO 训练：

      .. code-block:: bash

         python examples/agent/envscaler/train.py \
           rollout.model.model_path=./Qwen3-1.7B

      .. dropdown:: 对话模式与评测（可选）

         对话模式需要在各节点启动 Ray 前设置用户模拟服务地址和密钥，再传入 ``agentloop.mode=conversational``：

         .. code-block:: bash

            export USER_OPENAI_BASE_URL=http://user-model-host:8000/v1
            export USER_OPENAI_API_KEY="YOUR_KEY"
            python examples/agent/envscaler/train.py \
              rollout.model.model_path=./Qwen3-1.7B \
              agentloop.mode=conversational \
              agentloop.user_model=YOUR_SERVED_MODEL

         使用分层评测脚本评估训练后的 Hugging Face checkpoint：

         .. code-block:: bash

            python examples/agent/envscaler/eval.py \
              --config-name eval_qwen3_8b \
              rollout.model.model_path=./Qwen3-1.7B

   .. tab-item:: 多 Teacher OPD（Qwen3-8B）

      **1. 安装环境**

      复用与 GRPO 相同的 SGLang agentic 环境和固定版本 EnvScaler。使用 Student top-k 预设（``train_qwen3_8b_mopd_student_top64_bp``）时，确认已应用 SGLang 逐位置评分补丁（见 :doc:`LLM On-Policy 蒸馏 <math_reasoning/opd>`）。

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang && source .venv/bin/activate
         git clone https://github.com/RUC-NLPIR/EnvScaler.git ../EnvScaler
         git -C ../EnvScaler checkout 7ab81e557c5992d62d4533e81bfec3d2ca0ae24b
         export ENVSCALER_ROOT="$(cd ../EnvScaler && pwd)"
         export PYTHONPATH="$PWD:$ENVSCALER_ROOT/interact_with_env:${PYTHONPATH:-}"
         uv pip install openai python-dotenv

      **2. 下载模型**

      准备 Student（``Qwen3-8B``）、DAPO 数学 JSONL 数据集，以及两个与 Qwen3 tokenizer 一致的冻结 Teacher（分别负责工具调用与数学推理）：

      .. code-block:: bash

         hf download Qwen/Qwen3-8B --local-dir ./Qwen3-8B

      **3. 启动训练**

      ``train_qwen3_8b_mopd.yaml`` 将 FSDP2 Actor 与 SGLang rollout 放在 GPU 0–5，``teacher_tooluse`` 放在 GPU 6，``teacher_math`` 放在 GPU 7：

      .. code-block:: bash

         python examples/agent/envscaler/train_mopd.py \
           --config-name train_qwen3_8b_mopd \
           rollout.model.model_path=./Qwen3-8B \
           data.math_data_path=./DAPO-17K.jsonl \
           distillation.teacher_models.tooluse.model_path=./Agent-Reflex-8B \
           distillation.teacher_models.math.model_path=./Composition-RL-8B

      .. dropdown:: 其他 MOPD 损失预设（可选）

         将 ``--config-name`` 改为 ``train_qwen3_8b_mopd_k1_pg`` 可切换为采样 token policy-gradient OPD，改为 ``train_qwen3_8b_mopd_student_top64_bp`` 可切换为 Student top-64 分布蒸馏。

可视化与结果
------------

运行 ``tensorboard --logdir ./logs`` 查看奖励、轮数与各 Teacher 蒸馏曲线。GRPO 重点关注检查清单奖励与响应长度；MOPD 同时关注 ``actor/training/distillation/loss`` 及 ``distillation/tooluse/*``、``distillation/math/*`` 分源指标。

训练前后用相同随机种子和采样参数运行 ``examples/agent/envscaler/eval.py`` 对比 ``pass@1`` 与 ``pass@4``。通用指标说明见 :doc:`训练指标 </rst_source/reference/metrics>`。
