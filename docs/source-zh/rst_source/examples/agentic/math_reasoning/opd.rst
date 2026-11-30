LLM On-Policy 蒸馏（OPD）
=========================

用冻结 Teacher 的评分，在 Student 自生成的数学推理回答上做 on-policy 蒸馏。本页提供三套可直接运行的配方：6 卡同步 FSDP（top-k KL）、8 卡同步 MC4（4 候选采样 policy gradient）与 4 卡异步 MC4。

概览
----

Student 生成回答，一个或多个冻结 Teacher 对同一上下文打分，Actor 只更新 Student。训练可以只使用蒸馏信号，也可以结合任务奖励联合优化；多 Teacher 工具调用与数学混合蒸馏见 :doc:`EnvScaler <../envscaler>`。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      DeepSeek-R1-Distill-Qwen（1.5B / 7B）· Qwen3.5（2B / 35B-A3B）

   .. grid-item-card:: 算法
      :text-align: center

      On-policy 蒸馏，可结合任务奖励训练

   .. grid-item-card:: 数据
      :text-align: center

      AReaL-boba · DAPO-Math-17k

   .. grid-item-card:: 硬件
      :text-align: center

      6×GPU（同步 FSDP）· 8×GPU（同步 MC4）· 4×GPU（异步 MC4）

| **你将完成：** 安装 vLLM 或 SGLang 环境 → 下载 Student、Teacher 与数据集 → 启动同步或异步 OPD 训练 → 导出并评测 checkpoint。
| **前置条件：** :doc:`安装与硬件参考 </rst_source/start/installation>` · 单节点，按所选配方准备 4、6 或 8 张 GPU（Qwen3.5-35B-A3B 建议 80 GB 显存 GPU）· 自定义师生模型组合须共享 token ID 映射。

.. list-table:: 任务
   :header-rows: 1
   :widths: 17 28 29 26

   * - 配方
     - 配置文件
     - 模型与数据
     - 后端与 GPU
   * - 同步 FSDP（top-k KL）
     - ``qwen2.5-1.5b-opd-fsdp``
     - DeepSeek-R1-Distill-Qwen-1.5B ← 7B · AReaL-boba
     - FSDP + vLLM · 6 张 GPU（0–3 Student，4–5 Teacher）
   * - 同步 MC4（4 候选 PG）
     - ``qwen3.5-2b-opd-mc4-pg-fsdp2-sglang``
     - Qwen3.5-2B ← Qwen3.5-35B-A3B · DAPO-Math-17k
     - FSDP2 + SGLang · 8 张 GPU（2–7 Student，0–1 Teacher）
   * - 异步 MC4（4 候选 PG）
     - ``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang``
     - Qwen3.5-2B ← Qwen3.5-35B-A3B · DAPO-Math-17k
     - FSDP2 + SGLang · 4 张 GPU（0 Actor，1 Rollout，2–3 Teacher）

安装与运行
----------

中国大陆用户在 ``install.sh`` 末尾追加 ``--use-mirror``，并在 ``hf download`` 前执行 ``export HF_ENDPOINT=https://hf-mirror.com``。预构建镜像见 `Docker Hub <https://hub.docker.com/r/rlinf/rlinf>`__。

.. _opd-sglang-patch:

多候选 MC-K（如 MC4）和 Student top-k 目标都依赖带逐位置评分补丁的 SGLang ``0.5.12.post1``。``requirements/install.sh`` 会自动打上补丁；手工安装后需运行 ``bash requirements/patches/apply_sglang.sh``。

.. tab-set::

   .. tab-item:: 同步 FSDP（6 张 GPU）

      Actor、rollout 和 reward 使用 GPU 0–3，冻结的 Teacher 使用 GPU 4–5。

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine vllm --venv .venv-opd-vllm
         source .venv-opd-vllm/bin/activate

      **2. 下载模型与数据**

      下载 Student、Teacher 和 AReaL-boba 题目。``qwen2.5-1.5b-opd-fsdp.yaml`` 默认读取这些 ``./`` 路径，启动时无需额外覆盖路径参数：

      .. code-block:: bash

         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ./DeepSeek-R1-Distill-Qwen-1.5B
         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --local-dir ./DeepSeek-R1-Distill-Qwen-7B
         hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
           --repo-type dataset --local-dir ./AReaL-boba-Data

      **3. 启动训练**

      使用数学推理启动脚本运行：

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen2.5-1.5b-opd-fsdp

   .. tab-item:: 同步 MC4（8 张 GPU）

      Actor、rollout 和 reward 使用 GPU 2–7，冻结的 Teacher 使用 GPU 0–1。

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      **2. 下载模型与数据**

      下载 Student 和 Teacher 模型：

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      .. include:: ../_dapo_prepare.rst

      **3. 启动训练**

      向数学推理启动脚本传入本地模型与数据路径：

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

   .. tab-item:: 异步 MC4（4 张 GPU）

      Actor 使用 GPU 0，SGLang rollout 使用 GPU 1，冻结的 Teacher 使用 GPU 2–3。

      **1. 复用环境与数据**

      复用 **同步 MC4（8 张 GPU）** 标签页中的 ``.venv-opd-sglang``、``./Qwen3.5-2B``、``./Qwen3.5-35B-A3B`` 和 ``./DAPO-17K.jsonl``，先激活环境：

      .. code-block:: bash

         source .venv-opd-sglang/bin/activate

      **2. 启动训练**

      启动分离 GPU 的异步 MC4 训练：

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

.. _opd-eval:

评测 Qwen3.5 MC4 Checkpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~

两个 MC4 预设默认未设置 ``data.val_data_paths``，且异步训练需要离线评测。用 ``examples/reasoning/export_qwen3_5_to_hf.py`` 导出 FSDP2 checkpoint，再用 ``examples/reasoning/run_eval_math.sh`` 在相同采样参数下评测基座与训练后模型。

.. dropdown:: 导出并运行独立数学评测

   ``eval_qwen3.5-2b-dapo`` 默认占用 GPU 0–3，每题采样 4 次（温度 1.0，种子 42），评测 ``./DAPO-17K.jsonl`` 的前 200 道题。先评测基座 Student：

   .. code-block:: bash

      bash examples/reasoning/run_eval_math.sh eval_qwen3.5-2b-dapo \
        rollout.model.model_path=./Qwen3.5-2B \
        'data.val_data_paths=[./DAPO-17K.jsonl]' \
        runner.experiment_name=qwen3.5-2b-base

   两个 MC4 配置均训练 160 步、每 40 步保存一次（第 40、80、120、160 步生成 ``full_weights.pt``）。将 ``EXPERIMENT_NAME`` 设为 ``qwen3.5-2b-opd-mc4-pg``\ （同步）或 ``qwen3.5-2b-async-opd-mc4-pg``\ （异步）后导出权重：

   .. code-block:: bash

      EXPERIMENT_NAME=qwen3.5-2b-opd-mc4-pg
      OPD_STEP=160
      python examples/reasoning/export_qwen3_5_to_hf.py \
        --base-model ./Qwen3.5-2B \
        --weights "./logs/${EXPERIMENT_NAME}/checkpoints/global_step_${OPD_STEP}/actor/model_state_dict/full_weights.pt" \
        --output-dir "./${EXPERIMENT_NAME}-step${OPD_STEP}"

   在相同验证集上评测导出后的模型：

   .. code-block:: bash

      bash examples/reasoning/run_eval_math.sh eval_qwen3.5-2b-dapo \
        rollout.model.model_path="./${EXPERIMENT_NAME}-step${OPD_STEP}" \
        'data.val_data_paths=[./DAPO-17K.jsonl]' \
        runner.experiment_name="${EXPERIMENT_NAME}-step${OPD_STEP}"

   评测汇总写入 ``./logs/math-eval/summary.json`` 和 ``./logs/math-eval/summary.csv``，逐题输出位于 ``./logs/math-eval/<experiment_name>/DAPO-17K.jsonl``。

   要评测其他基准，把配置名换成 ``eval_qwen3.5-2b``\ （AIME2025）、``eval_qwen3.5-2b-aime2026`` 或 ``eval_qwen3.5-2b-math500``，并通过 ``data.val_data_paths`` 传入本地 Parquet 或 JSONL 数据文件。

配置参考
~~~~~~~~

.. dropdown:: Teacher 设备 Placement 与兼容性（可选）

   在 ``cluster.component_placement`` 中用 ``teacher_<model key>`` 为每个冻结 Teacher 预留独立 GPU。6 卡 FSDP 配方把 GPU 0–3 分给 Student 组件，把 GPU 4–5 分给一个 tensor parallel 大小为 2 的 Teacher 副本：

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

   - **设备分配**：所需 GPU 数为 ``num_replicas × tensor_parallel_size × pipeline_parallel_size``，每个副本的 GPU 必须位于同一节点。Teacher 设备不能与 Student 组件重叠，需写明 rank 范围（不能用 ``all``）。如果配置了 ``cluster.auto_scheduler``，设为 ``false``。语法见 :doc:`Placement </rst_source/concepts/placement>`。
   - **多 Teacher 路由**：在 ``distillation.teacher_models`` 下配置多个条目，通过 ``distillation.teacher_key`` 将样本路由到对应 Teacher。
   - **Tokenizer 兼容性**：Teacher 和 Student 必须共享从 0 连续编号的完整 token-to-ID 映射。两者的模型输出头只要覆盖全部有效 ID 即可（允许更宽或带补齐），EOS 设置与聊天模板可以不同。Actor 和 rollout 使用 Student tokenizer，Teacher 的 ``max_model_len`` 至少比最长 prompt 加回答多容纳 1 个 token。

.. dropdown:: 蒸馏目标、采样参数与联合 RL 训练（可选）

   除单独标明前缀的参数外，以下目标字段均位于 ``distillation.distillation_loss`` 下。6 卡 FSDP 配方默认使用 ``loss_mode: forward_kl_topk`` 与 ``topk: 64``：

   .. list-table:: 支持的目标
      :header-rows: 1
      :widths: 35 65

      * - ``loss_mode``
        - 配置要求
      * - ``forward_kl_topk``、``forward_kl_topk_tail``
        - 直接蒸馏（``use_policy_gradient: false``）。正数 ``topk`` 按 ``topk_source`` 选择 Teacher 或 Student 排名，``topk: -1`` 覆盖完整词表。
      * - ``reverse_kl_topk``、``reverse_kl_topk_tail``
        - 直接蒸馏（``use_policy_gradient: false``）。正数 ``topk`` 使用 Student 排名，``topk: -1`` 覆盖完整词表。
      * - ``k1``\ （``kl``）
        - 采样 token 目标，要求 ``use_policy_gradient: true``。
      * - ``k2``\ （``mse``）、``k3``\ （``low_var_kl``）、``abs``
        - 采样 token 目标，可直接优化，也可启用 policy gradient。

   带 tail 的目标会纳入所选集合之外的概率质量。完整词表目标会占用较多主机内存与传输带宽，可通过 ``inference.max_payload_bytes`` 限制单次 Teacher 请求体积。reverse、tail 与完整词表目标要求 ``log_prob_min_clamp: null``。所有目标均使用 ``policy_loss_mode: vanilla``，输入限于文本。

   开启 ``use_policy_gradient: true`` 后，在 ``algorithm.sampling_params``、rollout 以及 SGLang 单次请求采样配置中保持如下参数（``top_k: 0`` 同样关闭 top-k）：

   .. code-block:: yaml

      do_sample: true
      temperature: 1.0
      top_p: 1.0
      top_k: -1
      min_new_tokens: 0
      repetition_penalty: 1.0

   Policy-gradient 训练还需旧 Student 的 logprob：同步单样本训练至少开启 ``rollout.return_logprobs: true`` 或 ``algorithm.recompute_logprobs: true`` 之一（直接蒸馏的 FSDP 配方关闭了两项）。

   要结合任务奖励联合训练，将 ``distillation.distillation_loss.use_task_rewards`` 设为 ``true``，并参考 :doc:`Qwen2.5 数学推理（PPO） <reasoning_ppo>` 与 :doc:`训练配置 </rst_source/reference/configuration>` 配置任务奖励、Advantage 和 PPO 参数。联合目标在任务 loss 上叠加 ``distillation_loss_coef`` 倍蒸馏 loss；开启 ``algorithm.use_valid_token_scale: true`` 后，entropy 与 reference-KL 正则项仍按任务有效 token 加权。

.. dropdown:: 多候选 MC-K 与异步陈旧度调优（可选）

   - **多候选 MC-K**：采样 token 的 policy-gradient 目标通过 ``distillation.distillation_loss.mc_k`` 控制每个位置的候选数（默认为 ``1``）。设 ``mc_k: 4``\ （MC4）时，SGLang 保留实际采样的 token 扩展上下文，并按 Student 有效词表分布有放回地再抽 3 个候选；Actor 对全部 ``mc_k`` 个候选等权平均。
   - **分离 GPU 异步执行**：``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang`` 通过 ``runner.execution_mode: separate_async`` 重叠 rollout、Teacher 打分与 Actor 更新。异步模式支持采样 token policy-gradient 目标（单样本或 MC-K），要求设置 ``rollout.return_logprobs: true`` 与 ``algorithm.recompute_logprobs: false``；直接 top-k 分布目标需在同步模式下运行。
   - **陈旧度（staleness）控制**：``algorithm.staleness_threshold`` 将系统内未完成的 prompt 组数限制为 ``(staleness_threshold + 1) * data.rollout_batch_size``\ （阈值为 1 时最多容纳两批）。设置 ``agentloop.max_actor_accept_staleness`` 可丢弃权重版本差距超过上限的样本组。异步调优概念见 :doc:`异步 Agentic RL </rst_source/guides/async_agentic>`。

可视化与结果
------------

在 TensorBoard 中查看蒸馏指标：同步 MC4 和异步 MC4 配方运行 ``tensorboard --logdir ./logs``，同步 FSDP 配方运行 ``tensorboard --logdir ../results``。

- **同步配方**：关注 ``actor/training/distillation/loss`` 与 ``actor/training/distillation/token_count``。
- **异步 MC4**：关注 ``train/distillation/loss`` 与 ``train/distillation/token_count``。

正常训练时，``token_count`` 持续为正且蒸馏 loss 呈下降趋势。要对比基座与蒸馏后模型的准确率，按 :ref:`评测 Qwen3.5 MC4 Checkpoint <opd-eval>` 在相同验证集与采样配置下运行离线评测，并对比 ``./logs/math-eval/summary.json`` 中的 ``pass@1`` 和 ``pass@4``。通用指标说明见 :doc:`训练指标 </rst_source/reference/metrics>`。
