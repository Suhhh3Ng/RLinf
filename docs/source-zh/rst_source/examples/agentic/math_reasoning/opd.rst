LLM On-Policy 蒸馏
===================

本示例介绍如何用冻结 Teacher 的评分，在 Student 自己生成的数学推理回答上训练语言模型。从同步 FSDP 配置出发，先准备兼容的模型和独立的 Teacher GPU，再选择分布损失或采样 token 目标并启动训练。

概览
----

Student 生成回答，Teacher 对相同上下文打分，Actor 根据评分更新 Student。训练既可以只使用蒸馏信号，也可以结合任务奖励，同时优化强化学习目标。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      Qwen2.5 Student 与 tokenizer 兼容的 Teacher

   .. grid-item-card:: 算法
      :text-align: center

      On-policy 蒸馏，可结合任务奖励训练

   .. grid-item-card:: 数据
      :text-align: center

      AReaL-boba 数学题目

   .. grid-item-card:: 硬件
      :text-align: center

      同步 FSDP 用 6 张 GPU，同步 MC4 用 8 张，异步 MC4 用 4 张

| **前置条件：** :doc:`安装指南 <../../../start/installation>` · 单节点，GPU 数量见所选配方。

.. list-table:: 任务
   :header-rows: 1
   :widths: 25 40 35

   * - 任务
     - 配置
     - 训练方式
   * - 数学推理
     - ``qwen2.5-1.5b-opd-fsdp``
     - FSDP Actor，vLLM rollout 与 Teacher，同步更新

蒸馏流程
--------

将 ``runner.execution_mode`` 设为 ``sync`` 后，每轮先用当前 Student 生成回答，再获取 Teacher 评分，完成 Student 更新后才开始下一轮 rollout。Teacher 在整个训练过程中保持初始权重；配置多个 Teacher 时，样本按路由键选择对应模型。

分布目标通过 ``topk_source`` 指定用哪一方的概率选择候选。每个生成位置选出概率最高的 K 个有效 token ID，再由另一方在同一上下文中评分。按 Student 概率排序时，使用 rollout 记录的候选 ID。

Teacher 和 Student 都按各自的物理输出头归一化。完整目标把有效词表外的物理输出列合成一个 padding 尾桶。K 等于有效词表大小时，带 tail 的目标使用同一个尾桶。KL 分母一侧的尾桶为空时，训练用 ``tail_mass_eps`` 近似零概率。Tensor parallel 的对齐补齐列不计入物理输出头。

Teacher 和 Student 必须共享完整的 token 到 ID 映射。有效 ID 从 0 连续编号，两个输出头都要覆盖这段范围。EOS 设置、聊天模板和输出头宽度可以不同。Actor 和 rollout 使用 Student 的 tokenizer。Teacher 的上下文至少比最长 prompt 加回答多容纳一个 token。

分配 Teacher 设备
-----------------

为 Teacher 单独预留 GPU，并显式指定 Student 的设备范围。示例把 GPU rank 0–3 分配给 Actor、rollout 和 reward，把 rank 4–5 分配给一个 tensor parallel 大小为 2 的 Teacher 副本：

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

placement 的 key 为 ``teacher_<model key>``。所需 GPU 总数等于 ``num_replicas × tensor_parallel_size × pipeline_parallel_size``，每个副本的设备必须位于同一节点。Teacher 设备不能与任何 Student 组件重叠，因此应使用明确的 rank 范围代替 ``all``。如果配置了 ``cluster.auto_scheduler``，将其设为 ``false``。设备分配语法见 :doc:`组件放置 <../../../concepts/placement>`。

选择训练目标
------------

可以先使用示例默认的 ``forward_kl_topk`` 和 ``topk: 64``。在 ``distillation.distillation_loss`` 下选择以下目标：

.. list-table:: 支持的目标
   :header-rows: 1
   :widths: 35 65

   * - ``loss_mode``
     - 配置要求
   * - ``forward_kl_topk``、``forward_kl_topk_tail``
     - 要求 ``use_policy_gradient: false``。正数 ``topk`` 可选 Teacher 或 Student 排名，``topk: -1`` 覆盖完整词表。
   * - ``reverse_kl_topk``、``reverse_kl_topk_tail``
     - 要求 ``use_policy_gradient: false``。正数 ``topk`` 使用 Student 排名，``topk: -1`` 覆盖完整词表。
   * - ``k1``\ （``kl``）
     - 采样 token 目标，要求 ``use_policy_gradient: true``。
   * - ``k2``\ （``mse``）、``k3``\ （``low_var_kl``）、``abs``
     - 采样 token 目标，可直接优化，也可使用 policy gradient。

带 tail 的目标还会计算所选集合之外的概率质量。完整词表目标可能占用大量主机内存和传输带宽，``inference.max_payload_bytes`` 用于限制单个 Teacher 请求的大小。reverse、tail 和完整词表目标要求 ``log_prob_min_clamp: null``。所有目标当前均使用 ``policy_loss_mode: vanilla``，输入限于文本。

采样 token 目标可以用 ``use_policy_gradient: true`` 启用 policy gradient。采样参数 ``algorithm.sampling_params`` 需采用以下设置。

.. code-block:: yaml

   do_sample: true
   temperature: 1.0
   top_p: 1.0
   top_k: -1
   min_new_tokens: 0
   repetition_penalty: 1.0

Rollout 和 SGLang 单次请求的采样覆盖项也使用相同值。``top_k: 0`` 同样可以关闭 top-k 采样。Actor 始终使用算法配置中的温度，Teacher 则按模型的原始概率评分。

Policy-gradient 训练还需获取旧 Student 的 logprob。同步单样本训练设置 ``rollout.return_logprobs: true`` 可在生成时收集，设置 ``algorithm.recompute_logprobs: true`` 可在 Actor 更新前重新计算，两者至少开启一项。示例默认采用直接蒸馏，因此关闭了这两项。

联合训练需设置 ``use_task_rewards: true``，并按 :doc:`reasoning` 配置任务奖励、advantage 和 PPO 参数。总目标为任务损失加上 ``distillation_loss_coef`` 倍的蒸馏损失；纯蒸馏模式的系数固定为 1。任务与 Teacher 的 mask 分别归一化。开启 ``algorithm.use_valid_token_scale`` 后，entropy 和 reference-KL 正则项也按任务的有效 token 加权。如果拒绝采样导致任一 Actor rank 的序列全部被过滤，所有 Actor rank 会共同跳过本轮更新，并记录 ``rollout/skipped_empty_batch``。

每个位置采样多个 token
----------------------

采样 token 的 policy-gradient 目标通过 ``distillation.distillation_loss.mc_k`` 控制每个位置的候选数，默认为 1。MC4 保留 SGLang 原生采样得到的 token，并在有效词表上按条件分布有放回地再抽三个。只有原生采样的 token 会扩展上下文。

Rollout 为每个候选记录采样时的 logprob，按整个模型输出头归一化。Teacher 评分和 Actor 计算 advantage、PPO ratio 时也按各自的整个输出头归一化。训练直接等权平均四项，不额外校正有效词表的概率质量。

生成遇到首个越界 ID 时，训练只用此前的有效前缀，并将这一轮标为未结束。多轮 Agent 跳过依赖被截去内容的后续轮次，独立分支仍可训练。

Actor 与 rollout 异卡训练
-------------------------

``qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang`` 使用 ``runner.execution_mode: separate_async`` 持续生成。示例将 FSDP Actor 放在 GPU 0，SGLang rollout server 放在 GPU 1，冻结的 Teacher 使用 GPU 2 和 3。异步 PG 可以用单个采样 token 或 MC-K。有限的 Student top-k 仅支持同步执行。

同一 prompt 组内保留的回答全部完成 Teacher 评分后，整组进入训练队列。Actor 按完成顺序取满一批组并更新，同时 rollout 和 Teacher 可以处理后续组。设置 ``rollout.return_logprobs: true`` 和 ``algorithm.recompute_logprobs: false``。长回答可能跨越多次权重更新，每个候选保留生成它的 Student 在该位置的实际 logprob。

``algorithm.staleness_threshold`` 将系统内尚未完成的组数限制为 ``(staleness_threshold + 1) * data.rollout_batch_size``。组从开始生成到 Teacher 打分、排队、训练，直到新权重发布，都占用名额。阈值设为 1 时最多容纳两批。若还需要按版本差丢弃过旧的组，可设置 ``agentloop.max_actor_accept_staleness``。默认情况下，已完成的旧组仍可用于训练。

安装与运行
----------

从 RLinf 仓库根目录执行所选标签页的命令。系统依赖见 :doc:`安装指南 <../../../start/installation>`。MC4 使用带评分补丁的 SGLang ``0.5.12.post1``。安装脚本会应用补丁，手工安装后可执行 ``bash requirements/patches/apply_sglang.sh``。

.. tab-set::

   .. tab-item:: 同步 FSDP（6 张 GPU）

      Actor、rollout 和 reward 使用 GPU 0–3，Teacher 使用 GPU 4–5。

      安装并激活训练环境。

      .. code-block:: bash

         bash requirements/install.sh agentic --engine vllm --venv .venv-opd-vllm
         source .venv-opd-vllm/bin/activate

      下载模型和训练数据。

      .. code-block:: bash

         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir ./DeepSeek-R1-Distill-Qwen-1.5B
         hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --local-dir ./DeepSeek-R1-Distill-Qwen-7B
         hf download inclusionAI/AReaL-boba-Data AReaL-boba-106k.jsonl \
           --repo-type dataset --local-dir ./AReaL-boba-Data

      启动训练。

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen2.5-1.5b-opd-fsdp

   .. tab-item:: 同步 MC4（8 张 GPU）

      Student 使用 GPU 2–7，Teacher 使用 GPU 0–1。

      安装并激活训练环境。

      .. code-block:: bash

         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      下载模型和训练数据。

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      将 DAPO 转为 JSONL，保留嵌套的 prompt 和参考答案。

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

      启动训练。

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

   .. tab-item:: 异步 MC4（4 张 GPU）

      Actor 使用 GPU 0，rollout 使用 GPU 1，Teacher 使用 GPU 2–3。已有的 SGLang 环境和下载文件可以复用。

      安装并激活训练环境。

      .. code-block:: bash

         bash requirements/install.sh agentic --engine sglang --venv .venv-opd-sglang
         source .venv-opd-sglang/bin/activate

      下载模型和训练数据。

      .. code-block:: bash

         hf download Qwen/Qwen3.5-2B --local-dir ./Qwen3.5-2B
         hf download Qwen/Qwen3.5-35B-A3B --local-dir ./Qwen3.5-35B-A3B

      将 DAPO 转为 JSONL，保留嵌套的 prompt 和参考答案。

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

      启动训练。

      .. code-block:: bash

         bash examples/reasoning/run_main_grpo_math.sh qwen3.5-2b-async-opd-mc4-pg-fsdp2-sglang \
           actor.model.model_path=./Qwen3.5-2B \
           actor.tokenizer.tokenizer_model=./Qwen3.5-2B \
           rollout.model.model_path=./Qwen3.5-2B \
           distillation.teacher_models.default.model_path=./Qwen3.5-35B-A3B \
           'data.train_data_paths=[./DAPO-17K.jsonl]'

启动后会先加载冻结的 Teacher，随后生成回答并更新 Actor。两个 MC4 配方的验证集均为空。

可视化与结果
------------

同步训练在 TensorBoard 中记录 ``actor/training/distillation/loss`` 和 ``actor/training/distillation/token_count``，异卡异步训练记录 ``train/distillation/loss`` 和 ``train/distillation/token_count``。两项指标分别表示蒸馏损失和参与训练的回答 token 数量。请在相同评测设置下，对比训练结果与初始 Student checkpoint 的验证集任务奖励；本示例不预设提升幅度。通用指标说明见 :doc:`训练指标 <../../../reference/metrics>`。
