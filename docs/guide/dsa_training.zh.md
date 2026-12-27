# DeepSeek-V3.2 的 DSA 训练

本指南面向 PyTorch eager 训练。模型需要 Q-LoRA，使用因果注意力、零 dropout、无推理缓存。
请先跑单卡，再逐项启用共享、上下文并行和重算。基础训练入口见
[V3.2 模型指南](../../hyper_parallel/models/deepseek_v32/README.zh.md)。

## 1. 配置模型与 KL

将下面的字段合入模型配置。深度 4 的共享周期表示每组第一层计算 Indexer，其余三层沿用其选点。
最后一组按实际层数归一化。示例系数只用于演示，训练时沿用目标模型的监督系数。

```json
{
  "use_cache": false,
  "dsa_index_topk_freq": 4,
  "dsa_index_skip_topk_offset": 0,
  "dsa_index_share_loss": "served",
  "dsa_loss_coeff": 0.1,
  "dsa_dense_warm_up": false,
  "dsa_indexer_hadamard": true
}
```

- `dsa_indexer_types` 可逐层指定 `full` 和 `shared`，优先于周期，第一项必须为 `full`。
  不启用共享时不传角色或周期，或设周期为 1。
- `served` 使用每层自己的 teacher，每层执行 KL，投影梯度回到组首。`leader` 仅组首执行 KL，
  监督目标随之改变。组首的参数树由角色决定，保存与恢复时必须保持角色和层数一致。
- `dsa_indexer_hadamard` 在部分 RoPE 后做归一化 FP32 Hadamard，输出转回原精度。
  仅用于匹配采用此约定的模型，要求 `index_head_dim` 为 2 的幂。
- Dense 预热时设置 `dsa_dense_warm_up=true`、`dsa_freeze_backbone=true` 和非零 KL 系数。
  切至 Sparse 时将前两项设为 false，恢复主干训练并重建优化器参数组。
  `freeze_dsa=true` 会直接关闭 KL。

在现有 recipe 中保留一条 `*.self_attn` 的整模块替换规则。构建器在替换后自动适配 V3.2 解码层，
不能同时声明父层替换。以下只列出要合并的相关字段，保留原配方中的 MoE、归一化等规则。

```yaml
ops:
  attention: torch_npu
  dsa_indexer: cann
  deepseek_sparse_attention: cann
  dsa_indexer_kl: cann_fused

plan_overrides:
  - match: "*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.DeepseekSparseAttention
        kv_cp_size: 1
        cp_comm_overlap: false
```

`cann_fused` 直接使用 CANN 的 Dense 或 Sparse KL 标量和预计算梯度，省去逐块 FP32 复算。
融合标量在小概率处有截断，极端 logits 可能导致报告值不同。原有 `cann` 继续返回未截断的
FP32 标量，梯度仍来自融合核。两种模式都计算本地 query 均值。注意 Trainer 的梯度累积和
token 权重，升级时请对比学生参数梯度和一步更新。压缩 teacher 的 CSA2 请继续使用原有后端。

如果已经持有加载权重后的 HF 模型，也可以在创建优化器前调用以下入口。它与 recipe 自动替换二选一。

```python
from hyper_parallel.models.deepseek_v32.adapter.decoder import prepare_dsa_model

model = prepare_dsa_model(model, freeze_backbone=False)
```

## 2. 选择序列分配方式

| 路径 | 设置 | 适用范围 |
| --- | --- | --- |
| 常规 CP | `kv_cp_size` 与 `cp_size` 保持一致 | 按自然顺序切 Q，收集并裁剪文档前缀 |
| Indexer 任务分配 | `indexer_load_balance` 选择 zigzag、greedy 或 hybrid | 仅均衡无梯度选点，支持独立 AllToAllV 传输 |
| 全路径折叠 | 使用下方 `DSATextParallelBatch` | 全局 2N 块，LI、SFA、KL 共同使用折叠后的 owner |
| TP 参与序列切分 | 模型配置加 `dsa_tp_sequence=true` | MLA 投影按头切分，DSA 核心在 CP×TP 组内运行 |

全路径折叠适用于预先移位好的文本标签。令 N 为 CP 度，TP 参与切序列时为 CP×TP。
全局展平 token 数必须能被 2N 整除。折叠与 TP 切序列均使用 AllGather，
保持 `main_kv_comm`、`index_k_comm` 为 `all_gather`，`indexer_load_balance` 为 `none`。
可开 `cp_comm_overlap`。不叠加其他 worker 任务分配或 `cp_batch_plan`。

下面展示四层模型的 get_batch 配置。实际使用时填写完整的逻辑角色列表。还需设置
`accelerator.cp_size` 和注意力的 `kv_cp_size`，例如均为 2。
`tp_sequence` 应与模型设置一致。TP 切序列不要求启用通用的 `accelerator.sequence_parallel`。
TP 切序列的 Dense 路径要求冻结主干。

```yaml
dataloader:
  get_batch:
    _target_: hyper_parallel.models.deepseek_v32.adapter.batch.DSATextParallelBatch
    source_type: offline
    attention_mode: compressed
    reset_position_ids: true
    topk: 2048
    roles: [full, shared, shared, shared]
    loss_mode: served
    tp_sequence: false
```

- 省略 `pairing_cost` 时采用固定头尾折叠。给出标定结果后，仅在预测的最大负载下降时更换配对。
  在 CP 切分前重排 token、位置、标签与 mask。端点仍是全局自然顺序，核内 ID 为文档内坐标。
  按文档打包因果 KV 前缀时可能重复读同一段 K，反向会累加。AllGather 的通信量不会因裁剪自动减少。
- `packed_sequence_cost` 可选，按调用次数、稠密对数除以 1e9、稀疏对数除以 1e6、
  物理 K 和有效 K 各除以 262144 给出五个非负系数。文档重排用固定折叠估计，在动态配对前执行。
- 自定义训练可用 `DSAFoldPlan.build`、`shard_batch` 和 `loss_weights`。
  后者返回每个 token 的权重，本地加权求和后在 CP 组取均值。默认按有效 token 数归一化，
  `per_token=False` 保留原固定折叠的每卡分母。避免再对同一项取本地均值。
- `hyper_parallel.data.distributed.dsa_packing.DSAStepSource` 可作为外部完整步数据源。
  provider 根据绝对步号返回所有 rank 的原始 microbatch 索引。load 根据整组样本返回整数成本。
  允许重排时保持 microbatch 完整，仅接受最大 rank 总负载和逐微步最大负载之和均不增加且至少一项降低的方案。
  用 `balanceable` 排除跨 epoch 步。每次成功消费后调用一次 `commit()`，断点保存
  `state_dict()`，恢复后再创建迭代器。预取不会推进已提交的游标。

## 3. 标定与性能比较

`hyper_parallel.distributed.context_parallel.dsa_calibration.measure_operators` 接收四个无参调用和
设备同步函数。分别测量 `indexer`、`sfa`、`indexer_loss`、`sfa_grad`，反向使用可重复的计算图。
每条记录包括 `layout_id`、全局累计端点 `ends`、半开区间 `start` 和 `stop`、`status="ok"`
和以毫秒为单位的 `operator_times`。用相同后端、模型尺寸、Top-K、块宽和全局长度测量至少四种文档布局。
调用 `fit_pairing_cost(rows, topk, core_count=...)` 得到可传给 `pairing_cost` 的映射和逐算子留出误差。
在没有独立训练步对照前，不把预测收益当成吞吐提升。

`roles`、`loss_mode`、`replay`、`exclude_li`、`early_backward` 控制调用权重估算。
非统一的重算范围可通过 `DSAFoldPlan.build(..., weights=...)` 直接提供实测调用频次，
顺序为 LI、SFA、KL、SFA Grad。标定不含通信和投影，拓扑或精度变化后应复测。

## 4. 显存控制与流水线

- `dsa_layerwise_indexer_backward=true` 在组尾计算学生参数梯度，无共享时每层处理一次。
  普通反向再应用 Trainer 的实际缩放系数并交给参数累积与 FSDP。Full 注意力归根 FSDP 单元管理，
  避免在 Shared 层还需要参数时提前分片。参数常驻与激活减少之间的取舍应以峰值显存为准。
- 开启逐组反向时使用 `dsa_recompute_sfa` 和 `dsa_recompute_mlp` 做选择性重算，
  不要再对整个解码层加 checkpoint。`dsa_index_share_topk_offload=true` 在组尾移走 ID，
  重放或反向按需回传。该模式与 `exclude_indexer_recompute` 的 ID 缓存互斥。
- PP、interleaved 1F1B 按全局层号切分。每个物理或虚拟块必须从 Full 开始。
  例如八层、周期 2、PP2、每卡两个虚拟块可用切点 2、4、6。需要非绑定输入输出权重，不支持 MPipe。
- 训练逻辑与推理 KV cache 分离。此处不支持推理缓存、任意稠密 mask 或 dropout。

## 5. MTP

V3.2 的标准 HF 权重加载仍忽略官方额外 MTP 层。下列入口显式创建预测深度模块，
新参数应在创建优化器前初始化或加载，并随训练 checkpoint 保存。示例要求单个完整 packed 行，
`shift_labels` 已经与预测位置对齐，文档末尾设为 -100。

```python
from hyper_parallel.models.deepseek_v32.adapter.mtp import DSAMultiTokenPrediction, forward_with_mtp

model.config.mtp_num_layers = 2
model.config.mtp_dsa_indexer_types = ["full", "shared"]
model.config.mtp_share_parameters = True
model.config.mtp_share_kv_cache = True
model.mtp = DSAMultiTokenPrediction(model.config)
# 将整个模型移到目标设备和精度后再创建优化器。
main, draft = forward_with_mtp(model, input_ids, shift_labels, actual_seq_len=(64, 1152))
(main + draft).backward()
```

跨深度复用的是带梯度的 MLA KV 和旋转后的 K，要求共享参数且至少有一个 Shared 深度。
分布式输入先用 `prepare_mtp_tokens` 逐文档移位，再将每个深度的输入和标签按相同计划切分。
`forward_with_mtp` 面向单个完整序列，未自动接管通用 Trainer 的 PP 末端损失。
自定义分布式训练需显式接入本地深度模块、共享词嵌入和按全局有效 token 归约的目标。
