# MiniMind 实践 2 记录

## 任务 1：跑通一个小规模 Pretrain

本次实验使用 MiniMind 的小规模配置完成了一轮预训练。运行目录为：

```text
D:\minimind\trainer
```

使用的命令为：

```powershell
python train_pretrain.py --epochs 1 --batch_size 128 --accumulation_steps 1 --max_seq_len 256 --hidden_size 512 --num_hidden_layers 4 --num_workers 2 --log_interval 20 --save_interval 1000
```

主要参数含义：

```text
--epochs 1
训练 1 轮，即遍历一次训练数据。

--batch_size 128
每个 step 实际送入 GPU 的样本数为 128。

--accumulation_steps 1
每 1 个 step 更新一次参数，不做额外梯度累积。

--max_seq_len 256
每条文本最多保留 256 个 token。

--hidden_size 512
模型隐藏层维度为 512。

--num_hidden_layers 4
Transformer block 层数为 4。

--num_workers 2
DataLoader 使用 2 个 worker 读取数据。
```

训练结束后生成的权重文件为：

```text
D:\minimind\out\pretrain_512.pth
```

### 训练日志摘录

本次小规模预训练共运行 1 个 epoch，最终日志如下：

```text
Epoch:[1/1](9780/9924), loss: 2.3702, logits_loss: 2.3702, aux_loss: 0.0000, lr: 0.00005023
Epoch:[1/1](9800/9924), loss: 2.2794, logits_loss: 2.2794, aux_loss: 0.0000, lr: 0.00005017
Epoch:[1/1](9820/9924), loss: 2.2962, logits_loss: 2.2962, aux_loss: 0.0000, lr: 0.00005012
Epoch:[1/1](9840/9924), loss: 2.1856, logits_loss: 2.1856, aux_loss: 0.0000, lr: 0.00005008
Epoch:[1/1](9860/9924), loss: 2.3073, logits_loss: 2.3073, aux_loss: 0.0000, lr: 0.00005005
Epoch:[1/1](9880/9924), loss: 2.4010, logits_loss: 2.4010, aux_loss: 0.0000, lr: 0.00005002
Epoch:[1/1](9900/9924), loss: 2.2928, logits_loss: 2.2928, aux_loss: 0.0000, lr: 0.00005001
Epoch:[1/1](9920/9924), loss: 2.3128, logits_loss: 2.3128, aux_loss: 0.0000, lr: 0.00005000
Epoch:[1/1](9924/9924), loss: 2.3151, logits_loss: 2.3151, aux_loss: 0.0000, lr: 0.00005000
```

![image-20260512161032820](./images/image-20260512161032820.png)

可以看到训练完整跑到了 `9924/9924`，说明 1 个 epoch 已完成。`aux_loss=0` 是因为本次没有启用 MoE；主要训练目标来自 `logits_loss`，也就是 next-token prediction 的交叉熵损失。

本任务的目标不是训练出效果很强的语言模型，而是跑通 MiniMind 的预训练流程，理解文本数据如何进入模型，以及 loss 如何反向传播并更新参数。

## 任务 2：打印并解释一个 Batch

为了观察 `PretrainDataset` 和 `DataLoader` 的实际输出，我新增了调试脚本：

```text
D:\minimind\scripts\debug_pretrain_batch.py
```

运行方式：

```powershell
cd /d D:\minimind\scripts
python debug_pretrain_batch.py --batch_size 4 --max_seq_len 64 --sample_tokens 24
```

运行结果：

```text
=== Batch 张量形状 ===
input_ids.shape = (4, 64)
labels.shape    = (4, 64)
dtype           = torch.int64

=== 特殊 token id ===
BOS = 1, EOS = 2, PAD = 0

=== 第 0 条样本，前 24 个 input_ids ===
[1, 3530, 1424, 349, 1408, 5273, 3580, 993, 296, 5140, 302, 3580, 1053, 3180, 6383, 294, 1447, 1018, 481, 260, 605, 302, 234, 1265]

=== 第 0 条样本，前 24 个 labels ===
[1, 3530, 1424, 349, 1408, 5273, 3580, 993, 296, 5140, 302, 3580, 1053, 3180, 6383, 294, 1447, 1018, 481, 260, 605, 302, 234, 1265]

=== 第 0 条样本去掉 PAD 后的解码文本 ===
'<|im_start|>\u7ed9\u6211\u751f\u6210\u4e00\u9996\u6709\u5173\u79cb\u5929\u7684\u8bd7\u6b4c\u3002\u79cb\u65e5\u65e9\u6668\uff0c\u6e05\u98ce\u62c2\u9762\u3002\n\u91d1\u8272\u7684\u53f6\u5b50\uff0c\u4f3c\u706b\u5728\u71c3\u70e7\u3002\n\u9732\u73e0\u6676\u83b9\uff0c\u5982\u73cd\u73e0\u822c\u7f8e\u4e3d\u3002\n\u79cb\u7684\u6c14\u606f\uff0c\u5f25\u6f2b\u5728\u7a7a\u6c14\u4e2d<|im_end|>'

=== 逐 token 对照 ===
00 input=     1 "'<|im_start|>'" label=     1 "'<|im_start|>'"
01 input=  3530 "'\\u7ed9\\u6211'" label=  3530 "'\\u7ed9\\u6211'"
02 input=  1424 "'\\u751f\\u6210'" label=  1424 "'\\u751f\\u6210'"
03 input=   349 "'\\u4e00'"  label=   349 "'\\u4e00'"
04 input=  1408 "'\\u9996'"  label=  1408 "'\\u9996'"
05 input=  5273 "'\\u6709\\u5173'" label=  5273 "'\\u6709\\u5173'"
06 input=  3580 "'\\u79cb'"  label=  3580 "'\\u79cb'"
07 input=   993 "'\\u5929'"  label=   993 "'\\u5929'"
08 input=   296 "'\\u7684'"  label=   296 "'\\u7684'"
09 input=  5140 "'\\u8bd7\\u6b4c'" label=  5140 "'\\u8bd7\\u6b4c'"
10 input=   302 "'\\u3002'"  label=   302 "'\\u3002'"
11 input=  3580 "'\\u79cb'"  label=  3580 "'\\u79cb'"
12 input=  1053 "'\\u65e5'"  label=  1053 "'\\u65e5'"
13 input=  3180 "'\\u65e9'"  label=  3180 "'\\u65e9'"
14 input=  6383 "'\\u6668'"  label=  6383 "'\\u6668'"
15 input=   294 "'\\uff0c'"  label=   294 "'\\uff0c'"
16 input=  1447 "'\\u6e05'"  label=  1447 "'\\u6e05'"
17 input=  1018 "'\\u98ce'"  label=  1018 "'\\u98ce'"
18 input=   481 "'\\ufffd'"  label=   481 "'\\ufffd'"
19 input=   260 "'\\ufffd'"  label=   260 "'\\ufffd'"
20 input=   605 "'\\u9762'"  label=   605 "'\\u9762'"
21 input=   302 "'\\u3002'"  label=   302 "'\\u3002'"
22 input=   234 "'\\n'"      label=   234 "'\\n'"
23 input=  1265 "'\\u91d1'"  label=  1265 "'\\u91d1'"

=== model.forward 中使用的 next-token 对齐方式 ===
logits 位置: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] ...
label 位置:  [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] ...
含义：第 t 个位置的 logits 用来预测第 t+1 个位置的 label。
PAD 对应的 label 被设置为 -100，因此 CrossEntropyLoss(ignore_index=-100) 会跳过这些位置。
```

### Batch 结果解释

`input_ids.shape = (4, 64)` 表示当前 batch 中有 4 条样本，每条样本长度为 64 个 token。`labels.shape = (4, 64)` 与 `input_ids` 一致，因为预训练阶段的目标是 next-token prediction，`labels` 初始就是 `input_ids` 的副本。

`dtype = torch.int64` 是因为 token id 是整数，后续会进入 embedding 层，因此需要使用整数类型。

特殊 token 中：

```text
BOS = 1
EOS = 2
PAD = 0
```

`BOS` 表示序列开始，`EOS` 表示序列结束，`PAD` 用于把不同长度的样本补齐到相同长度。

在 `PretrainDataset.__getitem__` 中，处理流程为：

```text
读取 sample["text"]
-> tokenizer 转成 token ids
-> 在开头添加 BOS
-> 在结尾添加 EOS
-> 使用 PAD 补齐到 max_seq_len
-> labels = input_ids.clone()
-> labels 中 PAD 位置设置为 -100
```

本次打印的前 24 个 token 中没有出现 PAD，因此前 24 个 `input_ids` 和 `labels` 完全一致。如果样本较短，后面出现 PAD，则对应位置的 `labels` 会变成 `-100`。

`-100` 的作用是配合：

```python
F.cross_entropy(..., ignore_index=-100)
```

这样 padding 位置不会参与 loss 计算。因为 PAD 只是为了凑齐 batch 形状，并不是真实文本内容。

## 任务 3：数据输入到 Loss 计算的 Pipeline

```mermaid
flowchart TD
    A["JSONL 文本样本"] --> B["PretrainDataset.__getitem__"]
    B --> C["tokenizer(text)"]
    C --> D["添加 BOS 和 EOS"]
    D --> E["PAD 补齐到 max_seq_len"]
    E --> F["input_ids"]
    E --> G["labels = input_ids.clone()"]
    G --> H["PAD 对应 label 设为 -100"]
    F --> I["DataLoader 组成 batch"]
    H --> I
    I --> J["model(input_ids, labels=labels)"]
    J --> K["MiniMindModel: embedding + Transformer blocks"]
    K --> L["lm_head 得到 logits"]
    L --> M["x = logits[..., :-1, :]"]
    H --> N["y = labels[..., 1:]"]
    M --> O["CrossEntropyLoss(ignore_index=-100)"]
    N --> O
    O --> P["loss.backward()"]
    P --> Q["optimizer.step()"]
```

核心对齐方式为：

```text
logits 第 0 个位置 -> 预测 labels 第 1 个位置
logits 第 1 个位置 -> 预测 labels 第 2 个位置
logits 第 2 个位置 -> 预测 labels 第 3 个位置
```

对应代码在 `MiniMindForCausalLM.forward` 中：

```python
x = logits[..., :-1, :].contiguous()
y = labels[..., 1:].contiguous()
loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

其中：

```text
logits[..., :-1, :]
```

表示取所有 batch、除最后一个 token 位置外的所有序列位置、所有词表维度。

```text
labels[..., 1:]
```

表示取所有 batch、从第 1 个 token 开始到最后的 label。

这样就完成了 causal language model 的 next-token prediction 对齐。模型在第 `t` 个位置输出的 logits，用来预测第 `t+1` 个位置的真实 token。

最终训练流程可以总结为：

```text
文本数据
-> token ids
-> input_ids / labels
-> batch
-> forward 得到 logits 和 loss
-> backward 计算梯度
-> optimizer.step 更新参数
-> 保存 checkpoint
```
