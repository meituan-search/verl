# DSv4.1 前缀树基准测试（GPU）

DSv4.1 ratio-2 CSA2 前缀树路径的单用例 GRPO-8 MoE 基准测试。开启方式（默认关闭，其余行为不变）：`use_prefix_tree=True` + `prefix_tree_attention="dsv41"`。实测结果见 **[PERFTEST.md](PERFTEST.md)**。

需要两块 GPU，并安装好带 CUDA、Transformer Engine 与 Triton 的 Megatron-LM/verl 环境。在 verl 仓库根目录运行。将 MEGATRON_LM_ROOT 指向未修改的 Megatron-LM 仓库（原版 dsv41 分支，需包含 tests/，固定为 `dsv41` @ `a944e4fc873c3235c1e33f760d06020f0ef4d37a`）：

```bash
export MEGATRON_LM_ROOT=/path/to/Megatron-LM  # 原版 dsv41 分支，需包含 tests/
TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 VERL_USE_EXTERNAL_PLUGINS=none \
NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=0 NCCL_NVLS_ENABLE=0 \
PYTHONPATH="$MEGATRON_LM_ROOT:$PWD" \
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
    tests/prefix_tree/dsv41/bench_grpo_moe.py \
    --lengths 10000 --shares 0.3 --warmup 2 --steps 5 \
    --selector matched-fused-tiles
```
