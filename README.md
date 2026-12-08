# TopoCompass — GPT navigation harness

TopoCompass V0 借用 ETP-R1 的在线拓扑图、航点生成和底层连续控制，将高层语义导航与停止决策交给 GPT API。默认模型为 `gpt-6.2-sol`，使用 Responses API 的图像输入与严格 JSON schema。原始 ETP-R1 策略作为对照保留。

本发布目录已于 **2026-12-08** 同步最新的 GT 英语经验库接入、HM3D-v2 和 HM3D-OVON 适配。原始 `gpt_vln/` V0 保持逐文件一致，校验值见 `configs/v0_source_hashes.json`。没有加入先前已舍弃的动态触发 V1。

- [GT 经验库提取、检索与 R2R 失败集评测](docs/GT_EXPERIENCE.md)：`gt_experience/`，依赖 `v0_full/` 的断点恢复 worker。
- [HM3D-v2 / OVON 环境、数据与 20-case 运行说明](docs/BENCHMARKS.md)：`benchmarks/`，独立 Habitat-Sim 环境和 ETP 推理后端。
- [本次发布清单与验证说明](docs/RELEASE_20261208.md)。

HM3D-v2 / OVON 已接入可选的移动结果校验及分层按需经验检索，详见 [接入说明](docs/HARNESS_FEATURES.md)。默认开关关闭；`configs/harness_features.json` 同时开启两项。R2R／RxR 也可通过独立 `vln_harness` 入口开启相同功能，见 [VLN 接入说明](docs/VLN_HARNESS_FEATURES.md)；原始 V0 入口保持不变。完整经验库作为独立数据文件分发，不放入代码仓库。以下原 V0 运行说明仍然适用。

## 架构与决策

1. Habitat 提供 12 方向 RGB/Depth；沿用 ETP-R1 航点预测与在线图构建。
2. GPT 接收导航指令、当前全景、已访问节点、可选 frontier、视觉证据索引及真实执行反馈。
3. 每次返回一个 `inspect / move / stop` 动作。`inspect` 查询历史节点/候选的来源图像；每个决策最多两次。
4. `move` 只接受有效 frontier，沿图路径实际回走再执行底层移动；`stop` 只接受已访问节点，并实际尝试返回该节点后停止。
5. 控制器输出真实落点、碰撞、距离残差与轨迹；重新构图后进行下一次决策。

候选图像来自候选的历史来源节点，并不假装看到了尚未到达的候选位置。在原始 V0 中，GT 只用于结束后的指标计算，不进入 GPT 上下文；可选 GT 经验模块仅从训练集提取规则，见上方独立说明。V0 绕过 ETP-R1 的语言导航评分，但保留其航点与全景编码作为图构建后端。

## 环境

经过实际评测的组合：Linux x86_64、Python **3.7.12**、CMake **3.14.0**、PyTorch **1.9.1+cu111**、torchvision **0.10.1+cu111**、Habitat-Sim **0.1.7 headless**、Habitat-Lab **0.1.7**、NumPy **1.20.3**。

```bash
conda env create -f configs/environment-rsi.yml
conda activate rsi
bash scripts/install_python_dependencies.sh
bash scripts/install_cmake.sh
python scripts/check_environment.py
```

原生 Habitat-Sim 与 TensorFlow 库存在导入顺序约束；请通过现有 runner 入口运行，不要在同一进程随意改变它们的初始化顺序。检查脚本将第三方包放在独立进程中验证，再检查真实 V0 入口。

`configs/environment-rsi.yml` 固定实际使用的 conda 包，`configs/requirements-rsi.txt` 固定 pip 包；`configs/environment-recorded.yml` 是合并参考记录。使用独立的 `rsi` 环境。旧版依赖需要可访问对应下载源；当前版本在既有 rsi 环境验证过，尚未在一台全新机器重新完整安装。上游 `environment.yaml` 是原项目的 Python 3.6 环境，不用于本 V0 复现。

## 数据与权重

先按 [上游准备说明](docs/ETP-R1_UPSTREAM_README.md) 获取有权限使用的 Matterport3D 场景和 [ETP-R1 extra files](https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files/tree/main)。场景、任务数据、权重不放入 Git 仓库。

关键路径：

```text
data/scene_datasets/mp3d/<scene>/<scene>.glb
data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz
data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz
data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth
pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt
```

航点/深度编码器等配套资源也需按上游 extra files 布局放置。`scripts/check_assets.py` 检查配置与源码引用的关键资源。评测 checkpoint SHA256：

```text
8f90cebba7eefb9648054aa74e8c8664f23e643073ef033b99edfbe85c54f61c
```

首次启动会从此权重提取 CLIP 状态到 `work/gpt_vln/clip_checkpoint.pt`。同一仓库切换 checkpoint 时应重新生成对应缓存。并行启动前先用单个 worker 准备缓存，避免并发写入。

## API 与反向代理

复制 `api.example.txt` 为 `api.txt`，仅在本地填写密钥和 `base_url`（包含 `/v1`）。`api.txt` 被 Git 忽略。客户端访问 `<base_url>/responses`，不依赖 `/models`。现有解析器要求密钥以 `sk-` 开头。

客户端使用 `requests.Session()` 并保留 `HTTP_PROXY / HTTPS_PROXY / NO_PROXY` 等环境设置；若网关必须经本机反向代理访问，应按自己的网关配置这些变量。仓库不设置任何个人网关地址或代理端口。

每次请求最大输出 2048 token；模型返回名必须与指定模型一致，否则报错，防止网关静默换模型。请确认你的服务端提供 `gpt-6.2-sol` 这个模型名称；它是本实验网关验证过的标识，不能据此假设所有 API 服务都提供相同名称。

## 运行

从仓库根目录执行，结果目录必须是新的。先单独跑一个 worker，完成资源/网关验证与缓存初始化：

```bash
python scripts/check_assets.py
python -m gpt_vln.runner --mode baseline --gpu 0 \
  --subset gpt_vln/subset20.json --output data/logs/baseline_check
```

复现两组固定子集对比（四个 worker，每个一个环境；按显存选择 GPU）：

```bash
python -m gpt_vln.benchmark --root data/logs/v0_comparison --gpus 0 1 2 3 --workers 4
python -m gpt_vln.report --root data/logs/v0_comparison --output data/logs/v0_comparison/export
```

仅跑 GPT，不重跑 ETP 对照：

```bash
python -m gpt_vln.runner --mode gpt --gpu 0 --model gpt-6.2-sol \
  --subset gpt_vln/subset20.json --output data/logs/v0_gpt_only
```

`benchmark` 固定使用 `gpt_vln/subset20.json`，不接受任意子集参数。全量测试或自定义子集请生成 manifest，再调用 `runner --subset`；多进程需将 IDs 分片且禁止重复。全量 manifest 可用：

```bash
python scripts/make_full_subset.py --output configs/val_unseen_all.local.json
# 以下命令会真正调用 API，按需要启动：
python -m gpt_vln.runner --mode gpt --gpu 0 \
  --subset configs/val_unseen_all.local.json --output data/logs/v0_full
```

固定子集种子 `20261202`，环境种子 `100`，`ALLOW_SLIDING=True`，`IL.back_algo=control`，高层最多 15 次动作。第 15 次强制停止；inspect 不消耗移动预算。原 ETP 在停止时可选择历史 STOP 概率最高的已访问节点；GPT 自行选择合法停止节点。

## 日志与已测结果

每个 episode 保存指标、真实低层轨迹、动作/执行反馈、上下文及图像引用、API 响应、token 和时间。API 日志不含 Authorization；图像 base64 替换为本地图像引用。日志仍包含任务图像和指令，因此默认不提交。

`results/v0_subset20/` 保存历史聚合与逐任务数值，`configs/v0_*_resolved.yaml` 保存实际配置快照（仅结果目录已改成相对路径）。GPT V0：SR 85%（17/20）、SPL 0.6330、nDTW 0.6523、NE 2.2244m；189 次 API，共 746,821 token，四 worker 墙钟 1,633.64 秒。小样本结果不能代表完整 Val-unseen。

总 token = 输入 + 输出；缓存输入和 reasoning token 分别属于输入/输出子项，不能再次相加。整组墙钟包括初始化，逐任务耗时之和在并行时重叠。原指标 `high_level_step` 从零计数，报告中的动作数为其加一。

## 来源与许可

基于 [ETP-R1](https://github.com/Cepillar/ETP-R1)，上游提交 `1570c82c1a6acde9d7d55ad8b9d3f02682152b1f`。保留上游代码、配置及 MIT/第三方许可，详见 `LICENSE`、`licenses/` 和 [上游 README](docs/ETP-R1_UPSTREAM_README.md)。模型与数据的使用条件遵从各自提供方。
