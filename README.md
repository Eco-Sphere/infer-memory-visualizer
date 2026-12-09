# Infer Memory Visualizer

面向分布式 MoE 大模型推理的单卡显存估算与可视化工具。通过选择厂商与权重、调整并行策略、批量规模和缓存精度，可以快速拆解权重、KV Cache、激活值、通信缓冲区及运行时开销，辅助部署前的容量规划。

![Infer Memory Visualizer 界面预览](./public/og.png)

## 在线使用

[打开 Infer Memory Visualizer](https://eco-sphere.github.io/infer-memory-visualizer/)

所有计算都在浏览器中完成，不需要上传配置或推理数据；模型结构参数与权重张量清单会直接从 ModelScope 实时拉取。

## 使用方法

1. **一级选择厂商**：下拉默认显示 `厂商（owner）`，例如 `DeepSeek（deepseek-ai）`、`Ling（inclusionAI）`、`Ring（inclusionAI）`。
2. **二级选择权重**：列出该厂商下的**原始权重**（`deepseek-ai/DeepSeek-V3.1`）及其 **Eco-Tech 量化权重**（`Eco-Tech/DeepSeek-V3.1-w4a8-mtp-QuaRot`），原始权重按字母序、量化权重紧跟在所属原始权重之下按字母序排列。
3. 选中后页面自动拉取该权重的 `config.json`（结构参数）与全部 `safetensors` 分片头部（逐张量 `dtype × shape`），加载期间按「已接收分片数 / 总分片数」显示进度条，完成后计算单卡权重占用。
4. 配置 DP / TP / EP 及高级切分（Attention、O-Proj、Embedding、LM Head、Shared Expert 的独立 TP），设置 batch、KV Cache 精度与运行时开销，实时查看各部分占比与总显存。
5. 需要留档时点右上角的 **导出 Excel**：把当前选中权重的权重切分与显存明细导出为单个 `.xlsx`（未选择权重时按钮为禁用态）。

## 功能

- 按「厂商 → 原始权重 / 量化权重」两级选择，覆盖 DeepSeek、GLM、Gemma、Qwen、Kimi、MiniMax、Step、Ling、Ring、Hunyuan、InternVL 等厂商。
- 动态从 ModelScope 拉取结构参数与权重张量清单，无需内置写死的模型参数。
- 逐张量计算权重显存（全量精确），并按模块通用切分估算单卡权重。
- 已拉取的权重清单在会话内缓存：切换权重（含切回看过的权重）复用缓存，调整 DP/TP 等并行参数只重算切分、不重复请求；分片 header 并发拉取，并按「已接收分片数 / 总分片数」实时上报进度条。
- 支持 `w*a*` 量化权重（含 INT8/INT4 及 `mxfp8`/`mxfp4` 的 payload + scale）与原始 BF16/FP8 权重。
- 估算激活值、HCCL buffer、ACLGraph、CANN/PTA/算子与 Device OS 开销。
- 对本地实现的 `Step-5-Preview` 与 `kv-cache-calculator` 已收录的模型，独立配置 KV Cache 与 Index Cache 的上下文长度、序列数和精度。
- 一键导出 Excel：单张工作表按「权重（张量）类别 × 切分方式（TP / EP / 复本）」汇总全模型与单卡占用，末尾给出单卡与全模型合计，下方附结构、并行配置与显存构成等基础信息。
- 支持流水线并行（PP）：配置 PP 级数与每级层数分布，逐 stage 显示权重/KV 占用并以最重 stage 作为单卡结论。
- 支持 Step-5 家族（当前为 `Step-5-Preview` 及其 Eco-Tech 量化权重 `Step-5-Preview-w8a8-mxfp8`；正式版 Step-5 发布后作为同级原始权重追加）。
- 提供浅色/深色界面和响应式布局。

> [!NOTE]
> 权重显存对清单内所有权重均支持（逐张量精确）；KV Cache 与 Index Cache 对本地实现的 Step-5-Preview，以及上游 `kv-cache-calculator` 已收录的模型（MiniMax M3/M2.7、DeepSeek V3/V3.2/V4、GLM-5/5.1/5.2、Kimi K2.5/K2.6、Qwen3 系列等）展示，其余模型暂不支持。

## 核心原理

### 权重显存：逐张量、从 safetensors header 计算

本项目不再按「模块 × 矩阵形状 × 精度」手推近似公式，而是直接读取权重文件的 **safetensors header**：

1. 读取文件头 8 字节的 little-endian u64，得到 header JSON 长度；
2. 读取 header JSON，其中每个张量给出 `{ dtype, shape, data_offsets }`；
3. 每个张量的字节数取 header 里的 `data_offsets` 区间长度（缺失时才回退 `numel × dtypeBytes(dtype)`），因此 `F8_E8M0` 这类 scale dtype 也能精确计入。

这样得到的是**完整模型权重的精确值**，对任何架构、任何命名都成立，无需维护手写公式。量化权重的 `scale`、`offset`、`quant_bias` 等辅助张量也一并作为独立张量计入。

**MXFP 格式的存储结构**（已实测）：

| 量化命名 | weight payload | scale |
|---|---|---|
| `w8a8-mxfp8` | `F8_E4M3`（1 B/元素） | `U8` [out, in/32] |
| `w4a4-mxfp4` | `U8` 打包（shape 已减半，等价 0.5 B/元素） | `U8` [out, in/32] |

因为 payload 与 scale 一开始就被拆成独立张量存在 header 里，所以字节数仍是 `numel × dtypeBytes` 直接求和，无需额外推理 block scale。

**单卡权重**按张量所属模块应用通用切分规则（近似，后续可逐架构细化）：

- 路由专家 `÷ EP`；
- 注意力 QKV `÷ attentionTp`，O-Proj `÷ oprojTp`；
- Dense MLP `÷ TP`，Embedding / LM Head `÷ embeddingTp / lmHeadTp`；
- Shared Expert、Router、Norm、视觉塔等复制（`÷ 1`）。

不同架构的命名差异在 `classifyTensor` 里统一处理，例如 Step 系列把路由专家的三个矩阵合并在 `moe.*_proj`（形状含专家维，命名中没有 `expert` 字样）、共享专家写作 `share_expert`、MTP 输出头挂在 `shared_head.output`，这些都会分别归入路由专家、共享专家与 LM Head。

### 权重清单来源

量化权重清单来自 ModelScope 上的 Eco-Tech 仓库，经过选型过滤后静态维护在 [`app/model-index.ts`](./app/model-index.ts) 中：只保留 `w*a*` 量化，并排除 `xllm`、`mindie`、`310`、`eagle`、`pdmix`/`nopdmix`、`LAOS` 等非通用或硬件专属版本。原始权重的 owner 通过厂商前缀映射（如 `DeepSeek-*`、`GLM-*`、`Ling-*`/`Ring-*`）。

分片列表通过 `model.safetensors.index.json` 的 `weight_map` 推导（ModelScope 的 `repo/files` 列表 API 无 CORS 头，纯浏览器静态部署无法直接使用）；同时额外探测不在 `weight_map` 里的「可选附加权重」（如 QuaRot 的 `optional/quarot.safetensors` 全局旋转矩阵），命中则并入分片列表与张量清单，避免漏算这部分显存。加载进度条的分母即为「主分片 + 可选权重」的总文件数。

### 加载进度

加载分为两个阶段：先定位并读取权重的 `config.json` 与索引（此时显示「正在加载权重索引…」），随后并发拉取各 safetensors 分片 header，并按「已接收分片数 / 总分片数」在 ACTIVE MODEL 卡片的参数行处显示读条。

### 其余开销

- KV Cache 基算复用 [`kv-cache-calculator`](https://github.com/Eco-Sphere/kv-cache-calculator)。其网页版的单卡分摊按缓存组头数进行（KV 组按 KV 头数切分，头数少于 TP 时在卡间重复；索引器只有单个 K 头，因此每卡保留完整副本），本仓库直接复用该结果。
- Step-5 的索引器缓存按 **每 8 个 token 压缩成一个 FP8 摘要**（`index_head_dim = 256`，单头），其模型数据与公式已随 vLLM-Ascend 适配一起合入上游 [`Eco-Sphere/kv-cache-calculator`](https://github.com/Eco-Sphere/kv-cache-calculator)，本仓库直接依赖上游 `master` 的提交。
- 激活值与 HCCL buffer 根据 token 数、并行规模、专家数量和最大 batch size 估算。
- ACLGraph、CANN 及算子开销允许手动配置；Device OS 当前按固定值（4.25 GiB）计入。

## 计算范围

```text
单卡显存 = 权重 + KV/Index Cache + 激活值 + HCCL buffer
         + ACLGraph + CANN/PTA/算子 + Device OS
```

本工具结果可用于开发阶段验证显存占用，以及部署阶段估算最大并发。实际占用还会受到推理框架版本和算子实现的影响，上线前请使用目标环境进行实测。

## 本地开发

### 环境要求

- Node.js `>=22.13.0`
- npm

### 启动项目

```bash
git clone https://github.com/Eco-Sphere/infer-memory-visualizer.git
cd infer-memory-visualizer
npm install
npm run dev
```

开发服务器启动后会在终端输出本地访问地址。项目基于 React、TypeScript 和 vinext 构建。

## 常用命令

```bash
npm run dev          # 启动开发服务器
npm run lint         # 运行 ESLint
npm test             # 构建 Pages 产物并运行全部测试
npm run build        # 创建生产构建
npm run build:pages  # 创建 GitHub Pages 静态产物
```

开发计算逻辑时，也可以单独运行测试文件：

```bash
node --test tests/weight-calc.test.mjs      # 张量分类与权重切分
node --test tests/config-model.test.mjs     # config.json 结构参数提取
node --test tests/model-index.test.mjs      # 模型清单数据完整性
node --test tests/kv-cache-model.test.mjs   # KV Cache 计算适配
node --test tests/xlsx.test.mjs             # Excel 生成器（ZIP + OOXML 结构）
node --test tests/export-excel.test.mjs     # 导出表内容与样式分配
```

## 项目结构

```text
app/
├── page.tsx             # 计算器界面与整体显存建模
├── model-index.ts       # 厂商 → 原始权重 → 量化权重的静态清单与 owner 映射
├── modelscope.ts        # ModelScope resolve 拉取（config + safetensors header + 分片定位）
├── safetensors.ts       # safetensors header 解析（dtype/shape/字节数）
├── weight-calc.ts       # 张量归类与权重（全量/单卡）计算
├── config-model.ts      # config.json → 统一结构参数
├── kv-cache-model.ts    # KV/Index Cache 计算适配
├── xlsx.ts              # 零依赖 .xlsx 生成器（ZIP + OOXML + 样式）
├── export-excel.ts      # 导出表内容组织（类别汇总、合计、基础信息）
└── globals.css          # 全局样式
tests/                   # 计算逻辑与渲染测试
docs/
└── legacy-minimax-weight-formula.md  # 旧版 MiniMax 手写公式（已归档）
scripts/build-pages.mjs  # GitHub Pages 构建脚本
worker/                  # Cloudflare Worker 入口
```

## 数据与精度

- 结构参数与权重张量**动态来自 ModelScope** 的 `config.json` 与 `safetensors` header，不在代码中写死模型参数。
- 权重显存以 safetensors header 为权威来源，全量值精确；单卡切分为通用近似，详见上文「核心原理」。
- 模型权重清单（厂商/owner/量化变体）静态维护在 [`app/model-index.ts`](./app/model-index.ts)，**只收录可匿名访问的公开权重**（网页端需直接拉取，私有或需审批的仓库不在范围内）；新增权重需同步补充过滤规则与回归测试。
- 旧版手写的 MiniMax 权重公式已归档至 [`docs/legacy-minimax-weight-formula.md`](./docs/legacy-minimax-weight-formula.md)，仅作数据逻辑与计算公式参考。
- 导出的 Excel 与界面同源：类别汇总的「单卡 bytes」合计恒等于界面「单卡权重」，已在 `tests/weight-calc.test.mjs`（类别合计 = 模块级单卡权重）与 `tests/export-excel.test.mjs`（表内合计行）中断言。

如果你发现模型参数、计算假设或结果存在问题，欢迎提交 [Issue](https://github.com/Eco-Sphere/infer-memory-visualizer/issues)。请附上输入配置、预期结果、实际结果和可验证的数据来源。

## 参与贡献

欢迎贡献模型支持、计算修正、测试、界面优化和文档改进。开发流程及 Pull Request 要求请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## 致谢

- [`kv-cache-calculator`](https://github.com/Eco-Sphere/kv-cache-calculator)：KV Cache 占用计算工具。
- [`vinext`](https://github.com/cloudflare/vinext)：基于 Vite 的 Next.js 兼容运行时。

## License

本项目采用 [MIT License](./LICENSE) 开源。

### Step-5-Preview

在「Step → Step-5-Preview」中选择 `stepfun-ai/Step-5-Preview`，加载官方 FP8 权重的真实 shape、scale 与计算公式。同一模型下也可选择 `Eco-Tech/Step-5-Preview-w8a8-mxfp8`；其 MXFP8 权重与 U8 block scale 分别按实际存储 shape 计入，复用 Step-5 缓存适配。模型为 92 个主层、352 个路由专家、TopK=8、hidden size 4096；默认 TP=4、DP=8 时每卡 11 个路由专家。主干与启用的 MTP 层权重按索引指定的分片来源计入，同名旧副本不重复统计。

缓存使用本地适配，依据官方 [config.json](https://modelscope.cn/models/stepfun-ai/Step-5-Preview/resolve/master/config.json)、[inference/model.py](https://modelscope.cn/models/stepfun-ai/Step-5-Preview/resolve/master/inference/model.py) 与 [inference/kernel.py](https://modelscope.cn/models/stepfun-ai/Step-5-Preview/resolve/master/inference/kernel.py)：

- 69 个滑窗层各分配 512 token；23 个 DSA 层保留完整 K/V，容量向上对齐到 16 token。
- 每卡 KV head 数为 `max(1, ceil(4 / Attention TP))`。TP 超过 4 时 KV/provider group 复制，不继续按比例缩小。
- DSA Index Cache 按每 8 token 一份 256 维 FP8 summary 计算，在 TP 间复制。
- MTP 最多 3 层，均为滑窗层，只增加滑窗 KV，不增加 DSA Index Cache。MTP=0 时排除全部投机层权重；设为 1/2/3 时按层编号依次计入相应层权重，并增加对应的滑窗 KV。
- Indexer K/Z 和 `ssmax_s` 权重复用完整副本；Indexer Q/W 随 provider group 切分。官方 TP 布局的 Shared Expert TP 应与 TP size 一致，可在界面配置。

缓存数值按上述分配容量估算，不含页表、长度计数器、RoPE 缓存等运行时辅助数据；部署框架采用不同缓存策略时可能不同。
