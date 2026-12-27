# AttnVista

AttnVista 是一套中文 Transformer 可视化实验台。输入任意文本后，可以逐步观察小型语言模型如何把文本变成词元、向量和注意力权重，再依据计算得到的概率生成下一个词元。

## 启动

需要 Node.js 22 或更高版本。用 pnpm 运行项目脚本无需安装依赖。

```sh
pnpm start
```

在浏览器打开 `http://127.0.0.1:4173/`。也可用 `node tools/serve.mjs` 启动。通过 `PORT` 指定其他端口。推理发生在浏览器中，无需 API 密钥。

## 实验路线

- 从 **架构总览** 点击任意层内模块，观察 Transformer Block 的注意力、前馈和残差连接。
- 在 **Tokenizer → Sampling** 依次检查字符与 UTF-8 字节 ID、Embedding 向量、因果注意力矩阵、Q/K/V、GELU 激活、Logits 和采样分布。
- 输入一段文本并运行。用 **逐词元** 或 **逐阶段** 播放，也可暂停、单步、拖动进度条、调速和重播。输入最多 46 个词元，另有一个 BOS。
- 在 **参数** 中修改 Temperature、Top-k、Top-p、Greedy、生成上限和随机种子。切换绝对位置编码、RoPE 或关闭位置编码，或消融某个注意力头，在 Logits 页比较同一前缀的分数差异。
- 在 **KV Cache** 逐步对照复用与完整计算的词元对数和 Logit 差值，在 **MoE 路由** 观察 Top-2 专家打分与输出加权，在 **位置编码** 查看二维旋转或位置向量相加。
- 在 **A/B 对比** 独立调整两侧的位置编码、FFN、头消融和采样。实验沿用主时间轴当前生成步的同一前缀，并以共享种子产生同一个抽样值。两侧各预测一个词元。点击任一注意力矩阵的格子可同步查看同一查询和键，词表差异表显示 B − A 的 Logit 和过滤后概率。用「复制 A → B」归零，再改一个参数观察变化。
- 点击播放栏的 **↓ JSON**，在本机保存当前生成步的实验记录。记录含已运行的提示、词元、时间轴、模型权重说明、参数和真实中间值。对比页还会保存两侧参数、共享种子和逐词元差异。导出通过浏览器本地下载，JSON 包含提示原文，分享前请核对内容。

## 教学模型

AttnVista Tiny 是一个 2 层、3 头、宽度 24 的 decoder-only Transformer。上下文窗口为 48 个词元。词表含 445 项，模型含 44,989 个权重，计入可选 MoE 专家与路由器。字符词表覆盖常见 ASCII 字符和语料所含字符，其他字符使用 UTF-8 字节回退。

`src/corpus.json` 包含 46 条项目自写的中英文短句。训练脚本冻结固定种子初始化的 Embedding 和 Transformer Block，用 898 个下一词元样本训练输出投影及偏置。训练采用 Dense FFN 与 RoPE。训练集交叉熵从 6.08 降至 1.70，这一指标用于观察输出层拟合。随机初始化的 MoE 路径用于展示路由计算。自由输入可产生不连贯的续写。

```sh
pnpm train  # 重新生成 src/readout.json
pnpm test   # 数值和边界检查
```

## 浏览器验收

启动本地服务后，另开一个终端运行以下命令。`BROWSER_BIN` 指向本机的 Chromium、Chrome 或 Edge 可执行文件。

```sh
BROWSER_BIN="/path/to/chromium" node tools/check-browser.mjs
```

脚本验证计算面板、交互、播放与窄屏布局，并在 `out/shots/` 保存截图。若用不同端口，设置 `ATTNVISTA_URL`。

## 许可

[MIT](LICENSE)
