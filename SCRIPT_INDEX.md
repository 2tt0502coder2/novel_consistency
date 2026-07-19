# Long Text Consistency Experiment Scripts

本目录汇总小说长文本一致性实验中用到的脚本文件，不包含 `.env`、API key、生成正文、评测 raw JSON、日志或大体量结果文件。

## 目录结构

- `scripts/core/`
  - 当前最终复用的一套核心脚本。
  - 包括候选生成、depth 运行、encoder/decoder 生成、章节评测和分数聚合。
  - 默认候选生成入口为 `make_depth_from_parent.py`，支持 `add / replace / delete` 等结构化编辑操作，并调用 LLM 将最多 144 个 encoder/decoder pair 粗筛到 48 个。

- `scripts/runners/`
  - 通用连续搜索启动脚本。
  - `run_continuous_beam.sh` 从指定 depth 开始逐层运行，直到人工停止。

- `scripts/chinese_novel_comparison/`
  - chinese-novelist 对比评测脚本。

## 注意

- 运行脚本前需要自行配置 API 环境变量或 `.env`，本上传目录不会包含密钥。
- 实验结果以 `实验记录.md` 中的汇总表为准；本上传目录不包含生成正文、评测 raw JSON、日志或中间搜索记忆文件。
