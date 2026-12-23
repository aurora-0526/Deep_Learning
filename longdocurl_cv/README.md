# LongDocURL 实验 · Mac / zsh

在仓库根目录执行。此目录基于附件版本 561628b，只新增文件，复用项目 src 中的数据、特征、选择器、问答和评分代码。执行前确认 Git 分支与队友同步。矩池云配置只保存变量名，不要粘贴密钥到任何 JSON 或脚本中。

## 1　环境与测试

请在同一个终端执行。以下方式给项目单独建环境，若已有合适的独立环境可以直接激活。Mac 上的 Python 3.12 可以先用下面的组合。清华镜像只用于 Python 包。数据集和模型依然来自 Hugging Face 或队友已有的缓存。

```zsh
python -m venv .venv
source .venv/bin/activate
python -m pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple --timeout 300 --retries 5 -r requirements-core.txt "PyMuPDF==1.26.5"
python -m unittest discover -s tests
python longdocurl_cv/test_run.py
```

新开终端需回到仓库并再次激活环境。测试使用临时目录和模拟数据。最后会出现模拟问答产生的无意义分数，只看测试的 OK。若队友确认了其他 PyMuPDF 版本，正式渲染前可统一版本。建议记录两边运行时的依赖版本。

## 2　从标注到五折试跑

```zsh
zsh longdocurl_cv/prepare.zsh subset
```

核对 selected_docs 为 20、seed 为 42、selected_questions 符合实际。首次运行此命令只取标注。下一步会下载约 2.63 GB 的 PDF 总包，解出所选文档，整篇渲染为 144 DPI 图片，构建 BM25 索引，检查页码与数据量。先看磁盘空间，解包、图片和后续向量要额外占空间。若有已有的 LongDocURL 同名目录，先确认其内容。all 会复用已有 PDF 和页面图片，重写本实验的页面元数据与 BM25 索引。更新数据或渲染设置后请先另存旧目录。

```zsh
df -h .
zsh longdocurl_cv/prepare.zsh all
python longdocurl_cv/run.py pilot
```

路径为 data/raw/longdocurl、data/pages_ldu 和 data/index_ldu。抽查 3–5 题，至少覆盖数值和跨页问题。证据页对齐 PDF 物理页，从 1 开始。检查空文字页数量，扫描件可能缺文字。提取文字用 PyMuPDF，不做 OCR。pilot 强制用文字特征，仅验证本地训练流程。它与正式实验分开保存。

## 3　昇腾只计算 LongDocURL 的页面向量

确认队友 04 使用的视觉模型及版本、渲染设置、候选数和训练配置。模板依附件默认值使用 vidore/colqwen2.5-v0.2，问答按 docs/progress.md 使用 Qwen3-VL-Plus。若实际配置有差异，在两次正式实验之前一次性核对并固定。数据和模型目录不跟随 git push。把同版代码和完整的 data/pages_ldu/ 传到队友已配置好的 PyTorch 昇腾环境，保留目录结构。不要在服务器覆盖预装的 torch 栈。新装依赖按主 README 的昇腾约束文件流程操作，pip 可临时加清华源。

```bash
python -c "import torch, torch_npu; print(torch.npu.is_available())"
python scripts/04_build_visual_index.py --config longdocurl_cv/matpool.json --pages data/pages_ldu --out data/index_ldu/colqwen --device npu --batch-size 2 --limit-docs 1
python scripts/04_build_visual_index.py --config longdocurl_cv/matpool.json --pages data/pages_ldu --out data/index_ldu/colqwen --device npu --batch-size 2
```

每篇 PDF 生成一个 .npz。04 跳过已有文件，不要复用来自别的模型或页面版本的目录。把完整的 data/index_ldu/colqwen/ 下载回 Mac 对应路径。这里不需传队友 MMLongBench-Doc 的页面向量。若要运行原仓库 visual_rag，问题仍需 ColQwen 实时编码，可在服务器先测试。把题单、BM25 等一并同步后才能在服务器跑原脚本。

## 4　先独立训练，再做冻结权重迁移

```zsh
python longdocurl_cv/run.py train
cat runs/ldu_selection/v1/train/retrieval.json
```

按排序后的 doc_id 以 seed 42 打乱轮分 5 组。每折用 16 篇的标注训练，用另外 4 篇测试，A0 使用反事实构造，A1 关闭反事实构造。训练样本只来自当折训练文档。每个问题仅由对应留出折的选择器选页。此入口替代原 05 和 06，直接调用同一套 build_dataset、train 和 EvidenceSelector，避免 06 再按题划分。不会训练或下载问答大模型。权重保存在 runs/ldu_selection/v1/train/fold_1/a0/weights.json 等位置。单折权重不能拿去评估全部 20 篇。

在拿到队友的两份权重后，按以下路径放到本地，使用相同题单、特征和页数预算。

```zsh
python longdocurl_cv/run.py transfer --a0 models/mmlongbench/selector/weights.json --a1 models/mmlongbench/selector_a1/weights.json
cat runs/ldu_selection/v1/transfer/retrieval.json
```

仅拿到 A0 可省略 --a1。迁移阶段不训练。先固定实验设计和配置，即使先跑独立训练，也别根据 LongDocURL 结果为迁移模型挑权重或调参。建议要求队友提供主训练集的文档划分、配置及权重版本。脚本核对特征名称、顺序和题单，无法判断权重真实训练来源或向量对应的模型版本，需要人工确认。若原主集按题划分，不应将其称为按文档留出。

- 主结果用每组的 retrieval.json，分母是有证据标注的可回答题。按题汇总所有留出预测，避免直接平均不同题数的折。每组 a0.jsonl 和 a1.jsonl 可按 qid 配对。bm25 为文本检索选页，正分少时可能不足 5 页。
- 使用整篇 PDF 检索，沿用原项目 BM25 在全部未标注页面计算的 IDF。这是共享固定文档库设置，训练与留出按 PDF 隔离监督标签。报告中说明这一点。不要宣称所有预处理都只看过训练文档，或直接和官方榜单比较。
- 默认 tag 是 v1。为避免覆盖，重复运行同一个模式请指定新 --tag（例如 --tag v2），配对实验使用同一 tag，后续 ask.py 也传同一个 tag。不要在两次实验间替换数据、向量或共享代码。
- 05/06 的样本级离线排序成绩与这里真实文档选页的指标不同。汇报分别列出两者。分组并记录单页、多页或任务类型；20 篇文档的结果应说明样本量限制。

## 5　可选的矩池云问答，单独计费

基础模型地址和名称来自进度文档，可对照 [官方接口说明](https://www.matpool.com/supports/doc-API-token-models)。其余设置沿用附件默认值，正式运行前与队友核对。无需队友的 API Key。若只研究证据选取，到第 4 步就有结果。以下无 --paid 时仅检查待处理图片和题单，不联网。

```zsh
python longdocurl_cv/ask.py train a0 --limit 1
```

如需真实问答，用自己的矩池云 API Token 在本地交互式输入。以下真实调用将向服务商发送问题和选中页面并消耗模力豆。先核对权限、剩余额度和单题消费。

```zsh
read -rs 'MATPOOL_API_KEY?粘贴矩池云 API Token 后回车（不回显）: '
echo
export MATPOOL_API_KEY
python longdocurl_cv/ask.py train a0 --limit 1 --paid
unset MATPOOL_API_KEY
```

检查 runs/ldu_qa/v1/train_a0/records.jsonl 中的 parsed、answer、selected_pages、tokens_in 和 tokens_out。之后如需继续，重新设置环境变量，逐步加大 --limit。它表示目标总题量，0 代表全部，--paid 才真实调用。相同代码提交和配置下按已落盘的题目续跑，切勿同时运行同一个目标的两个进程。中断或接口重试仍可能产生费用。部分结果写 partial.json，全部完成后写 metrics.json。其他组合为 train a1、train bm25（同一 BM25 选页，图片问答对照）、transfer a0 和 transfer a1。所有 ask.py 组合把选中页面的图片传给相同问答模型。BM25 若零命中会警告，此时只有问题输入。

原仓库的 text_rag 给文字，visual_rag 和 full_context 给图片。需要单独跑这些基线时，先设置环境变量，再按方法试 1 题，原 07 不带 --dummy 就会计费。

```zsh
python scripts/07_run_qa.py --config longdocurl_cv/matpool.json --subset-file data/raw/longdocurl/subset/examples.jsonl --pages data/pages_ldu --bm25 data/index_ldu/bm25.json --embeddings data/index_ldu/colqwen --method text_rag --limit 1 --out runs/ldu_baseline_pilot
```

需要其他基线时替换 --method。全文输入默认最多 60 页，可能被服务商进一步限制。完整输入与截断分组报告。用同题比较得分、成本、引用页和拒答，没有不可答题时正确拒答率记为不适用。问答时延不含检索。正式结果与试跑分目录保存，不要混合汇总。

## 6　Git 提交和共享

只提交本目录里的 6 个文件。数据、权重、运行结果、密钥以及 .venv 均留在本地。避免直接推送 main 或强推。若队友更新了公共代码，合入前同步检查并重新跑测试。代码提交后与队友共享分支名、commit 和实验设置。

```zsh
git branch --show-current
git status --short
git add -- longdocurl_cv/{README.md,matpool.json,run.py,ask.py,prepare.zsh,test_run.py}
git diff --cached --stat
git diff --cached --check
```

确认当前分支为 feat/longdocurl-cv 且暂存区只有预期文件后再执行。

```zsh
git commit -m "Add LongDocURL document-level CV and frozen selector evaluation"
git push -u origin feat/longdocurl-cv
```

若没有仓库写入权限，联系队友添加协作者或使用自己的 fork 发起 PR。待对方审阅再合并。
