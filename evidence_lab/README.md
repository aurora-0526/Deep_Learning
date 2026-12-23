# 在 VS Code 中共用一套长文档选页实验

你负责 LongDocURL，队友负责 MMLongBench-Doc。你们运行同一份代码，各自保留本地数据、问答缓存和实验结果。第一轮只分析固定页数基线，不训练模型，不确定自适应规则，不调用付费 API。

第一次建议完成第一至第五节。第六节以后留给需要补数据或复现实验时查阅。

## 一、你在 Mac 上建立共用分支

用 VS Code 打开之前实际运行实验的 Git 项目根目录。左侧应能看到 src、data、runs。下载的分支源码 ZIP 缺少本地数据和 Git 历史。

打开“终端 → 新建终端”，在之前的 Python 环境里逐行运行。VS Code 左下角显示当前分支，命令面板里可用 Python: Select Interpreter 选择原解释器，再新开终端。

```bash
git rev-parse --show-toplevel
git branch --show-current
git status --short
git fetch origin
git branch -r
```

1. 确认终端位于项目根目录。当前分支预计为 feat/longdocurl-adaptive。远程列表应有 origin/main。
2. 如果第三行没有输出，可以直接继续。若有正在修改的源码，先在左侧“源代码管理”里只暂存自己的有关源码，在原分支提交。已有本地配置、密钥、数据和结果文件留在本机，不要批量暂存。无需清空项目。
3. 你们提供的两个快照都修改了 scripts/07_run_qa.py、src/eval/runner.py、src/qa/client.py 等文件。本次从远程 main 新建分支，保留两个原分支。旧分支独有的 ldu_lab 和根目录旧脚本在新分支中会暂时看不到，切回原分支即可。代码只依赖两个分支共有的模块和你们已有的数据文件。

首次建立共用分支，只由你执行一次。

```bash
git switch --no-track -c feat/evidence-baselines origin/main
git branch --show-current
```

看到 feat/evidence-baselines 再继续。如果已经在本机建过这个分支，直接用 git switch feat/evidence-baselines。如果远程已有共用分支且本机没有，按第三节拉取。

把下载的代码 ZIP 放在 Mac 的下载目录。在项目根目录解压。

```bash
unzip -n "$HOME/Downloads/evidence_lab_v1.zip"
python --version
python -m unittest evidence_lab.test_lab -v
```

如果浏览器已经自动解压，把解压出的 evidence_lab 文件夹拖到项目根目录即可，跳过 unzip。应当看到 evidence_lab/__main__.py 与 src/ 处于同一项目，避免嵌套为 evidence_lab/evidence_lab。若已有同名目录，先检查是否为本版，-n 会跳过已存在的文件。

建议 Python 3.10 或更新版本。原实验环境可继续使用。仅在缺少依赖时执行下列命令。离线分析无需安装 torch 或申请服务器。

```bash
python -m pip install "numpy>=1.24" "Pillow>=9.5" "requests>=2.28"
```

测试末尾应显示 Ran 13 tests 和 OK。测试只用临时生成的数据和模拟问答。

## 二、你只提交新增目录

```bash
git status --short
git add -- evidence_lab
git diff --cached --name-only
git diff --cached --check
```

暂存列表应只有 evidence_lab/ 下的 Python 文件和 README.md。若发现其他内容，在 VS Code 的“已暂存的更改”中点对应文件右侧的减号，保留文件但撤销暂存。仅在确认列表正确后继续。

```bash
git commit -m "Add shared fixed-budget page retrieval and QA diagnostics"
git push -u origin feat/evidence-baselines
git rev-parse --short HEAD
```

把最后一行的提交号发给队友。若使用 VS Code 图形界面，首次推送对应“发布分支”。避免在旧个人分支点“同步更改”，那只会同步该分支。两人第一次跑通后，可以按团队习惯从 feat/evidence-baselines 向 main 建立 Pull Request，合并前核对改动范围。你自己的旧实验分支继续保留。

## 三、队友在 Windows 的 VS Code 里拉取

队友在她原来存有 414 题本地数据和问答记录的项目里打开 PowerShell。先保存自己在 main 上尚未提交的源码修改，等你推送成功再执行。

```powershell
git status --short
git fetch origin
git switch --track origin/feat/evidence-baselines
git rev-parse --short HEAD
python -m unittest evidence_lab.test_lab -v
```

两人的短提交号应该一致。她不用再下载 ZIP，也不用重新提交这份代码。以后只更新已存在的本地共用分支时，两人都用下面两行。

```bash
git switch feat/evidence-baselines
git pull --ff-only
```

如果提示分支产生分歧，先看 git status 和 git log --oneline --graph -8。保留本地提交并协调，不要使用强制推送。若团队已通过 PR 合入 main，双方可切回 main 后执行 git pull --ff-only origin main。

## 四、各自在本机做第一轮免费分析

### 你跑 LongDocURL

```bash
python -m evidence_lab ldu --doctor
python -m evidence_lab ldu
open runs/evidence_lab/ldu/report/index.html
```

默认搜索下载目录里的 main300_vectors.zip。放在其他地方时，用实际路径替换引号内的路径，之后每次保持同一个参数。

```bash
python -m evidence_lab ldu --vectors "$HOME/Downloads/main300_vectors.zip"
```

预期是 53 篇、300 题、4,741 页。直接输入中预计 32 题不超过 60 页，268 题会截断。如果没有完整分数包，程序会尝试读取旧的前五页结果。缺失的 K 值不会自动补成零。

### 队友跑 MMLongBench-Doc

```powershell
python -m evidence_lab mm --doctor
python -m evidence_lab mm
Start-Process ".\runs\evidence_lab\mm\report\index.html"
```

预期是 50 篇、414 题、2,461 页，其中 79 题原生不可答。队友已完成的问答可直接从本地记录读取。只找到前五名时，视觉检索可以计算 K 为 1、3、5 的指标。缺失第六名以后排名时，先完成其余分析。

### 检查报告

首页按顺序展示固定 K 曲线、漏页分解、两种检索器的互补性、已完成的问答、配对得分和覆盖与回答的关系。离线报告可在浏览器打开，不需要启动服务器。也可在 VS Code 打开 report/start_here.txt。

如果未读到问答、题数与预期不符，先查看 report/notes.txt、report/overview.json、report/inventory.csv 和 report/exclusions.json。未执行、无法核验、缺排名与零分是不同状态。不要因导入失败就重新付费运行。

## 五、两人如何一起看结果

分别生成 runs/evidence_lab/ldu_summary.zip 和 runs/evidence_lab/mm_summary.zip。汇总包包含分组统计、总量、页面数、问题清单哈希和 HTML，不包含逐题原文、答案、图片、向量或密钥。保留逐题文件在本机。

队友把她的汇总包发给你，保存在 Mac 下载目录。你在项目根目录运行下面两行。

```bash
python -m evidence_lab combine runs/evidence_lab/ldu_summary.zip "$HOME/Downloads/mm_summary.zip"
open runs/evidence_lab/comparison/index.html
```

两库使用同一套指标，按数据集展示。合并后的 CSV 有 dataset 列。请分别报告两库分母和效果方向，避免把两库直接相加当成一次实验。要继续讨论后续方法，只需提供这两个汇总包。打开结果时可以先看三个问题。

1. budget.csv 中，多少题前三页已经找齐，多少题到第 6～10 名才找齐？后者只能在有完整排名的问题上计算。即使额外页有收益，也需要判断能否用推理时可见的信息提前识别这些题。
2. complementarity.csv 中，仅 BM25 找齐和仅视觉找齐各有多少题？one_swap_upper_bound 使用标注判断视觉前五页缺一页且该页在 BM25 前五页内的题数。它是潜在收益的上限，不能当成已实现的改进。
3. qa/coverage_outcomes.csv 中，找齐后仍有多少题零分、部分得分或拒答？如果大量错误发生在找齐之后，应先检查阅读、表格解析、推理或评分。高相关分数不等于证据充分。

signals.csv 按可观察量分组，查看前两名分差、第五与第六名分差、两路前五页重合数与漏页情况的关系。分组只作探索，相同数值不会被硬拆，某些组可能为空。此处没有自动选阈值或修改选页。后续若据此设计方法，要按 PDF 分开开发和验证，并说明这批数据已有前期探索。

## 六、方法、指标和数据说明

| 方法名 | 选页 | 问答输入 |
|---|---|---|
| head60 | 不超过 60 页输入全文，否则按原顺序保留前 60 页 | 图像 |
| bm25_5 | BM25 按每页文本相关度排序，最多取 5 个正匹配页 | 图像 |
| visual5 | ColQwen2.5 视觉排名前 5 页 | 按排名读图 |
| visual5_text | 与 visual5 使用完全相同的页面和顺序 | 页内提取文本 |
| bm25_5_text_sorted | BM25 选页后按页码排序 | 旧 text_rag 风格的纯文本补充组 |

另提供两种检索器的 K 为 1、3、8、10 的固定预算。可用页数不足 K 时只取实际可用页面，BM25 无正匹配时保留零页的覆盖统计并跳过空问答。原提示词按页码重排文本，新图文对照按视觉排名拼接各页，每页上限 20,000 字符。截断和空文本页单独记录。

- retrieval/summary.csv 按实验、文档长短、单页和多页、证据模态、文档或任务类型、答案格式等分组。均值按题计算，重叠分组不可相加。证据标注为空的可答题保留问答统计，排除在找齐率分母外。
- 选页召回率为命中标注页占全部标注页的比例。all_hit 为标注页全部进入所选集合的题目比例。evidence_precision 为命中标注页占实际所选页面的比例。未标注页仍可能含有替代证据。
- qa/summary.csv 使用 common_strict_answerable 比较可答题。整数要求数值相等，浮点相对误差至多 1%，普通字符串使用清洗后的编辑相似度，0.5 及以下计零，部分格式严格匹配。列表要求长度一致，排序后取逐项最低分。list_soft_answerable 为列表宽松评分敏感性分析。legacy_answerable 保留或按原仓库计算旧口径。这些是本研究的统一口径。
- 满分、部分得分、零分作答和拒答分开统计。原生不可答题看 correct_refusal 和 answer_on_unanswerable，可答题看 false_refusal。解析失败单列，不计成拒答。joint_rate 只在标注页有效且输出可评的可答题上计算找齐且满分的比例。引用和命中只提供证据使用线索。
- qa/paired_deltas.csv 的 difference 为左组减右组，同一问题配对，按 PDF 整体重采样 2,000 次，单篇不出区间。答案分数只用可答题，拒答按可答与原生不可答分组。transitions.csv 按右组变到左组统计。qa/paired_cases.csv、qa/rescore_audit.csv、rank_cases.csv 和 rankings.jsonl 供本地追溯。
- inventory.csv 记录各方法计划量、已匹配记录、跨方法相同输入复用数和缺少的请求。不同方法可能共用同一请求，缺口不能直接跨组相加。不同输入编码分别保留，LongDocURL 为 JPEG 最长边 1600、质量 85，MMLongBench-Doc 为原始 PNG。比较 Token 时优先看同库同题配对。API 延迟不含检索时间。
- 原始文件只读。每次分析刷新 runs/evidence_lab/数据集简称/report 及对应汇总包。缓存保留在同级 calls 和 visual_scores 等目录。要留存某轮汇总，可将汇总包另存为带日期的名字。

## 七、找不到文件时的排查顺序

Git 忽略了 data、runs、models 和常见虚拟环境。pull 不会把另一台机器的数据拉下来。先确认 VS Code 打开的就是以前运行项目的那个文件夹。

LongDocURL 默认输入包括以下文件。

- data/ldu_lab/sets/main300/examples.jsonl、bm25.json、ready.json 和 report.json
- data/ldu_lab/pages/docs 下的元数据和 images 下的原图
- runs/ldu_lab/main300/v1/protocol.json 和 train/visual.jsonl
- runs/jpeg_qa/main300/v1_auto1_edge1600_q85/settings.json、calls 下的缓存及 runs/matched_qa/main300/v1_auto1/plan.json
- 下载目录的 main300_vectors.zip，用于完整视觉排名。若仍有协议文件会校验 ZIP 指纹，并检查题目顺序、图片与编码设置。

MMLongBench-Doc 默认读取 data/raw/mmlongbench-doc/subset/examples.jsonl、data/pages/docs、data/index/bm25.json。历史问答记录默认读取 runs/mmlongbench 下三个目录中的 records.jsonl 与 config.json。

- 20261219_233807_full_context_main
- 20261218_143147_visual_rag
- 20261218_185406_text_rag_main

如果这三个目录一起移入了其他父目录，队友可使用以下命令并换成实际路径。

```powershell
python -m evidence_lab mm --mm-runs "D:\深度学习\archive_runs"
```

两库复用时核对题号、文档、问题、标注、实际页序、输入方式和可取得的模型配置。旧 MM 日志不能独立证明当时的提示词和图像字节完全相同，论文中说明沿用仓库历史运行。缺少配置或发现不一致时不自动采信答案。若旧问答只覆盖某个子集，单独报告样本数，尤其不要把恰好选到相同页面的少数题当作全量结果。

MM 如需前五名以后的完整排序，在具有原本地 ColQwen2.5 模型、相配套的运行环境及 data/index/colqwen/*.npz 页向量的机器上，才使用下列可选命令。只重新编码问题并与已有页面向量计算相似度，不会训练或请求付费问答。计算仍会占用机器资源。

```bash
python -m evidence_lab mm --encode-mm
```

如使用本地模型目录，可追加 --model 参数并提供含 colqwen 字样的对应模型路径。默认禁止联网下载模型。结果按 PDF 缓存到 runs/evidence_lab/mm/visual_scores。可将该目录复制回原机器相同位置，再运行普通 mm 命令。第一轮不需要这一步。

## 八、可选的问答预览和诊断

下面均为预览命令。第一轮可以全部跳过。--limit 是所选方法共同题目序列的累计前 N 题，包含已有缓存，绝非花费上限。文档按固定种子轮流取题。--scope 支持 short、long、answerable、unanswerable、all。先看终端实际新增的调用数和图片数。

```bash
python -m evidence_lab ldu --qa bm25_5 visual5 visual5_text --scope short --limit 2
python -m evidence_lab mm --qa bm25_5 visual5 visual5_text --limit 2
python -m evidence_lab ldu --qa visual5 remove_gold remove_other --limit 2
python -m evidence_lab ldu --qa visual5 repair_gold --limit 2
python -m evidence_lab mm --qa unanswerable_top unanswerable_random --scope unanswerable --limit 2
```

- remove_gold 替换视觉前五页内排名最靠后的标注页。remove_other 在同题换掉非标注页，放入同一张未选非标注页作对照。只保留两种干预均能完成的题。qa/removal_control.csv 只看基线满分且三组齐全的题。
- repair_gold 在前五页放得下时，用遗漏的标注页替换同等数量的非标注页。以上干预都依赖参考标注，只用于诊断。
- unanswerable_top 和 unanswerable_random 针对原生不可答题，一组用视觉前五页，一组从其余页无放回抽五页，两组都按页码排序，不足十页的文档排除。随机抽页只用于此对照。没有配对问答结果时不能据此推断诱导强答。
- 只在今后决定付费、确认材料可以发往配置的服务且已检查账单预算时，才在本机环境设置 MATPOOL_API_KEY，并在原预览命令后追加 --paid --confirm 和实际确认码。默认服务为 token.matpool.com 的 Qwen3-VL-Plus，温度 0，最大输出 512 Token。代码不记录密钥，不发送标准答案或证据标注。
- 请求按实际输入去重，逐条写入 calls。已缓存的解析失败不会自动重发。发送中断时会保留 pending.json，停止自动重试。先核对服务端账单、请求键和本地 calls。确认请求已落盘或确认可接受重发成本后，将该标记移至独立留档位置，再重新预览。不要同时运行旧问答脚本和新付费命令。
