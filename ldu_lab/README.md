# LongDocURL 实验手册 · Mac、昇腾与矩池云

**起点**　当前已有 20 篇 PDF 对应的 125 道题的标注。先保留它，额外预览 300 题的总页数。选定一份题单后再渲染、编码和训练。下文以 main300 为例。若时间紧，用 p125 替换后续命令中的 main300。这个目录直接复用仓库 src，不依赖上一版 longdocurl_cv。适配的源码快照为 561628b。

| 环节 | 运行位置 | 是否花模力豆 | 产物 |
|---|---|---|---|
| 题单、渲染、试训练 | Mac | 否 | data/ldu_lab，runs/ldu_lab |
| 视觉编码 | ModelArts，按实际资源计费 | 否 | 每篇的池化向量及各题视觉相似度 |
| 正式训练、迁移、选页对比 | Mac | 否 | 五折权重、每题 Top-5、CSV |
| Qwen3-VL-Plus 问答 | Mac 调矩池云 | 仅显式加 --paid | 逐题记录、费用相关统计 |

## 1　保护当前工作

先在 Deep_Learning 根目录查看 git status -sb 和 git branch --show-current。如果已有自己的实验分支就继续用。若在 main 且本地有修改，用 git switch -c feat/ldu-lab 从当前状态新建分支，保留现有修改。不要清理工作区或覆盖已有文件。Safari 若自动解压，可以从下载目录复制 ldu_lab；同名目录已存在时先核对差异，避免混合两个版本。

```zsh
git status -sb
git branch --show-current
unzip -n ~/Downloads/LongDocURL-Lab.zip
source .venv/bin/activate
python -m unittest discover -s tests
python -m unittest ldu_lab.test_lab -v
python -m ldu_lab --help
```

无需重装可用环境。仅当依赖缺失时执行以下命令。

```zsh
python -m pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple --timeout 300 -r requirements-core.txt 'PyMuPDF==1.26.5'
```

新增文件都在 ldu_lab 下。确认本地分支正确，检查暂存区已有内容，避免把其他改动一起提交。建议在开始训练前提交代码，固定版本。已有暂存内容时以下 commit 用 --only 限定目录。

```zsh
git add -- ldu_lab
git diff --cached --stat -- ldu_lab
git diff --cached --check -- ldu_lab
git status -sb
```

确认目录只有 README、Python 源码和无密钥的 matpool.json 后，执行下面两行。推送示例仅适用于自己的 feat/ 分支，其他分支名先人工确认，禁止强推。

```zsh
git commit --only -m "Add LongDocURL grouped CV, frozen transfer and paired QA evaluation" -- ldu_lab
branch=$(git branch --show-current)
if [[ "$branch" == feat/* ]]; then git push -u origin "$branch"; else echo "未推送，请确认个人分支名称"; fi
```

若远端没有写权限，请让队友添加协作者。只发个人分支，约定好之后再提 PR。队友更新了公共代码时，保留现有修改，先检查差异再合入并重测。不要把 data、runs、密钥、模型缓存或服务器任务包加入 Git。旧 longdocurl_cv 可留在本地，本版本在团队成员机器上只需现有仓库和 ldu_lab。

## 2　只预览题量和页数

```zsh
python -m ldu_lab plan p125 --reuse
python -m ldu_lab plan main300 --questions 300
```

两行只读本地标注，不下载 PDF。已有的题单按名称冻结。再次查看使用 python -m ldu_lab info main300。两个可选的规模示例为 python -m ldu_lab plan large500 --questions 500 和 python -m ldu_lab plan docs40 --docs 40。三种参数互斥。

- --reuse 从 data/raw/longdocurl/subset 读取原有题单，不重新抽样。检查第一行是否显示 20 篇、125 题、seed 42。
- --docs N 按仓库的分层轮转抽 N 篇并保留全部问题，超过 500 题会停止。分层依据是文档第一题的任务标签。新增报告里的 task_questions 才是按题统计的分布。
- --questions N 支持 5 到 500。先按原算法选到足够题量的文档，再在每篇至少保留一题的条件下以固定种子从剩余题中抽满 N。该方案有第二层抽样，报告中需说明。扩大规模不保证保留初始 125 题的每一道。不要将两份有重叠的题单拼接或当成两次独立验证。
- 若扩样缺原始标注，请确认 data/raw/longdocurl/LongDocURL_public_with_subtask_category.jsonl 在本地。缺失时可以用下方命令补回，已存在就跳过。浏览器若能连接，也可从官方文件页下载该文件放到同一路径。

```zsh
F=data/raw/longdocurl/LongDocURL_public_with_subtask_category.jsonl
if [[ ! -s "$F" ]]; then
  curl -fL --connect-timeout 12 --max-time 240 -o "$F.part" "https://hf-mirror.com/datasets/dengchao/LongDocURL/resolve/main/LongDocURL_public_with_subtask_category.jsonl" && python -c 'import sys; from src.data.longdocurl import load_longdocurl; assert len(load_longdocurl(sys.argv[1]))>=500' "$F.part" && mv "$F.part" "$F"
fi
```

规模选择应看实际 PDF 页数、剩余 NPU 时间和模力豆。题量影响问答次数，页数决定渲染、上传和视觉计算的大头。建议先只为一份正式题单生成视觉包。若扩样，已有 PDF 和渲染页面会复用，每份题单的索引和视觉任务单独生成，旧向量包不可直接混用。

## 3　Mac 下载、渲染和本地五折试跑

```zsh
df -h .
python -m ldu_lab prepare main300
python -m ldu_lab pilot main300
python -m ldu_lab pack main300
ls -lh data/ldu_lab/main300_npu.zip
```

prepare 复用 data/raw/longdocurl/pdf_files.tar.gz。缺失时先用第三方 HF-Mirror，失败后试官方；通过 curl 直接取公开文件，不传 HF Token，支持服务器允许的断点续传。下载中断可重跑。运行前按官方文件页的 SHA-256 核对 2.63 GB 压缩包，解出指定文档。若已有文件校验失败，保留原件另行核验。下载较大文件时先确认可用磁盘空间。

脚本使用 PyMuPDF 渲染 144 DPI PNG，抽取文字并运行原项目页面模态检测，完成每篇后写元数据。打印总页数、空文字页及可完整输入 20、40、60 页上限的题数。抽查几题的 PDF 物理页码、表格、数值答案。读取 evidence_pages 直接使用 1 起始页号。整篇 PDF 检索，评分沿用团队规则，与 LongDocURL 官方逐题图片范围和评分设置可能不同。

pilot 用文字特征试跑 A0、A1 和 BM25，输出仅用于检查流程。正式视觉结果在 train 下。pack 生成一个可单独运行的 ZIP，含页面图片、问题、编码脚本和依赖清单，不含答案标注、密钥和问答配置。只上传这一个包。

## 4　华为云 ModelArts 终端

优先与队友协调同一实例或同一环境，确认可用时段、模型目录、依赖、NPU、磁盘。截图中的 PyTorch + CANN、单卡 ascend-snt9b1、50 GiB EVS 是建议规格，实际以控制台为准。只在包就绪后开机。将 main300_npu.zip 上传至自己的 /home/ma-user/work/yolanda_ldu/ 目录。首次使用时先在终端创建目录。不要改动队友工作目录。

```bash
mkdir -p /home/ma-user/work/yolanda_ldu
cd /home/ma-user/work/yolanda_ldu
df -h .
python -c "import torch,torch_npu; print(torch.__version__,torch_npu.__version__,torch.npu.is_available())"
```

上传后再运行。磁盘要能同时容纳 ZIP、解压后的图片、模型、缓存和结果。若同名目录已有旧任务，先核对；同一任务续跑直接进入目录，不重复解包。

```bash
cd /home/ma-user/work/yolanda_ldu
unzip -n main300_npu.zip
cd ldu_main300
python -c "from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor; import PIL, numpy"
```

导入通过就跳过安装。若确实缺包，使用独立环境保留基础镜像的 torch 栈。以下为原仓库 PyTorch 2.7.1 昇腾镜像的备用流程。不要在共享环境里直接升级 torch 或安装通用 requirements.txt。

```bash
python -m venv --system-site-packages ../ldu_env
source ../ldu_env/bin/activate
python -m pip list --format=freeze | grep -Ei '^(torch|torch[-_]npu|torchvision)==' > constraints.txt
cat constraints.txt
python -m pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple --timeout 300 -c constraints.txt -r requirements-ascend.txt
python -c "import torch, torch_npu; from colpali_engine.models import ColQwen2_5; print(torch.npu.is_available())"
```

使用已有 Hugging Face 模型缓存时，直接在 ldu_main300 运行下方两行。若队友提供的是本地完整模型目录，两行均加 --model-dir /实际模型目录。模型 ID 应为 vidore/colqwen2.5-v0.2，确认与队友的版本、批大小相同。默认批量为 2，若需调整从第一篇开始统一设置。清华 PyPI 不提供模型权重。

```bash
python ascend.py --batch-size 2 --limit-docs 1
python ascend.py --batch-size 2
```

首篇完成后，根据耗时和剩余文档页数决定是否继续。每篇生成一个小型缓存，实例停止后从相同目录、环境和参数重跑第二行，自动跳过已完成的文档。会同时编码问题和图片。保留与原仓库一致的每页归一化平均向量和每题逐页 MaxSim 分数，不保留全部 patch 向量，后续新增问题要重新编码。下载 main300_vectors.zip 到 Mac 的 ~/Downloads，核对 Mac 能读取后再按双方约定停止实例。EVS 存储可能继续计费。

## 5　Mac 正式训练和跨数据集迁移

```zsh
python -m ldu_lab train main300
python -m ldu_lab report main300
```

默认在 ~/Downloads 寻找同名返回包。若位置不同，给 train 和 transfer 都加 --vectors 路径。返回包不要自行解压重打包。每次实验记下代码提交、配置、题单和运行日志。后续改动了设置，用 --tag v2 区分，train、transfer、qa、report 都传相同 tag。

拿到队友 A0 和 A1 后，将文件保存在下列本地位置，再运行：

```zsh
python -m ldu_lab transfer main300 --a0 models/mmlongbench/selector/weights.json --a1 models/mmlongbench/selector_a1/weights.json
python -m ldu_lab report main300
```

同一 tag 下先固定迁移权重、超参数和预算，再看本地性能，避免针对目标题单选择源权重。仅拿到 A0 时可省略 --a1；若还要正式对比 A1，建议等齐后一次运行。脚本检查五维特征名称和顺序、向量文件、题单及配置，不替代核对队友训练来源。MMLongBench-Doc 上的训练/测试划分仍需队友处理。

训练流程沿用共享 BM25、特征、反事实构造、损失与迭代选取。按文档打乱轮分 5 折，每题只由未使用该 PDF 标注的选择器预测。文档数量不整除 5 时各折相差至多一篇，题数可不同。BM25 的 IDF 按队友做法用本题单所有未标注页面估计，属于固定检索库设置。迁移时仅加载源权重。a0 为域内反事实，a1 为域内普通监督，x0 和 x1 分别为冻结迁移版本。相同的图片和候选预算更利于解释 A0 与 A1 的差别。

## 6　问答预算和同题对照

先预览，不收费。--limit 是单个方法、给定页数筛选条件下的累计题数上限，从 1 到 500，默认 1。程序打乱 PDF 后轮流取题，多个方法共用同一顺序，避免前若干题都来自少数文档。未加 --paid 不调用服务。

```zsh
python -m ldu_lab qa main300 a0 --limit 1
python -m ldu_lab qa main300 full --max-pages 40 --limit 5
```

| 方法参数 | 问答输入 |
|---|---|
| text | BM25 选页，向模型提供文字 |
| bm25 | 同一 BM25 选页，向模型提供图片 |
| visual | ColQwen 视觉检索 Top-5 图片 |
| a0 / a1 | LongDocURL 五折选页图片 |
| x0 / x1 | 主数据集迁移选页图片 |
| full | 所有页面图片，要求 --max-pages 1~60，仅保留整篇放得下的文档 |

计费前与队友确认模力豆预算。问答使用自己的矩池云 Token，经环境变量 MATPOOL_API_KEY 读取。队友的文件用 OPENAI_API_KEY；为避免误读其他服务的密钥，此处保留独立变量。以下将真实发送一题给矩池云并消耗额度。

```zsh
read -rs 'MATPOOL_API_KEY?粘贴矩池云 Token，回车确认（不回显）: '
echo
export MATPOOL_API_KEY
python -m ldu_lab qa main300 a0 --limit 1 --paid
unset MATPOOL_API_KEY
```

检查答复的 parsed、answer、引用页、tokens_in、tokens_out 以及后台实际消费。再次设置环境变量后可把 1 改为 5、50 或 125，已落盘的题会跳过。建议先做同题 text、visual、a0、a1，预算充足再加 bm25、x0、x1。每种方法各 125 题，4 种最多 500 道次，单份题单上限 500 并不限制跨方法累计消费。系统关闭自动付费重试，中断后同命令续跑；网络超时仍可能发生服务端已扣费但结果未落盘的情况，先查账单。接口返回无法解析时保留记录后暂停，不能把这条视为正确拒答。

全文实验给所有方法传同一个 --max-pages，例如 full、visual、text 均传 --max-pages 40 --limit 20。额度和单次图像限制允许时再加 --paid。不同页数筛选组分别计费，可能重复调用相同题。若没有满足页数上限的文档，保留事实并调整预算，不截取前若干页冒充全文。不能直接比较不同题集的均值。

## 7　结果解读和交付

```zsh
python -m ldu_lab report main300
open runs/ldu_lab/main300/v1/tables
```

- retrieval.csv 为选页总表和分组表。evidence_2 表示至少两页证据。只在有标注证据的可回答题上计算召回率和全部命中率。
- paired.csv 为同题平均差值，按 PDF 整组有放回重采样 2000 次，固定 seed 42，给出 95% 百分位区间。文档数少时仅作探索性分析，区间跨 0 不宣称稳定优势。
- weights.csv 列出每折五个权重、训练样本及翻转率。比较 A0 与 A1 的差异，区分反事实贡献和排序本身的贡献。
- 真实问答后有 qa.csv。observed 是已运行样本，matched 是相同 max-pages 组中已运行方法的共同题目。complete 与 missing 按标注证据是否齐全分层。accuracy 是可回答题平均匹配得分，未必是二值准确率。延迟仅含问答请求。N/A 为没有分母或指标不适用。全可答子集的正确拒答率不可估计，拒答分析以主数据集为主。
- review.csv 在有待复核案例时生成。回查原图、标准答案与证据页面，另存人工标注版，避免刷新报表覆盖。建议至少展示漏选页、证据齐但推理错、证据齐却拒答三类中的真实案例。统计无法解析的条目，按题保存原始记录。
- 归档各组 report.json、manifest.json、逐题记录、CSV、环境、抽样命令、Git 提交和 AI 使用说明。测试是合成数据验证，不是正式实验结果。

数据与平台参考：[LongDocURL 原始文件](https://huggingface.co/datasets/dengchao/LongDocURL/tree/main) · [PDF 包 SHA-256](https://huggingface.co/datasets/dengchao/LongDocURL/blob/main/pdf_files.tar.gz) · [矩池云多模态接口](https://www.matpool.com/supports/doc-API-token-models) · [华为云 Notebook 持久化](https://support.huaweicloud.com/modelarts_faq/modelarts_05_3163.html)。下载公开数据时会先尝试第三方 HF-Mirror，pip 依赖使用清华源。
