"""LongDocURL lab. Execute from Deep_Learning: python -m ldu_lab --help."""
import argparse
from pathlib import Path
from . import data, bridge, experiment, eval


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    ops = cli.add_subparsers(dest="cmd",required=True)
    def command(title,fn,desc,tag=False):
        sub = ops.add_parser(title,help=desc,description=desc)
        sub.add_argument("name",help="题单名称，例如 p125、main300")
        if tag:
            sub.add_argument("--tag",default="v1", help="实验名称，默认 v1")
        sub.set_defaults(fn=fn)
        return sub
    plan = command("plan",data.plan,"冻结题单，仅读取本地标注")
    g = plan.add_mutually_exclusive_group(required=True)
    g.add_argument("--reuse",action="store_true",help="完整复用已有 subset")
    g.add_argument("--docs",type=int,help="指定 PDF 数，保留全部题，超过 500 题时停止")
    g.add_argument("--questions",type=int,help="指定精确题数，最多 500")
    command("info",data.info,"查看题量、页数估计与任务分布")
    command("prepare",data.prepare,"下载或校验 PDF 包，按需渲染并建索引")
    command("pack",bridge.pack,"为本题单生成 ModelArts 独立任务包")
    command("pilot",experiment.experiment,"文字特征五折试跑",True)
    for action,title in [("train","正式五折训练和检索基线"),("transfer","应用主数据集的冻结权重")]:
        job = command(action,experiment.experiment,title,True)
        job.add_argument("--vectors",type=Path,help="昇腾返回的 zip 文件，默认在 ~/Downloads")
        if action=="transfer":
            job.add_argument("--a0",type=Path,required=True)
            job.add_argument("--a1",type=Path)
    qa = command("qa",eval.qa,"仅预览，添加 --paid 才调用矩池云",True)
    qa.add_argument("method",choices=eval.METHODS)
    qa.add_argument("--limit",type=int,default=1,help="该方法累计最多几题，1~500")
    qa.add_argument("--max-pages",type=int,default=0,help="只做总页数不超过此数的文档。全文组必填且最多 60")
    qa.add_argument("--paid",action="store_true",help="允许向矩池云发送问题、文本或图片并产生费用")
    command("report",eval.report,"导出论文分析用 CSV 表格",True)
    a = cli.parse_args()
    a.fn(a)


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(f"停止，原因为 {exc}")
