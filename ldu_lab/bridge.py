import io
import json
import zipfile
from pathlib import Path
import numpy as np
from .common import CACHE, HOME, fingerprint, get_doc, grouped, need, sha, spec
from .data import ready


def job_for(name,qs):
    return {"name":name,"docs":[spec(get_doc(d),g) for d,g in grouped(qs).items()],
            "wrapper_sha":sha(Path("src/retrieval/visual.py")), "encoder_sha":sha(HOME/"ascend.py")}


def pack(a):
    _,qs,_ = ready(a.name)
    job = job_for(a.name,qs)
    archive = CACHE/(a.name+"_npu.zip")
    tmp = archive.with_suffix(".part")
    prefix = "ldu_"+a.name+"/"
    with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
        z.writestr(prefix+"job.json",json.dumps(job,ensure_ascii=False))
        z.write(HOME/"ascend.py",prefix+"ascend.py")
        z.write("src/retrieval/visual.py",prefix+"visual.py")
        z.write("requirements-ascend.txt",prefix+"requirements-ascend.txt")
        for item in job["docs"]:
            d = item["id"]
            for p in get_doc(d)["pages"]:
                f = Path(p["image"])
                need(sha(f)==p["sha256"],f"图片已改变 {f}")
                z.write(f,prefix+f"images/{d}_{p['page']}.png")
    tmp.replace(archive)
    print("只需上传",archive, f"{archive.stat().st_size/2**30:.2f} GiB")
    print("已包含问题、图片、编码脚本及依赖清单。未包含答案、权重、API 设置。")


def vectors(a,qs):
    file = a.vectors or (Path.home()/"Downloads"/(a.name+"_vectors.zip"))
    need(file.exists(),f"未找到向量返回包 {file}，请指定 --vectors 路径")
    job = job_for(a.name,qs)
    pools, ranks = {}, {}
    with zipfile.ZipFile(file) as z:
        settings = json.loads(z.read("settings.json"))
        need(settings["input"]==fingerprint(job),"返回包与当前题单、页面或编码程序不一致")
        for doc in job["docs"]:
            d = doc["id"]
            n = len(doc["images"])
            with np.load(io.BytesIO(z.read(d+".npz")),allow_pickle=False) as part:
                need(str(part["spec"])==fingerprint(doc) and str(part["settings"])==fingerprint(settings),
                     f"编码设置不一致 {d}")
                mat, scores = part["means"],part["scores"]
            need(mat.ndim==2 and mat.shape[0]==n and scores.shape==(len(doc["questions"]),n)
                 and np.isfinite(mat).all() and np.isfinite(scores).all(), f"向量或分数异常 {d}")
            pools[d] = dict(enumerate(mat,1))
            for (qid,_), row in zip(doc["questions"],scores):
                ranks[qid] = sorted(range(1,n+1),key=lambda i:-row[i-1])
    return pools, ranks, dict(sha256=sha(file),settings=settings)
