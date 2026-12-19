import json

import numpy as np
import pytest
import faiss

from train import index_features
from training.paired_check import compare_pitch


def test_high_index_keeps_real_only_and_detects_source_changes(tmp_path):
    data=tmp_path/"高音增补"/"特征"
    (data/"train").mkdir(parents=True)
    meta,rows=[],[]
    for i,origin in enumerate(["真人歌曲分轨","AI翻唱"]):
        filename=f"clip{i}.npz"
        np.savez(data/"train"/filename,phone=np.full((24,768),i,dtype="f"))
        meta.append({"origin":origin,"sha256":str(i)})
        rows.append({"split":"train","sha256":str(i),"fragments":[{"clip":filename}]})
    (data/"plan.json").write_text(json.dumps(meta),"utf8")
    (data/"audit.json").write_text(json.dumps(rows),"utf8")
    model=tmp_path/"模型"
    index_features(data,model)
    idx=faiss.deserialize_index(np.fromfile(model/"voice.index",dtype="uint8"))
    assert idx.ntotal==12
    np.testing.assert_array_equal(idx.reconstruct_n(0,12),np.zeros((12,768)))
    (data/"plan.json").write_text(json.dumps(meta[::-1]),"utf8")
    with pytest.raises(ValueError):
        index_features(data,model)


def test_c5_by_target_key_counts_dropouts():
    a=np.array([390.,392.,393.,400.,405.])
    b=a*2**(5/12)
    b[1:3]=0
    c5=compare_pitch(a,b,np.ones_like(a),5)["target_c5"]
    assert c5["source_seconds"]==.04
    assert c5["within_50_cents_pct"]==50
    assert c5["longest_undetected_ms"]==20
    assert compare_pitch(a,b,np.ones_like(a),0)["target_c5"]["within_50_cents_pct"] is None


def test_solo_index_refuses_unreviewed_origin(tmp_path):
    folder = tmp_path/"独唱增补"/"特征"
    folder.mkdir(parents=True)
    (folder/"plan.json").write_text(json.dumps([dict(origin="AI翻唱",sha256="test")]),"utf8")
    (folder/"audit.json").write_text(json.dumps([dict(split="train",sha256="test")]),"utf8")
    with pytest.raises(ValueError,match="真人片段"):
        index_features(folder,tmp_path/"模型")
