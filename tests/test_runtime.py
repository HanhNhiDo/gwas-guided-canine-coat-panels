import pytest
from src.runtime import Run

def test_cache_content_invalidation_and_atomic_failure(tmp_path,monkeypatch):
    monkeypatch.setattr('src.runtime.versions',lambda tool:{'test':'1'})
    c={'runtime':{'output_dir':str(tmp_path/'run'),'plink2':'unused'}}
    input_file=tmp_path/'input';input_file.write_text('first')
    run=Run(c,resume=True);calls=[]
    def action(out):calls.append(1);(out/'result').write_text(input_file.read_text())
    run.stage('gwas_example',action,inputs=[input_file]);run.stage('gwas_example',action,inputs=[input_file]);assert len(calls)==1
    input_file.write_text('changed');run.stage('gwas_example',action,inputs=[input_file]);assert len(calls)==2
    (run.root/'gwas_example/result').write_text('corrupt');run.stage('gwas_example',action,inputs=[input_file]);assert len(calls)==3
    cached=Run(c,mode='cache',resume=True);input_file.write_text('other')
    with pytest.raises(RuntimeError,match='stale cache'):cached.stage('gwas_example',action,inputs=[input_file])
    def fail(out):(out/'incomplete').write_text('x');raise ValueError('interrupted')
    with pytest.raises(ValueError):run.stage('failed',fail)
    assert not (run.root/'failed/checkpoint.json').exists()
    with run.lock():
        with pytest.raises(RuntimeError,match='locked'):
            with run.lock():pass
