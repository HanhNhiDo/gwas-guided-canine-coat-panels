"""Simple atomic stage checkpoints; content hashes and exclusive run lock."""
from pathlib import Path
import json, hashlib, os, sys, subprocess, shutil, importlib.metadata, contextlib

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2,allow_nan=False,default=str)+'\n'); tmp.replace(path)

def versions(plink):
    v={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','scipy','pyyaml','matplotlib']}
    try: v['shap']=importlib.metadata.version('shap')
    except importlib.metadata.PackageNotFoundError: v['shap']='not installed (optional)'
    r=subprocess.run([plink,'--version'],capture_output=True,text=True,check=True)
    v['plink2']=r.stdout.strip(); v['python']=sys.version
    v['king']='PLINK2 built-in KING-robust (--make-king-table)'
    return v

class StageComplete(Exception):
    """Successful requested stop after an atomic checkpoint."""

class Run:
    def __init__(self,config,mode='full',resume=False,until=None):
        self.c=config; self.root=Path(config['runtime']['output_dir']).resolve(); self.root.mkdir(parents=True,exist_ok=True)
        self.until=until
        self.mode=mode; self.resume=resume; self.plink=config['runtime']['plink2']; self.versions=versions(self.plink)
        source=Path(__file__).parent
        self.code={x.name:digest(x) for x in sorted(source.glob('*.py'))}
        self.manifests={}
    @contextlib.contextmanager
    def lock(self):
        path=self.root/'.run.lock'
        try: fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError: raise RuntimeError('Run locked. Verify no process is active before removing .run.lock after a crash.')
        os.write(fd,str(os.getpid()).encode()); os.close(fd)
        try: yield
        finally: path.unlink()
    def stage(self,name,action,dependencies=(),inputs=()):
        if not name or Path(name).name!=name or name in ('.','..'):
            raise ValueError('Stage name must be a single directory name')
        for candidate in [self.root/name,self.root/(name+'.partial')]:
            if candidate.resolve().parent!=self.root:
                raise ValueError('Stage path escapes output directory')
        identity={'config':self.c,'software':self.versions,'code':self.code,'dependencies':{n:self.manifests[n] for n in dependencies},'inputs':{str(p):digest(p) for p in inputs}}
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        dest=self.root/name; manifest=dest/'checkpoint.json'
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            if saved['key']==key and all((dest/f).is_file() and digest(dest/f)==h for f,h in saved['outputs'].items()):
                if (self.resume or self.mode!='full') and not (self.mode=='figures' and name=='figures'):
                    print('SKIP validated '+name,flush=True); self.manifests[name]=key
                    if self.until==name: raise StageComplete(name)
                    return dest
            elif self.mode!='full': raise RuntimeError('Missing or stale cache: '+name)
            elif not self.resume: raise RuntimeError('Existing run: use --resume or choose a fresh output directory')
        if self.mode=='cache' and name.startswith(('qc','relatedness','splits','pca','gwas','inner','outer','controls')):
            raise RuntimeError('Required validated computational cache missing: '+name)
        if self.mode=='figures' and name!='figures': raise RuntimeError('Required validated cache missing: '+name)
        temp=self.root/(name+'.partial')
        if temp.exists(): shutil.rmtree(temp)
        temp.mkdir(parents=True,exist_ok=True)
        print('RUN '+name,flush=True)
        action(temp)
        outputs={str(f.relative_to(temp)):digest(f) for f in temp.rglob('*') if f.is_file() and f.name!='checkpoint.json'}
        if not outputs: raise RuntimeError('Stage wrote no outputs: '+name)
        write_json(temp/'checkpoint.json',dict(key=key,outputs=outputs,identity=identity))
        # Only replace our own stage after successful completion. Interrupted partial outputs are never a valid cache.
        if dest.exists(): shutil.rmtree(dest)
        temp.replace(dest); self.manifests[name]=key
        if self.until==name: raise StageComplete(name)
        return dest
    def command(self,args,out):
        args=[str(a) for a in args]
        out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
        command=[self.plink,'--dog','--threads',str(self.c['runtime']['threads']),'--memory',str(self.c['runtime']['memory_mb']),'--seed',str(self.c['random_forest']['random_state'])]+args+['--out',str(out)]
        with out.with_suffix(out.suffix+'.console.log').open('w') as f:
            result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        write_json(out.with_suffix(out.suffix+'.command.json'),command)
        if result.returncode: raise RuntimeError('PLINK failed: '+str(out)+'.console.log')
