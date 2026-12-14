#!/usr/bin/env python3
"""Run the current replication pipeline; each stage can also be run separately."""
from pathlib import Path
import argparse, os, subprocess, sys, shlex, tempfile, shutil, csv, math
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT = Path(__file__).resolve().parent
S = ROOT / 'scripts'
STEPS = ('M1a','M1b','M2a','M2b','M3a','M3b','M4a','M4b','Figure1')

def validate_data(path):
    import pyarrow.parquet as pq
    import pandas as pd
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    required = {'type','subreddit','id','parent_id','link_id_index','demo','demo_minority','demo_African_American','demo_Hispanic','demo_Other','op_demo_Other','op_demo_minority','num_init','end','position','WC','Emoji'}
    missing = required-set(names)
    if missing: raise ValueError(f'Missing data columns: {sorted(missing)}')
    if any('asian' in n.lower() for n in names): raise ValueError('Old category names remain in the Parquet schema')
    liwc = names[names.index('WC'):names.index('Emoji')+1]
    if liwc != (ROOT/'data/liwc_columns.txt').read_text().splitlines(): raise ValueError('LIWC schema does not match replication list')
    d = pd.read_parquet(path,columns=['demo','type','subreddit'])
    labels=set(d.demo.dropna().astype(str).unique())
    if 'Other' not in labels or 'White' not in labels or any('asian' in x.lower() for x in labels): raise ValueError(f'Unexpected demo labels: {labels}')
    if not {'post','comment'} <= set(d.type): raise ValueError('Expected both posts and comments')
    print(f'Data verified: {f.metadata.num_rows:,} rows, {len(names)} columns, {d.subreddit.nunique()} subreddits; labels={sorted(labels)}',flush=True)
    return f.metadata.num_rows

def _finite(value):
    try: return math.isfinite(float(value))
    except (ValueError, TypeError): return False


def completed_model(path, mid):
    """Check the final atomic summary, including terms and diagnostic rows.

    A structurally complete but nonconverged fit is retained with a warning;
    repeating the same fit automatically is not a convergence remedy.
    """
    try:
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f, strict=True))
        if not rows or any(r.get('model')!=mid or None in r for r in rows): return False, 'wrong model or malformed CSV'
        fixed=[r for r in rows if r['section']=='fixed']
        if mid.startswith(('M1','M2')):
            terms={'Intercept','labelled_dialect'} if mid.endswith('a') else {'Intercept','labelled_AAE','labelled_Hispanic','labelled_Other'}
            diags={'converged':1}
        else:
            focal=['demo_minority'] if mid.endswith('a') else ['demo_African_American','demo_Hispanic','demo_Other']
            terms=set(['(Intercept)']+focal+(ROOT/'data/liwc_columns.txt').read_text().splitlines())
            diags={'convergence':0,'pdHess':1}
            if mid.startswith('M4'):
                terms.update(['position','op_demo_minority'])
                n=(len(focal)+1)*len(focal)//2
                if any(sum(r['section']==section for r in rows)!=n for section in ('covariance','correlation')): return False, 'missing covariance/correlation rows'
        if len(fixed)!=len(terms) or {r['term'].strip('`') for r in fixed}!=terms or not all(_finite(r['estimate']) for r in fixed): return False, 'missing or invalid fixed effects'
        fit={r['term']:r['estimate'] for r in rows if r['section']=='fit'}
        diag={r['term']:r['estimate'] for r in rows if r['section']=='diagnostic'}
        if not _finite(fit.get('N')) or float(fit['N'])<=0 or not all(_finite(diag.get(k)) for k in diags): return False, 'missing fit or diagnostic rows'
        if not any(r['section']=='specification' and r['term']=='formula' and r.get('note') for r in rows): return False, 'missing formula'
        warnings=[]
        if any(float(diag[k])!=v for k,v in diags.items()): warnings.append('convergence/Hessian warning')
        if not all(_finite(r.get('se')) for r in fixed): warnings.append('nonfinite SE')
        return True, '; '.join(warnings)
    except (OSError, csv.Error, KeyError, TypeError, ValueError): return False, 'missing or unreadable summary'


def completed_figure(out, n_subreddits, nboot):
    """Both files must be complete; do not reuse a smoke-test report in production."""
    try:
        with (out/'Figure1.pdf').open('rb') as f:
            if f.read(5)!=b'%PDF-': return False
            f.seek(0,2); f.seek(max(0,f.tell()-2048));
            if b'%%EOF' not in f.read(): return False
        # The revised figure must include all export formats; otherwise a
        # completed old-style PDF should be regenerated, not silently reused.
        png = out/'Figure1.png'
        svg = out/'Figure1.svg'
        pooled = out/'h3_figure1_pooled_six_quantities.csv'
        if not png.is_file() or png.stat().st_size < 1000: return False
        with png.open('rb') as f:
            if f.read(8) != b'\x89PNG\r\n\x1a\n': return False
        if not svg.is_file() or svg.stat().st_size < 1000: return False
        with svg.open('rb') as f:
            if b'<svg' not in f.read(4096): return False
        with pooled.open(newline='') as f: pooled_rows=list(csv.DictReader(f, strict=True))
        expected_scores={'Q1_AI_to_A','Q2_AI_to_I','Q3_I_to_AI','Q4_A_to_AI','Q5_I_to_A','Q6_A_to_I'}
        if len(pooled_rows)!=6 or {r['quantity'] for r in pooled_rows}!=expected_scores: return False
        if any(int(float(row['k']))!=n_subreddits or int(float(row['n_meta_boot']))!=nboot for row in pooled_rows): return False
        with (out/'H3_report.csv').open(newline='') as f: rows=list(csv.DictReader(f,strict=True))
        scores={'Q1_AI_to_A','Q2_AI_to_I','Q3_I_to_AI','Q4_A_to_AI','Q5_I_to_A','Q6_A_to_I'}
        contrasts={'H3a','H3b','H3c'}
        if len(rows)!=9 or {r['pattern'] for r in rows if r['kind']=='score'}!=scores or {r['pattern'] for r in rows if r['kind']=='contrast'}!=contrasts: return False
        for r in rows:
            if int(float(r['k']))!=n_subreddits or float(r['n_boot'])!=nboot: return False
            if not all(_finite(r[k]) for k in ('estimate','ci_lower','ci_upper')) or float(r['ci_lower'])>float(r['ci_upper']): return False
            if r['kind']=='score' and float(r['n_meta_boot'])!=nboot: return False
            if r['kind']=='contrast' and (not _finite(r['p']) or not 0<=float(r['p'])<=1): return False
        return True
    except (OSError, csv.Error, KeyError, TypeError, ValueError, OverflowError): return False


def run_h3_parallel(command, data, logs, env, workers, summary):
    """Run existing per-subreddit entry point with independent, unchanged seeds."""
    import pandas as pd
    subreddits=sorted(pd.read_parquet(data,columns=['subreddit']).subreddit.dropna().astype(str).unique())
    tasklogs=logs/'h3_subreddits'; tasklogs.mkdir(parents=True,exist_ok=True)
    child_env=env.copy()
    child_env.update(OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',ARROW_IO_THREADS='1')
    def run_one(idx):
        path=tasklogs/f'{idx:03d}.log'
        with path.open('w') as f:
            subprocess.run(command+['--array-index',str(idx)],cwd=ROOT,env=child_env,stdout=f,stderr=subprocess.STDOUT,check=True)
        return idx,path
    print(f'H3: {len(subreddits)} subreddit tasks; up to {workers} concurrent workers.',file=summary,flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run_one,i):i for i in range(len(subreddits))}
        for future in as_completed(futures):
            idx=futures[future]
            try:
                _,path=future.result()
            except Exception as exc:
                for pending in futures: pending.cancel()
                raise RuntimeError(f'H3 subreddit {idx}: {subreddits[idx]} failed; see {tasklogs}/{idx:03d}.log') from exc
            msg=f'[{idx:03d}] {subreddits[idx]} completed; {path}'
            print(msg,file=summary,flush=True)
            print('[h3] '+msg,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data/sociolect_data.parquet')
    ap.add_argument('--ratings-dir',type=Path,default=ROOT/'data')
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--cores',type=int,default=4)
    ap.add_argument('--h2b-cores',type=int,default=1,choices=[1],help='M4 fits are single-threaded to reduce peak memory.')
    ap.add_argument('--h3-workers',type=int,default=1)
    ap.add_argument('--steps',nargs='+',choices=STEPS,default=list(STEPS))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True,help='Reuse validated completed outputs (default). --no-resume requires an empty output folder.')
    a=ap.parse_args(); data=a.data.resolve(); out=a.output.resolve(); ratings=a.ratings_dir.resolve()
    h2b_cores=a.h2b_cores
    if not 1<=h2b_cores<=a.cores or not 1<=a.h3_workers<=a.cores: ap.error('Threads/workers must be between 1 and --cores')
    allocated=os.environ.get('SLURM_CPUS_PER_TASK')
    if allocated and a.cores>int(allocated): ap.error('--cores exceeds allocation')
    if a.smoke and out==ROOT/'results': ap.error('Use a separate smoke output')
    nboot=40 if a.smoke else 5000
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','R_LIBS','R_LIBS_SITE'): env.pop(key,None)
    env.update(PYTHONNOUSERSITE='1', MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OMP_NUM_THREADS=str(a.cores))
    py=sys.executable; rs=shutil.which('Rscript') or 'Rscript'
    def run(cmd,childenv=env):
        print(shlex.join(cmd),flush=True)
        if not a.dry_run: subprocess.run(cmd,cwd=ROOT,env=childenv,check=True)
    if not a.dry_run:
        if out.exists() and any(out.iterdir()) and not a.resume: raise FileExistsError(f'{out} is not empty; use a new directory or --resume for the same configuration')
        if any(s.startswith(('M3','M4')) or s=='Figure1' for s in a.steps): validate_data(data)
        out.mkdir(parents=True,exist_ok=True)
        if a.resume:
            # Remove only known, incomplete atomic-write files from this pipeline.
            for mid in STEPS[:-1]:
                for name in (f'{mid}_summary.tmp',f'{mid}_summary.csv.tmp'):
                    (out/name).unlink(missing_ok=True)
            for name in ('Figure1.pdf.tmp','Figure1.png.tmp','Figure1.svg.tmp',
                         'H3_report.csv.tmp','h3_figure1_pooled_six_quantities.csv.tmp'):
                (out/name).unlink(missing_ok=True)
    for mid in STEPS[:-1]:
        if mid not in a.steps: continue
        path=out/f'{mid}_summary.csv'
        if a.resume and path.is_file():
            done, detail=completed_model(path,mid)
            if done:
                print(f'Skipping {mid}: validated existing summary'+(f' (WARNING: {detail})' if detail else ''),flush=True); continue
            print(f'Refitting {mid}: {detail}',flush=True)
        print(f'\n[{mid}]',flush=True)
        if mid.startswith(('M1','M2')):
            run([py,str(S/'study1_models.py'),'--model',mid,'--data-dir',str(ratings),'--output',str(path)])
        else:
            n=min(8,a.cores) if mid.startswith('M3') else h2b_cores
            e=env.copy(); e.update(OMP_NUM_THREADS=str(n),OMP_THREAD_LIMIT=str(n),OMP_DYNAMIC='FALSE')
            if mid.startswith('M4'): e.update(ARROW_IO_THREADS='1',ARROW_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
            run([rs,'--vanilla',str(S/'h2_models.R'),str(data),str(path),mid,str(n)],e)
        if not a.dry_run:
            done, detail=completed_model(path,mid)
            if not done: raise RuntimeError(f'{mid} did not produce a valid summary: {detail}')
            if detail: print(f'WARNING: {mid}: {detail}',flush=True)
        # Blocking subprocess.run guarantees each fit exits before the next starts.
    skip_h3=False
    if 'Figure1' in a.steps and a.resume and (out/'Figure1.pdf').is_file() and (out/'H3_report.csv').is_file():
        if a.dry_run:
            print('Figure1: existing outputs will be checked for revised PDF, PNG, SVG and report before skipping',flush=True)
        else:
            import pandas as pd
            n_subreddits=pd.read_parquet(data,columns=['subreddit']).subreddit.nunique()
            skip_h3=completed_figure(out,n_subreddits,nboot)
            if skip_h3: print('Skipping Figure1: validated existing figure and report',flush=True)
    if 'Figure1' in a.steps and not skip_h3:
        def h3_commands(work):
            return ([py,str(S/'h3_thread_bootstrap_corrected.py'),'--input',str(data),'--outdir',str(work),'--n-boot',str(nboot)],
                    [py,str(S/'h3_thread_bootstrap_corrected.py'),'--outdir',str(work),'--combine'],
                    [py,str(S/'plot_h3_figure1.py'),'--indir',str(work),'--outdir',str(out),'--prefix','Figure1','--n-meta-boot',str(nboot),'--no-show'])
        print('\n[Figure1]',flush=True)
        if a.dry_run:
            for cmd in h3_commands(out.parent/'<temporary_h3>'): run(cmd)
            print(f'{a.h3_workers} concurrent H3 workers; intermediate data deleted after completion')
        else:
            # Only Figure 1 exports and reports persist. Temporary bootstrap files, including
            # all per-subreddit CSVs and NPZs, are removed on exit.
            with tempfile.TemporaryDirectory(prefix='.h3_work_',dir=out.parent) as tmp:
                work=Path(tmp); commands=h3_commands(work)
                if a.h3_workers>1:
                    logs=work/'logs'; logs.mkdir()
                    try: run_h3_parallel(commands[0],data,logs,env,a.h3_workers,sys.stdout)
                    except Exception:
                        for p in sorted((logs/'h3_subreddits').glob('*.log')):
                            print(f'--- {p.name} (last 30 lines) ---',file=sys.stderr)
                            print('\n'.join(p.read_text(errors='replace').splitlines()[-30:]),file=sys.stderr)
                        raise
                else: run(commands[0])
                import pandas as pd
                expected=set(pd.read_parquet(data,columns=['subreddit']).subreddit.dropna().astype(str).unique())
                for dirname,key,size in [('parts_six','quantity',6),('parts_diff','contrast',3)]:
                    files=list((work/dirname).glob('*.csv'))
                    if not files: raise RuntimeError(f'No {dirname} files')
                    rows=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
                    if set(rows.subreddit.astype(str))!=expected or rows.duplicated(['subreddit',key]).any() or not rows.groupby('subreddit').size().eq(size).all() or not rows.n_boot.eq(nboot).all(): raise RuntimeError(f'Incomplete {dirname} coverage')
                run(commands[1]); run(commands[2])
                if not completed_figure(out,len(expected),nboot): raise RuntimeError("H3 output validation failed")
    print(f'Results: {out}',flush=True)
if __name__=='__main__': main()
