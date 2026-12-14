#!/usr/bin/env python3
"""One original Study 1 mixed model per process, with one summary CSV."""
import argparse, gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, norm
from statsmodels.formula.api import mixedlm

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True,choices=['M1a','M1b','M2a','M2b']); p.add_argument('--data-dir',type=Path,default=Path('data')); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    source='H1_rating_results.csv' if a.model.startswith('M1') else 'H4_rating_results.csv'
    focal=['labelled_dialect'] if a.model.endswith('a') else ['labelled_AAE','labelled_Other','labelled_Hispanic']
    d=pd.read_csv(a.data_dir/source)[focal+['post','rater','rating']]
    formula='rating ~ '+' + '.join(focal)
    mod=mixedlm(formula,d,groups=d['rater'],re_formula='~1',vc_formula={'post':'0+C(post)'})
    fit=mod.fit()
    var_rater=float(fit.cov_re.iloc[0,0]); var_post=float(fit.vcomp[0]); var_resid=float(fit.scale)
    # Preserve original Study 1 reported d denominators (binary vs specific).
    denom=np.sqrt(var_resid+var_post+(0 if a.model.endswith('a') else var_rater))
    rows=[]
    def add(section,term,estimate=np.nan,**kw): rows.append(dict(model=a.model,section=section,term=term,estimate=estimate,**kw))
    for term,b in fit.fe_params.items():
        se=float(fit.bse_fe[term]); stat=b/se
        add('fixed',term,b,se=se,statistic=stat,p=2*t.sf(abs(stat),fit.df_resid),p_wald_z=2*norm.sf(abs(stat)),ci_lower=b-norm.ppf(.975)*se,ci_upper=b+norm.ppf(.975)*se,cohens_d=b/denom if term in focal else np.nan,note='p uses original t approximation; CI uses Wald normal; d uses original denominator')
    add('variance','intercept',var_rater,group='rater'); add('variance','intercept',var_post,group='post (within rater)'); add('variance','residual',var_resid)
    add('fit','N',fit.nobs); add('fit','raters',d.rater.nunique()); add('fit','messages',d.post.nunique()); add('fit','logLik',fit.llf); add('diagnostic','converged',int(fit.converged)); add('specification','formula',note=formula+'; rater intercept and post variance component; REML')
    a.output.parent.mkdir(parents=True,exist_ok=True); tmp=a.output.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(a.output)
    print(fit.summary(),flush=True); print('Saved',a.output,flush=True)
    del fit,mod,d; gc.collect()
if __name__=='__main__': main()
