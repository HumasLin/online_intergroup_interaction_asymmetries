#!/usr/bin/env Rscript
# One fit per R process. Keep the manuscript's controlled M3/M4 specifications.
# M4 adopts the successful Task B script's profiled likelihood and optimizer limits.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 4L) stop('Usage: Rscript h2_models.R INPUT OUTPUT_CSV M3a|M3b|M4a|M4b CORES')
infile <- args[[1]]; outfile <- args[[2]]; model_id <- args[[3]]; ncores <- as.integer(args[[4]])
stopifnot(model_id %in% c('M3a','M3b','M4a','M4b'), !is.na(ncores), ncores >= 1L)
post <- startsWith(model_id,'M3'); kind <- if(post) 'post' else 'comment'
if(!post && ncores != 1L) stop('M4 must run with exactly one glmmTMB thread')
if(!post) {
  Sys.setenv(OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1', OMP_DYNAMIC='FALSE',
             OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1', ARROW_IO_THREADS='1')
}
suppressPackageStartupMessages({library(arrow); library(dplyr); library(glmmTMB)})
# Arrow CPU pool is independent of the TMB OpenMP setting.
if(!post && 'set_cpu_count' %in% getNamespaceExports('arrow')) arrow::set_cpu_count(1L)
spec <- c('demo_African_American','demo_Hispanic','demo_Other')
focal <- if(endsWith(model_id,'a')) 'demo_minority' else spec
bin01 <- function(x,n) {
  if(is.factor(x)) x <- as.character(x)
  if(is.logical(x)) x <- as.integer(x)
  x <- as.numeric(x); if(any(!is.na(x) & !x %in% c(0,1))) stop(n,' not coded 0/1'); x
}
z <- function(x) {
  x <- as.numeric(x); s <- sd(x,na.rm=TRUE)
  if(!is.finite(s)||s==0) stop('Constant/invalid LIWC feature')
  (x-mean(x,na.rm=TRUE))/s
}
# Inspect schema and select the exact original WC:Emoji block. Predicate pushdown
# avoids materializing posts + comments and unrelated columns in R at once.
ds <- arrow::open_dataset(infile, format='parquet')
nm <- ds$schema$names
first <- match('WC',nm); last <- match('Emoji',nm)
if(is.na(first)||is.na(last)||last<first) stop('Missing WC:Emoji')
liwc <- nm[first:last]
if(length(liwc)!=114L) stop('Expected exactly 114 LIWC features')
expected <- readLines('data/liwc_columns.txt',warn=FALSE)
if(!identical(liwc,expected)) stop('LIWC names/order differ from replication list')
# M3: formula-specific complete cases, with z-scores calculated on all posts.
# M4: keep the shared complete-case sample from the previous controlled grid,
# including all focal indicators, and standardize after complete-case deletion.
keep <- if(post) c('num_init','subreddit',focal,liwc) else c('end','demo_minority',spec,'position','op_demo_minority','subreddit','link_id_index',liwc)
stopifnot(all(keep %in% nm))
cat('Loading',model_id,kind,'with',ncores,'glmmTMB threads\n'); flush.console()
d <- as.data.frame(collect(select(filter(ds, type == !!kind), all_of(keep))))
rm(ds); invisible(gc(full=TRUE))
if(!post) d <- d[complete.cases(d),,drop=FALSE]
for(v in intersect(c('demo_minority',spec),names(d))) d[[v]] <- bin01(d[[v]],v)
if(post) {
  d$num_init <- as.numeric(d$num_init)-1
  if(any(!is.na(d$num_init)&(d$num_init<0|d$num_init!=floor(d$num_init)))) stop('Invalid reply count')
} else {
  d$end <- bin01(d$end,'end'); d$op_demo_minority <- bin01(d$op_demo_minority,'op_demo_minority')
}
# Replace one vector at a time, rather than allocating a second full LIWC block.
for(v in liwc) d[[v]] <- z(d[[v]])
if(post) d <- d[complete.cases(d),,drop=FALSE]
d$subreddit <- factor(d$subreddit)
if(!post) {
  d$thread_global <- interaction(d$subreddit,d$link_id_index,drop=TRUE,lex.order=TRUE)
  d$link_id_index <- NULL
  # Other focal indicators are not used by this model after shared sample selection.
  for(v in setdiff(c('demo_minority',spec),focal)) d[[v]] <- NULL
}
invisible(gc(full=TRUE))
fixed <- c(focal,if(!post) c('position','op_demo_minority'),liwc)
re <- if(post) '(1 | subreddit)' else c(paste0('(1 + ',paste(focal,collapse=' + '),' | subreddit)'),'(1 | thread_global)')
form <- as.formula(paste(if(post) 'num_init' else 'end','~',paste(c(paste0('`',fixed,'`'),re),collapse=' + ')))
# Avoid multithreaded BLAS in addition to TMB's requested threads.
# glmmTMBControl(parallel=integer) works with the attached Task B API.
ctrl <- if(post) glmmTMBControl(optimizer=nlminb, optCtrl=list(iter.max=1e5,eval.max=1e5),parallel=ncores) else glmmTMBControl(optimizer=nlminb, parallel=1L, profile=TRUE,optCtrl=list(iter.max=2000,eval.max=2000))
cat('N:',nrow(d),'subreddits:',nlevels(d$subreddit),'threads:',if(post) NA else nlevels(d$thread_global),'\n'); print(form); flush.console()
m <- glmmTMB(form,data=d,family=if(post) nbinom1(link='log') else binomial(link='logit'),control=ctrl,verbose=FALSE)
# Summarize only; no serialized fit, predictions, residual vectors or diagnose() refits.
C <- summary(m)$coefficients$cond
rows <- list()
add <- function(section,term,estimate=NA_real_,se=NA_real_,statistic=NA_real_,p=NA_real_,ci_lower=NA_real_,ci_upper=NA_real_,ratio=NA_real_,percent_change=NA_real_,group='',term2='',note='') {
  rows[[length(rows)+1L]] <<- data.frame(model=model_id,section=section,group=group,term=term,term2=term2,estimate=estimate,se=se,statistic=statistic,p=p,ci_lower=ci_lower,ci_upper=ci_upper,effect_ratio=ratio,ratio_ci_lower=if(is.na(ratio)) NA_real_ else exp(ci_lower),ratio_ci_upper=if(is.na(ratio)) NA_real_ else exp(ci_upper),percent_change=percent_change,note=note,stringsAsFactors=FALSE)
}
for(i in seq_len(nrow(C))) {
  b <- C[i,'Estimate']; s <- C[i,'Std. Error']; term <- rownames(C)[i]
  add('fixed',term,b,s,C[i,'z value'],C[i,'Pr(>|z|)'],b-qnorm(.975)*s,b+qnorm(.975)*s,exp(b),100*expm1(b),note=if(post) 'IRR; CI on log scale' else 'OR; CI on logit scale')
}
V <- VarCorr(m)$cond
for(g in names(V)) {
  M <- as.matrix(V[[g]]); tt <- colnames(M); R <- attr(V[[g]],'correlation')
  for(i in seq_len(nrow(M))) add('variance',tt[i],M[i,i],group=g)
  if(nrow(M)>1L) for(i in 2:nrow(M)) for(j in seq_len(i-1L)) {
    add('covariance',tt[i],M[i,j],group=g,term2=tt[j])
    add('correlation',tt[i],R[i,j],group=g,term2=tt[j])
  }
}
add('fit','N',nobs(m)); add('fit','subreddits',nlevels(d$subreddit))
if(!post) add('fit','threads',nlevels(d$thread_global))
if(post) add('fit','dispersion_phi',sigma(m),note='NB1 variance = mu*(1+phi)')
add('fit','AIC',AIC(m)); add('fit','BIC',BIC(m)); add('fit','logLik',as.numeric(logLik(m)))
add('diagnostic','convergence',m$fit$convergence,note=if(is.null(m$fit$message)) '' else as.character(m$fit$message))
add('diagnostic','pdHess',as.numeric(isTRUE(m$sdr$pdHess)))
add('specification','formula',note=paste(deparse(form,width.cutoff=500L),collapse=' '))
add('specification','profile',as.numeric(!post))
add('specification','threads',ncores)
result <- do.call(rbind,rows)
if(!isTRUE(m$sdr$pdHess)||m$fit$convergence!=0L) warning(model_id,': inspect convergence and Hessian in summary')
dir.create(dirname(outfile),recursive=TRUE,showWarnings=FALSE)
tmp <- paste0(outfile,'.tmp'); write.csv(result,tmp,row.names=FALSE,na=''); if(!file.rename(tmp,outfile)) stop('Cannot finalize summary')
cat('Saved',outfile,'\n'); print(result[result$section=='fixed' & result$term %in% c('(Intercept)',focal),]); flush.console()
rm(m,d,C,V,rows,result); invisible(gc(full=TRUE))
# Process exit releases any native TMB/Eigen allocations not returned by gc().
