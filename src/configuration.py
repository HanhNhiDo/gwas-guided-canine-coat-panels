"""Typed CLI overrides and schema checks; no scientific default changes."""
import copy
import math
import yaml

ALIASES = {
    'genotypes': 'input.genotype_prefix', 'phenotypes': 'input.phenotype_file',
    'covariates': 'input.covariate_file', 'annotation': 'reference.annotation_file',
    'assembly_report': 'reference.assembly_report', 'output_dir': 'runtime.output_dir',
    'plink2': 'runtime.plink2', 'threads': 'runtime.threads', 'memory_mb': 'runtime.memory_mb',
    'rf_jobs': 'random_forest.n_jobs', 'traits': 'phenotypes.target_traits',
}

def apply_overrides(config, overrides):
    result=copy.deepcopy(config)
    for expression in overrides or []:
        if '=' not in expression:
            raise ValueError('Override must be section.key=YAML_VALUE: '+expression)
        key, raw=expression.split('=',1)
        parts=key.split('.')
        if len(parts)!=2 or parts[0] not in result or not isinstance(result[parts[0]],dict) or parts[1] not in result[parts[0]]:
            raise ValueError('Unknown configuration key: '+key)
        old=result[parts[0]][parts[1]]; value=yaml.safe_load(raw)
        valid=(type(value) is bool if type(old) is bool else
               type(value) is int if type(old) is int else
               type(value) in (int,float) if type(old) is float else
               isinstance(value,type(old)))
        if key=='random_forest.max_depth' and value is None: valid=True
        if not valid: raise ValueError('Wrong value type for '+key)
        if isinstance(value,float) and not math.isfinite(value): raise ValueError('Nonfinite override: '+key)
        result[parts[0]][parts[1]]=value
        if key=='pca.components':
            result.setdefault('gwas',{})['covariates']=['Age']+[f'PC{i}' for i in range(1,value+1)]
    return result

def check_values(c):
    integers={'validation.outer_folds':2,'validation.inner_folds':2,'validation.minimum_outer_class_count':1,
              'pca.components':1,'qc.mac':0,'qc.ld_window_kb':1,'feature_selection.distance_kb':1,
              'random_forest.n_estimators':1,'runtime.threads':1,'runtime.memory_mb':640,
              'controls.number_of_seeds':1,'bootstrap.replicates':1}
    for key,minimum in integers.items():
        section,name=key.split('.')
        if name not in c[section]: continue
        value=c[section][name]
        if type(value) is not int or value<minimum: raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ['random_forest.random_state']:
        section,name=key.split('.'); value=c[section][name]
        if type(value) is not int or not 0<=value<2**32: raise ValueError(key+' must be an integer in [0, 2**32)')
    jobs=c['random_forest']['n_jobs']
    if type(jobs) is not int or jobs==0: raise ValueError('random_forest.n_jobs must be a nonzero integer')
    depth=c['random_forest']['max_depth']
    if depth is not None and (type(depth) is not int or depth<1): raise ValueError('max_depth must be null or a positive integer')
    if type(c['pca']['approximate']) is not bool or type(c['runtime']['resume']) is not bool: raise ValueError('approximate/resume must be booleans')
    for section,name in [('qc','ld_r2'),('validation','kinship_threshold')]:
        value=c[section][name]
        if type(value) not in (int,float) or not 0<value<1: raise ValueError(section+'.'+name+' must be between 0 and 1')
    for section,name in [('runtime','min_free_gb'),('feature_selection','macro_auc_tolerance'),('feature_selection','per_trait_auc_tolerance')]:
        value=c[section][name]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0: raise ValueError(section+'.'+name+' must be finite and nonnegative')
    grid=c['feature_selection']['k_grid']
    if not grid or any(type(k) is not int for k in grid): raise ValueError('K grid must contain integers')
    traits=c['phenotypes']['target_traits']
    if not isinstance(traits,list) or len(traits)<2 or any(not isinstance(t,str) or not t for t in traits) or len(set(traits))!=len(traits):
        raise ValueError('target_traits must contain unique names for at least two binary traits')
