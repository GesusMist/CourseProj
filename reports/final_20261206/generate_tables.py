"""Generate report numbers from independently audited CSVs (standard library only)."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'docs/environment/final_wrapup_20261206'
TABLES=HERE/'tables'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--allow-incomplete',action='store_true')
args=parser.parse_args()
inputs={}
claims=[]
lockpath=HERE/'evidence_selection.json'
if lockpath.exists():
    evidence_lock=json.loads(lockpath.read_text())
    assert evidence_lock['status']=='passed'
    for name,digest in evidence_lock['audits'].items():
        path=DATA/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, 'Audit changed: '+name
        assert json.loads(path.read_text())['status']=='passed', 'Audit did not pass: '+name
    for name,digest in evidence_lock['outputs'].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest, 'Audited output changed: '+name
    for name in ('short_background_tradeoff.pdf','long_background_curves.pdf'):
        assert name in evidence_lock['outputs'], 'Required audited figure missing: '+name
        shutil.copyfile(str(DATA/name),str(HERE/'figures'/name))
    inputs[str(lockpath.relative_to(ROOT))]=hashlib.sha256(lockpath.read_bytes()).hexdigest()
else:
    if not args.allow_incomplete:raise RuntimeError('Independent output hash manifest required')
    evidence_lock=None
def pin(path):
    inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):
    path=DATA/name;pin(path)
    with path.open(newline='') as f:return list(csv.DictReader(f))
def record(name):
    path=DATA/name;pin(path);return json.loads(path.read_text())
def output(name,txt):
    (TABLES/name).write_text(txt+'\n')
def delta(value,ref):return 100*(float(value)/float(ref)-1)
def claim(key,value,source,meaning):
    claims.append(dict(claim_id=key,value=value,evidence=source,meaning=meaning))
def table(name,caption,label,cols,header,rows,wide=False):
    env='table*' if wide else 'table'
    txt='\\begin{'+env+'}[t]\n\\centering\n\\small\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\begin{tabular}{'+cols+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{'+env+'}'
    output(name,txt)
existing_audit=record('existing_analysis_verification.json')
assert existing_audit['status']=='passed' and existing_audit['inputs_unchanged']
short={r['method']:r for r in read('existing_main_results.csv')}
long={r['method']:r for r in read('long_method_means.csv') if r['interval']=='all_twenty_four_future' and r['view_scope']=='both_external_equal'}
methods=['M0','B_anchor','M2_full','M2_quarter']
labels={'M0':'Native M0','B_anchor':r'\Anchor','M2_full':r'\Full','M2_quarter':r'\Quarter'}
macros={
 'ShortFullDobs':delta(short['M2_full']['Dobs'],short['B_anchor']['Dobs']),
 'ShortFullGap':delta(short['M2_full']['pair_gap'],short['B_anchor']['pair_gap']),
 'ShortQuarterDobs':delta(short['M2_quarter']['Dobs'],short['B_anchor']['Dobs']),
 'ShortQuarterGap':delta(short['M2_quarter']['pair_gap'],short['B_anchor']['pair_gap']),
 'AnchorVsNativeDobsReduction':-delta(short['B_anchor']['Dobs'],short['M0']['Dobs']),
 'LongFullDobs':delta(long['M2_full']['Dobs'],long['B_anchor']['Dobs']),
 'LongFullGapReduction':-delta(long['M2_full']['pair_gap'],long['B_anchor']['pair_gap']),
 'LongQuarterDobs':delta(long['M2_quarter']['Dobs'],long['B_anchor']['Dobs']),
 'LongQuarterGapReduction':-delta(long['M2_quarter']['pair_gap'],long['B_anchor']['pair_gap'])}
for key,value in macros.items():claim(key,value,'long_method_means.csv' if key.startswith('Long') else 'existing_main_results.csv','Relative percent contrast of cohort means; sign described in manuscript')
for title,data,description in [('short',short,'Background metrics for short predictions'),('long',long,'Background metrics for longer video continuations')]:
    table(title+'.tex',description+r': observed-background error ($\Dobs$), branch disagreement ($\Gap$), initial-frame error ($R_0$), and change from the generated initial frame ($\Dself$). Values are RGB L1 distances in units of $10^{-3}$.','tab:'+title,'lrrrr',r'Method & $\Dobs$ & $\Gap$ & $R_0$ & $\Dself$',[[labels[m]]+['{:.3f}'.format(1000*float(data[m][k])) for k in ('Dobs','pair_gap','R0','Dself')] for m in methods])
table('quality.tex',r'Background (BG) similarity to the observed initial image and factual replay similarity to recorded future frames. PSNR is mean dB; SSIM is unitless. Higher values indicate greater similarity to the reference images.','tab:quality','lrrrr',r' & \multicolumn{2}{c}{BG} & \multicolumn{2}{c}{Factual} \\ Method & PSNR & SSIM & PSNR & SSIM',[[labels[m],'{:.3f}'.format(float(short[m]['bg_psnr_db'])),'{:.4f}'.format(float(short[m]['bg_ssim'])),'{:.3f}'.format(float(short[m]['factual_psnr_db'])),'{:.4f}'.format(float(short[m]['factual_ssim']))] for m in methods])
cost={r['method']:r for r in read('existing_method_costs.csv')}
table('cost.tex',r'Mean sampling time, total execution time, and peak allocated GPU memory per action pair. Times are in seconds; memory is in GiB.','tab:cost','lrrr','Method & Sampling & Pair total & GPU GiB',[[labels[m]]+['{:.2f}'.format(float(cost[m][k])) for k in ('sampling_seconds','pair_seconds','mean_peak_allocated_GiB')] for m in methods])
unit=read('existing_case_seed_deltas.csv')
indexed={(r['case_id'],r['seed'],r['method']):r for r in unit}
rows=[]
for case in ('official_899_start8','official_1799_start23','official_18599_start14'):
    for seed in ('0','1'):
        row=[case.replace('official_','').replace('_start','/'),seed]
        for method in ('M2_full','M2_quarter'):
            r=indexed[(case,seed,method)]
            row += ['{:+.4f}'.format(1000*float(r[k])) for k in ('Dobs_minus_anchor','pair_gap_minus_anchor')]
        rows.append(row)
assert all(float(r['Dobs_minus_anchor'])>0 for r in unit if r['method'] in ('M2_full','M2_quarter'))
table('units.tex',r'Changes in background error and branch disagreement for full and quarter pairing relative to anchoring, shown by input and seed. Entries are pairing minus anchoring in units of $10^{-3}$; positive values indicate greater error or disagreement.','tab:units','llrrrr',r'Input/start & Seed & $\Delta\Dobs$, Pair-1 & $\Delta\Gap$, Pair-1 & $\Delta\Dobs$, Pair-.25 & $\Delta\Gap$, Pair-.25',rows,False)
unit_table=TABLES/'units.tex'
unit_table.write_text(unit_table.read_text().replace('[t]','[htbp]'))
validation=record('cpu_validation/validation.json')
assert validation['status']=='passed' and validation['sources_unchanged']
validation_text='All '+str(validation['total_tests'])+' CPU tests passed ('+str(validation['suites'][0]['tests'])+' unit and '+str(validation['suites'][1]['tests'])+' integration) against unchanged final experiment/package source.'
output('values.tex','\n'.join('\\newcommand{\\'+key+'}{'+format(value,'.2f')+'}' for key,value in macros.items())+'\n\\newcommand{\\ValidationSummary}{'+validation_text+'}')
output('evidence.tex',r'''\begin{itemize}
\item Main short study: \texttt{user\_background\_20261130}; three inputs, two seeds, 18 scientific guided pairs and six reused native pairs. Table inputs: \texttt{existing\_main\_results.csv}.
\item Long continuations: \texttt{user\_mask\_long\_video\_20261130}; two inputs, seed zero, eight paired rollouts. Table inputs: \texttt{long\_method\_means.csv}.
\item CPU analysis: \texttt{analyze\_evidence.py} under the dated final-wrapup evidence directory recomputes the short-study summary and long-rollout metrics from saved data. The report build checks its selected input hashes before generating tables.
\item CPU suite: complete unit and integration logs plus before/after source hashes under \texttt{cpu\_validation/}.
\item Source/package verifier: \texttt{scripts/package\_final\_submission.py}. Separate manifests distinguish source/report contents from native evidence. Private local configuration, credentials, installed environments, and model weights are excluded.
\end{itemize}''')
with (HERE/'claims.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['claim_id','value','evidence','meaning']);writer.writeheader();writer.writerows(claims)
(HERE/'numeric_provenance.json').write_text(json.dumps({'kind':'generated report table provenance','inputs':inputs,'derived_claims':claims,'incomplete_draft_allowed':args.allow_incomplete},indent=2)+'\n')
print('Generated report tables; '+str(len(inputs))+' audited inputs.')
