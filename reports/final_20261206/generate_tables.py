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
lockpath=DATA/'derived_outputs_manifest.json'
if lockpath.exists():
    evidence_lock=json.loads(lockpath.read_text())
    assert evidence_lock['status']=='passed'
    for name,digest in evidence_lock['audits'].items():
        path=DATA/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, 'Audit changed: '+name
        assert json.loads(path.read_text())['status']=='passed', 'Audit did not pass: '+name
    for name,digest in evidence_lock['outputs'].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest, 'Audited output changed: '+name
    for name in ('short_background_tradeoff.pdf','long_background_curves.pdf','mask_support_comparison.pdf','bridge_individual_differences.pdf'):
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
for title,data,n in [('short',short,'Six development case/seed units; two cameras; four future frames'),('long',long,'Two development inputs, seed zero; two cameras; 24 future frames')]:
    table(title+'.tex',n+r'. All errors $\times10^{-3}$; lower is better on the chosen support. $R_0$ is initial-frame error and $\Dself$ is change from generated slot zero.','tab:'+title,'lrrrr',r'Method & $\Dobs$ & $\Gap$ & $R_0$ & $\Dself$',[[labels[m]]+['{:.3f}'.format(1000*float(data[m][k])) for k in ('Dobs','pair_gap','R0','Dself')] for m in methods])
table('quality.tex',r'Secondary appearance checks on the short study. BG denotes masked background; factual scores use replay only. PSNR is mean dB and SSIM is unitless (higher is better).','tab:quality','lrrrr',r' & \multicolumn{2}{c}{BG} & \multicolumn{2}{c}{Factual} \\ Method & PSNR & SSIM & PSNR & SSIM',[[labels[m],'{:.3f}'.format(float(short[m]['bg_psnr_db'])),'{:.4f}'.format(float(short[m]['bg_ssim'])),'{:.3f}'.format(float(short[m]['factual_psnr_db'])),'{:.4f}'.format(float(short[m]['factual_ssim']))] for m in methods])
cost={r['method']:r for r in read('existing_method_costs.csv')}
table('cost.tex',r'Mean measured short-study cost per pair. Native data are reused from an earlier allocation; other rows use the two-camera study. Peak allocated GPU memory is in GiB. Sampling and total pair time are seconds. These descriptive cross-allocation values exclude startup and scheduling.','tab:cost','lrrr','Method & Sampling & Pair total & GPU GiB',[[labels[m]]+['{:.2f}'.format(float(cost[m][k])) for k in ('sampling_seconds','pair_seconds','mean_peak_allocated_GiB')] for m in methods])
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
table('units.tex',r'All six units in the main strict two-camera short study. Differences from independent anchoring, $\times10^{-3}$. Positive values mean higher error.','tab:units','llrrrr',r'Input/start & Seed & $\Delta\Dobs$, Pair-1 & $\Delta\Gap$, Pair-1 & $\Delta\Dobs$, Pair-.25 & $\Delta\Gap$, Pair-.25',rows,False)
unit_table=TABLES/'units.tex'
unit_table.write_text(unit_table.read_text().replace('[t]','[htbp]'))
validation=record('cpu_validation/validation.json')
assert validation['status']=='passed' and validation['sources_unchanged']
validation_text='All '+str(validation['total_tests'])+' CPU tests passed ('+str(validation['suites'][0]['tests'])+' unit and '+str(validation['suites'][1]['tests'])+' integration) against unchanged final experiment/package source.'
bridgefile=DATA/'bridge_method_means.csv'
if bridgefile.exists():
    # Detailed interpretation is separately reviewed after independent verification.
    bridge=read('bridge_method_means.csv')
    contrasts=read('bridge_contrasts.csv')
    indexed_bridge={(r['contrast'],r['method'],r['view_scope'],r['test_generation']):r for r in contrasts}
    selections={
      'BridgeFullDobs':('pairing','M2_full_minus_B_anchor','both_external_equal','user_mask_single_view','Dobs'),
      'BridgeFullGap':('pairing','M2_full_minus_B_anchor','both_external_equal','user_mask_single_view','pair_gap'),
      'BridgeMaskAnchorDobs':('mask_support','B_anchor','both_external_equal','user_mask_single_view','Dobs'),
      'BridgeCameraAnchorDobs':('second_camera','B_anchor','both_external_equal','user_mask_two_view','Dobs'),
      'BridgeMaskAnchorGap':('mask_support','B_anchor','both_external_equal','user_mask_single_view','pair_gap'),
      'BridgeCameraAnchorGap':('second_camera','B_anchor','both_external_equal','user_mask_two_view','pair_gap'),
      'BridgeMaskFullDobs':('mask_support','M2_full','both_external_equal','user_mask_single_view','Dobs'),
      'BridgeCameraFullDobs':('second_camera','M2_full','both_external_equal','user_mask_two_view','Dobs'),
      'BridgeMaskSelectedDobs':('mask_support','B_anchor','selected_camera','user_mask_single_view','Dobs'),
      'BridgeMaskOtherDobs':('mask_support','B_anchor','other_camera','user_mask_single_view','Dobs'),
      'BridgeCameraSelectedDobs':('second_camera','B_anchor','selected_camera','user_mask_two_view','Dobs'),
      'BridgeCameraOtherDobs':('second_camera','B_anchor','other_camera','user_mask_two_view','Dobs')}
    for name,key in selections.items():
        value=float(indexed_bridge[key[:4]][key[4]+'_relative_percent_of_means'])
        macros[name]=abs(value)
        claim(name,value,'bridge_contrasts.csv','Signed relative percent contrast of means; manuscript explicitly describes direction')
    bridge_rows=[]
    scope_labels={'old_mask_single_view':'Small / 1','user_mask_single_view':'User / 1','user_mask_two_view':'User / 2'}
    for row in bridge:
        if row['view_scope']=='both_external_equal':
            bridge_rows.append([scope_labels[row['generation']],labels[row['method']]]+['{:.3f}'.format(1000*float(row[k])) for k in ('Dobs','pair_gap')])
    table('bridge.tex',r'Bridge comparison on identical two-camera user evaluation masks. Generation varies mask support and guided camera count (Mask / views). Each row averages the same six case/seed units. Errors $\times10^{-3}$.','tab:bridge','llrr',r'Mask / views & Method & $\Dobs$ & $\Gap$',bridge_rows)
    verification=record('bridge_independent_verification.json')
    assert verification['status']=='passed' and verification['all_inputs_unchanged']
    assert verification['source_digest']==validation['source_digest_after']
    validation_text+=' The final bridge passed '+str(verification['checks'])+' independent checks, covering all 14 pairs, 84 camera videos, and 24 historical comparison pairs. Native and active-zero controls matched exactly; all 78 scheduled corrections applied without skips.'
    for name in ('short_background_tradeoff.pdf','long_background_curves.pdf','mask_support_comparison.pdf','bridge_individual_differences.pdf'):
        if (HERE/'figures'/name).exists():
            assert evidence_lock and hashlib.sha256((HERE/'figures'/name).read_bytes()).hexdigest()==evidence_lock['outputs'][name], 'Report figure differs from audited output: '+name
    if not (TABLES/'bridge_results.tex').exists():raise RuntimeError('Write the reviewed bridge interpretation before final compilation')
    bridgeabstract=(TABLES/'bridge_abstract.txt').read_text().strip()
else:
    if not args.allow_incomplete:raise RuntimeError('Final bridge results are required')
    bridgeabstract='The final same-camera bridge is awaiting completion.'
    output('bridge_results.tex','The prespecified bridge is running. This draft will be updated only after its native outputs pass independent checks.')
accounting_path=DATA/'final_accounting.json'
if accounting_path.exists():
    account=record('final_accounting.json')
    accounting='Across recorded project GPU allocations, including failed and diagnostic attempts, total allocated time is '+str(account['total_gpu_seconds'])+' seconds ('+'{:.4f}'.format(account['total_gpu_hours'])+' GPU-hours). Conservative reservation accounting totals '+str(account['reserved_gpu_hours'])+' hours; reserved time is not actual GPU use.'
else:
    if not args.allow_incomplete:raise RuntimeError('Final scheduler accounting is required')
    accounting='Final scheduler accounting will be updated after the concluding job terminates.'
output('values.tex','\n'.join('\\newcommand{\\'+key+'}{'+format(value,'.2f')+'}' for key,value in macros.items())+'\n\\newcommand{\\BridgeAbstract}{'+bridgeabstract+'}\n\\newcommand{\\ValidationSummary}{'+validation_text+'}\n\\newcommand{\\AccountingSummary}{'+accounting+'}')
output('evidence.tex',r'''\begin{itemize}
\item Main short study: \texttt{user\_background\_20261130}; three inputs, two seeds, 18 scientific guided pairs and six reused native pairs. Table inputs: \texttt{existing\_main\_results.csv}.
\item Same-camera bridge: \texttt{final\_mask\_bridge\_20261206}; 12 scientific pairs plus two controls. Protocol and output identities are pinned in the experiment record.
\item Long continuations: \texttt{user\_mask\_long\_video\_20261130}; two inputs, seed zero, eight paired rollouts. Table inputs: \texttt{long\_method\_means.csv}.
\item Analysis and audit entrypoints: \texttt{analyze\_evidence.py} and \texttt{verify\_bridge.py} under the dated final-wrapup evidence directory. Both use saved data and require no model inference.
\item CPU suite: complete unit and integration logs plus before/after source hashes under \texttt{cpu\_validation/}.
\item Source/package verifier: \texttt{scripts/package\_final\_submission.py}. Separate manifests distinguish source/report contents from native evidence. Private local configuration, credentials, installed environments, and model weights are excluded.
\end{itemize}''')
with (HERE/'claims.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['claim_id','value','evidence','meaning']);writer.writeheader();writer.writerows(claims)
(HERE/'numeric_provenance.json').write_text(json.dumps({'kind':'generated report table provenance','inputs':inputs,'derived_claims':claims,'incomplete_draft_allowed':args.allow_incomplete},indent=2)+'\n')
print('Generated report tables; '+str(len(inputs))+' audited inputs.')
