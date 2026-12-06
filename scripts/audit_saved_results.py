"""Check numerical consistency of existing outputs; never execute project models."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/validation'


def rows(path):
    with (ROOT / path).open(newline='') as f:
        return list(csv.DictReader(f))


def metrics(data, pred='Q50_pred_us'):
    y = [float(r['y_exec_us']) for r in data]
    p = [float(r[pred]) for r in data]
    err = [b-a for a,b in zip(y,p)]
    return {'mae':st.mean(abs(e) for e in err), 'rmse':math.sqrt(st.mean(e*e for e in err)),
            'bias':st.mean(err), 'mape':st.mean(abs(e)/a*100 for e,a in zip(err,y))}


def close(actual, expected, label, tol=1e-2):
    if not math.isclose(actual, float(expected), abs_tol=tol, rel_tol=1e-8):
        raise AssertionError(f'{label}: {actual} != {expected}')


def main():
    facts = {'revision_date':'2026-12-06', 'scope':'Saved-result audit only; no training, inference, calibration fitting or scheduling rerun.'}
    global_table = {r['eval_split']:r for r in rows('results/phase2/ood/test_id_vs_test_ood_global_metrics.csv')}
    facts['predictive'] = {}
    for split in ['test_id','test_ood']:
        data = rows(f'results/phase2/calibration/calibrated_{split}.csv')
        assert len(data)==2100 and len({r['graph_id'] for r in data})==50
        assert len({r['sample_id'] for r in data})==2100
        values = metrics(data)
        for key,val in values.items():close(val,global_table[split][key],f'{split} {key}')
        coverage={};pinball={}
        for q in [50,90,95,99]:
            err=[float(r['y_exec_us'])-float(r[f'Q{q}_pred_us']) for r in data]
            coverage[str(q)]=st.mean(e<=0 for e in err)
            pinball[str(q)]=st.mean(max(q/100*e,(q/100-1)*e) for e in err)
            close(coverage[str(q)],global_table[split][f'coverage_Q{q}'],f'{split} Q{q} coverage')
            close(pinball[str(q)],global_table[split][f'pinball_Q{q}'],f'{split} Q{q} loss')
        assert all(all(float(r[f'Q{a}_pred_us'])<=float(r[f'Q{b}_pred_us']) for a,b in [(50,90),(90,95),(95,99)]) for r in data)
        mean_pinball=st.mean(pinball.values());close(mean_pinball,global_table[split]['mean_pinball'],split+' mean pinball')
        calibrated = st.mean(float(r['y_exec_us'])<=float(r['C_e_us']) for r in data)
        facts['predictive'][split] = dict(values,coverage=coverage,pinball=pinball,mean_pinball=mean_pinball,calibrated_coverage=calibrated)
        covrows=[r for r in rows('results/phase2/calibration/coverage_by_criticality.csv') if r['eval_split']==split]
        for summary in covrows:
            sub=[r for r in data if summary['criticality']=='ALL' or r['criticality']==summary['criticality']]
            close(st.mean(float(r['y_exec_us'])<=float(r['C_e_us']) for r in sub), summary['calibrated_coverage'],split+' group coverage')
    base=rows('results/phase2/baselines/model_comparison.csv')
    for filename,summary in zip(['mlp','gnn_mean','gnn_mean_no_zt'],base[:3]):
        values=metrics(rows(f'results/phase2/baselines/{filename}_predictions_test_id.csv'),'pred_us')
        for k,v in values.items():close(v,summary[k],filename+' '+k)
    jobs=rows('results/phase2/scheduling/realtime_metrics.csv')
    for summary in rows('results/phase2/scheduling/scheduling_summary.csv'):
        sub=[r for r in jobs if r['scheduler']==summary['scheduler'] and r['cost_estimator']==summary['cost_estimator']]
        assert len(sub)==50
        close(st.mean(float(r['R_end_us'])>float(r['deadline_us']) for r in sub),summary['DMR'],'predicted DMR')
        close(st.mean(max(0,float(r['R_end_us'])-float(r['deadline_us'])) for r in sub),summary['mean_tardiness_us'],'predicted tardiness')
    for summary in rows('results/phase2/drift/static_vs_sliding_window_calibration.csv'):
        data=rows(f'results/phase2/drift/sliding_window_{summary["criticality"]}.csv')
        close(st.mean(float(r['y_exec_us'])<=float(r['sliding_C_e_us']) for r in data),summary['sliding_window_coverage'],'adaptive coverage')
        close(st.mean(float(r['sliding_C_e_us']) for r in data),summary['sliding_window_mean_budget_us'],'adaptive budget')
    hist=rows('results/phase1/history/training_history.csv')
    best=min(hist,key=lambda r:float(r['validation_loss']))
    facts['training']={'epochs':len(hist),'best_epoch':int(best['epoch']),'best_validation_pinball':float(best['validation_loss'])}
    timings=rows('results/phase2/ood/inference_time_vs_graph_size.csv')
    facts['timings']={s:{'mean_ms':st.mean(float(r['inference_time_ms']) for r in timings if r['split']==s),
                         'median_ms':st.median(float(r['inference_time_ms']) for r in timings if r['split']==s),
                         'max_ms':max(float(r['inference_time_ms']) for r in timings if r['split']==s)} for s in ['test_id','test_ood']}
    all_files=[p for folder in ['results','models','src','notebooks'] for p in (ROOT/folder).rglob('*')
               if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(all_files)}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (OUT/'verified_metrics.json').write_text(json.dumps(facts,indent=2)+'\n')
    (OUT/'checks.json').write_text(json.dumps({'status':'PASS','checks':[
        'ID and OOD row counts, graph counts and unique sample identifiers',
        'MAE, RMSE, bias, MAPE and pinball losses recalculated from saved predictions',
        'Raw quantile coverage, group calibrated coverage and zero crossings',
        'Baseline metrics agree with their saved point predictions',
        'Predicted scheduling summaries agree with saved per-DAG planning results',
        'Adaptive coverage and budgets agree with saved sequential predictions',
        'Best epoch obtained from the saved training history'],
        'not_verified':['No model or simulator was executed','No independent hardware validation','No statistical significance or finite-sample guarantee established']},indent=2)+'\n')
    print('PASS: saved numerical outputs agree with the reported summary tables.')


if __name__=='__main__':main()
