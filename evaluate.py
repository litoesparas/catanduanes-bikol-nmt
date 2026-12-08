"""One frozen-test evaluation, plus validation-based API/latency checks."""
import argparse,csv,json,hashlib,platform,sys,time,statistics,importlib.metadata
from pathlib import Path
from ml_runtime import Engine,ROOT,prepare

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    args=argparse.ArgumentParser();args.add_argument('--batch-size',type=int,default=8);args.add_argument('--serve-after',action='store_true');a=args.parse_args()
    results=ROOT/'results';test=read(ROOT/'data/splits/test.csv');val=read(ROOT/'data/splits/val.csv')
    protocol={'source_lang':'bcl_South','target_lang':'eng_Latn','scope':'Primary direction Southern Catanduanes Bikol to English; original four-direction training retained.','test_sha256':digest(ROOT/'data/splits/test.csv'),'adapter_sha256':digest(ROOT/'adapter/adapter_model.safetensors'),'config':json.loads((ROOT/'runtime_config.json').read_text()),'batch_size':a.batch_size,'original_training_reexecuted':False,'code_sha256':{n:digest(ROOT/n) for n in ['evaluate.py','ml_runtime.py','main.py']}}
    if (results/'evaluation_manifest.json').exists():raise SystemExit('Evaluation already completed; refusing to overwrite frozen test evidence.')
    progress=results/'evaluation_protocol.json'
    if progress.exists() and json.loads(progress.read_text())!=protocol:raise SystemExit('Cached test predictions have a different protocol. Do not mix runs.')
    progress.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('Loading original base model and group adapter...',flush=True)
    load_start=time.perf_counter();engine=Engine();loaded=time.perf_counter()-load_start
    reload_output=engine.translate(val[0]['southern'],'bcl_South','eng_Latn')
    reload_report={'status':'PASS','source_split':'validation','source_text':val[0]['southern'],'reference':val[0]['english'],'actual_response':reload_output,'model_load_seconds':loaded,'hardware':platform.processor(),'device':engine.device,'dtype':str(engine.dtype),'language_mapping':'original bcl_Latn -> <unk> ID3 retained','weights_origin':'provided group adapter; no retraining','test_kind':'Fresh Engine loaded base and adapter from disk in evaluation process, then translated a validation sentence.'}
    (results/'model_reload_check.json').write_text(json.dumps(reload_report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Fresh model reload and validation translation passed.',flush=True)
    from sacrebleu.metrics import BLEU,CHRF,TER
    metrics=[BLEU(),CHRF(word_order=2),TER()]
    predictions={};score_rows=[];signatures={}
    for label,baseline in [('baseline',True),('lora',False)]:
        path=results/f'{label}_test_predictions.csv'
        cached=read(path) if path.exists() else []
        by_id={r['source_row']:r for r in cached}
        remaining=[r for r in test if r['source_row'] not in by_id]
        remaining.sort(key=lambda r:len(r['southern']))
        engine.translate_batch([val[0]['southern']],'bcl_South','eng_Latn',baseline=baseline)
        for offset in range(0,len(remaining),a.batch_size):
            batch=remaining[offset:offset+a.batch_size];start=time.perf_counter()
            generated=engine.translate_batch([r['southern'] for r in batch],'bcl_South','eng_Latn',baseline=baseline)
            for row,out in zip(batch,generated):by_id[row['source_row']]={'source_row':row['source_row'],'source_text':row['southern'],'reference':row['english'],'prediction':out['translated_text']}
            ordered=[by_id[r['source_row']] for r in test if r['source_row'] in by_id]
            write(path,ordered)
            print(f'{label}: {len(ordered)}/{len(test)} test sentences; batch {time.perf_counter()-start:.1f}s',flush=True)
        ordered=[by_id[r['source_row']] for r in test];predictions[label]=ordered
        scores=[metric.corpus_score([r['prediction'] for r in ordered],[[r['reference'] for r in ordered]]).score for metric in metrics]
        score_rows.append({'model':label,'test_sentences':len(ordered),'BLEU':scores[0],'chrF++':scores[1],'TER':scores[2]})
        signatures[label]={metric.__class__.__name__:str(metric.get_signature()) for metric in metrics}
    write(results/'evaluation_metrics.csv',score_rows)
    combined=[]
    for base,tuned in zip(predictions['baseline'],predictions['lora']):
        combined.append({'source_row':tuned['source_row'],'source_sentence':tuned['source_text'],'reference':tuned['reference'],'baseline_output':base['prediction'],'system_output':tuned['prediction'],'sentence_chrfpp':CHRF(word_order=2).sentence_score(tuned['prediction'],[tuned['reference']]).score})
    write(results/'test_predictions.csv',combined)
    candidates=[{**r,'error_category':'','note':'','review_status':'needs_review'} for r in sorted(combined,key=lambda x:x['sentence_chrfpp'])[:50]]
    write(results/'error_analysis_for_review.csv',candidates)
    latency=[]
    for label,baseline in [('baseline',True),('lora',False)]:
        for target in [10,25,50]:
            text='Kumusta ka?'
            while len(engine.tokenizer(prepare(text,'bcl_South','eng_Latn'))['input_ids'])<target:text+=' Kumusta ka?'
            engine.translate_batch([text],'bcl_South','eng_Latn',baseline=baseline)
            observations=[engine.translate_batch([text],'bcl_South','eng_Latn',baseline=baseline)[0] for _ in range(3)]
            ms=[x['inference_latency_ms'] for x in observations]
            latency.append({'model':label,'input_tokens':observations[0]['source_tokens'],'runs':3,'mean_latency_ms':statistics.mean(ms),'min_latency_ms':min(ms),'max_latency_ms':max(ms),'within_300ms':statistics.mean(ms)<=300,'input_construction':'Repeated validation-style greeting; timing excludes loading; batch size 1.'})
            print(f'latency {label} {observations[0]["source_tokens"]} tokens: {statistics.mean(ms):.0f}ms',flush=True)
    write(results/'latency.csv',latency)
    from fastapi.testclient import TestClient
    from main import create_app
    app=create_app(engine=engine,database=ROOT/'runtime/feedback.sqlite3')
    request={'source_text':val[0]['southern'],'source_lang':'bcl_South','target_lang':'eng_Latn'}
    with TestClient(app) as client:
        response=client.post('/api/v1/translate',json=request);assert response.status_code==200,response.text
        body=response.json();feedback=client.post('/api/v1/feedback',json={'translation_id':body['translation_id'],'category':'other','comment':'End-to-end feedback logging test; not a confirmed translation error.'});assert feedback.status_code==201
    (results/'api_test_actual.json').write_text(json.dumps({'request':request,'response':body,'feedback_response':feedback.json(),'test_kind':'Real adapter inference through actual API handler; validation sentence.'},indent=2,ensure_ascii=False),encoding='utf-8')
    manifest={**protocol,'metric_signatures':signatures,'hardware':platform.processor(),'device':engine.device,'dtype':str(engine.dtype),'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','peft','sacrebleu','fastapi']},'test_evaluation':'Original frozen test set; cached predictions resume only an identical interrupted protocol. No test-driven hyperparameter selection.','latency_protocol':'1 warmup per bin,3 measured runs,batch1,tokenization+generation+decoding; loading excluded; CPU/GPU synchronization as applicable.','human_error_review':'Candidates supplied; category/notes must be completed from actual outputs.','language_mapping_limitation':'bcl_Latn is unknown token3. Original checkpoint mapping retained, including source tags for both baseline and fine-tuned model.'}
    (results/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Evaluation complete. Measured metrics saved.',flush=True)
    if a.serve_after:
        import uvicorn
        print('Serving loaded model at http://127.0.0.1:8000',flush=True)
        uvicorn.run(app,host='127.0.0.1',port=8000,log_level='warning')
if __name__=='__main__':main()
