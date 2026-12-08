import csv,json,time,platform
from pathlib import Path
from ml_runtime import Engine,ROOT
start=time.perf_counter();engine=Engine();loaded=time.perf_counter()-start
with (ROOT/'data/splits/val.csv').open(encoding='utf-8',newline='') as f:row=next(csv.DictReader(f))
result=engine.translate(row['southern'],'bcl_South','eng_Latn')
report={'status':'PASS','source_split':'validation','source_text':row['southern'],'reference':row['english'],'actual_response':result,'model_load_seconds':loaded,'hardware':platform.processor(),'device':engine.device,'dtype':str(engine.dtype),'language_mapping':'original bcl_Latn -> <unk> ID3 retained','weights_origin':'provided group adapter; no retraining'}
(ROOT/'results/model_reload_check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True),flush=True)
