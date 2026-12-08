"""Check actual HTTP/model/feedback integration against a running local server."""
import csv,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def call(route,payload):
    request=urllib.request.Request('http://127.0.0.1:8000'+route,
        data=json.dumps(payload).encode('utf-8'),headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(request,timeout=120) as response:
        return response.status,json.load(response)
with (ROOT/'data/splits/val.csv').open(encoding='utf-8',newline='') as f:row=next(csv.DictReader(f))
request={'source_text':row['southern'],'source_lang':'bcl_South','target_lang':'eng_Latn'}
status,body=call('/api/v1/translate',request)
assert status==200 and body['status']=='success' and body['translated_text']
feedback_status,feedback=call('/api/v1/feedback',{'translation_id':body['translation_id'],
    'category':'other','comment':'Real HTTP integration check with actual adapter; functionality report, not a confirmed model error.'})
assert feedback_status==201 and feedback['status']=='success'
result={'request':request,'response':body,'http_status':status,'feedback_response':feedback,
    'feedback_http_status':feedback_status,'test_kind':'Real HTTP request to Uvicorn/FastAPI with actual adapter inference and SQLite feedback; validation sentence.'}
(ROOT/'results/api_http_actual.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=True))
