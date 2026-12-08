"""Isolated interface tests use an explicit test double, never project results."""
from fastapi.testclient import TestClient
from main import create_app

class TestEngine:
    def translate(self,text,source,target):return {'translated_text':'TEST DOUBLE ONLY','confidence_score':0.5,'source_tokens':5,'output_tokens':3,'inference_latency_ms':1,'batch_size':1}

def test_request_and_feedback(tmp_path):
    with TestClient(create_app(TestEngine(),tmp_path/'test.sqlite3')) as client:
        assert client.get('/').status_code==200
        assert client.post('/api/v1/translate',json={'source_text':' ','source_lang':'bcl_South','target_lang':'eng_Latn'}).status_code==422
        assert client.post('/api/v1/translate',json={'source_text':'x','source_lang':'bcl_South','target_lang':'bcl_North'}).status_code==422
        r=client.post('/api/v1/translate',json={'source_text':'Kumusta ka?','source_lang':'bcl_South','target_lang':'eng_Latn'})
        assert r.status_code==200
        j=r.json();assert j['translated_text']=='TEST DOUBLE ONLY'
        assert client.post('/api/v1/feedback',json={'translation_id':j['translation_id'],'category':'word_order'}).status_code==201
        assert client.post('/api/v1/feedback',json={'translation_id':'missing','category':'meaning'}).status_code==404

def test_home_has_required_controls(tmp_path):
    with TestClient(create_app(TestEngine(),tmp_path/'test.sqlite3')) as client:
        text=client.get('/').text
        for identifier in ['source','target','input','output','copy','report']:assert f'id="{identifier}"' in text
