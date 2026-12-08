"""Isolated UI fixture server: never claims to run the translation model."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from main import create_app

class FixtureEngine:
    def translate(self,text,source,target):
        return {'translated_text':'UI TEST ONLY: this text checks the copy and feedback controls.','confidence_score':None,'inference_latency_ms':None,'source_tokens':None,'output_tokens':None,'batch_size':1}

if __name__=='__main__':
    import os,uvicorn
    path=Path(os.environ.get('BIKOL_UI_TEST_DB',ROOT/'runtime/ui_fixture.sqlite3'))
    print('UI TEST FIXTURE: no model inference or performance measurement.',flush=True)
    uvicorn.run(create_app(FixtureEngine(),path),host='127.0.0.1',port=8765,log_level='warning')
