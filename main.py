"""Translation API and local feedback logging. Start: uvicorn main:app."""
from pathlib import Path
from datetime import datetime,timezone
from contextlib import asynccontextmanager
from threading import Lock
from uuid import uuid4
import sqlite3,logging
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,field_validator
from ml_runtime import LANGS,DIRECTIONS

ROOT=Path(__file__).resolve().parent
class Request(BaseModel):
    source_text:str=Field(min_length=1,max_length=4000)
    source_lang:str
    target_lang:str
    @field_validator('source_text')
    @classmethod
    def nonempty(cls,v):
        if not v.strip():raise ValueError('Enter a sentence to translate.')
        return v.strip()
class Feedback(BaseModel):
    translation_id:str=Field(min_length=1,max_length=36)
    category:str=Field(default='meaning',max_length=40)
    comment:str=Field(default='',max_length=2000)
    suggested_translation:str=Field(default='',max_length=4000)

def create_app(engine=None,database=None):
    db=Path(database or ROOT/'runtime/feedback.sqlite3');lock=Lock()
    def connect():
        connection=sqlite3.connect(db,timeout=15);connection.execute('PRAGMA foreign_keys=ON');return connection
    @asynccontextmanager
    async def lifespan(app):
        db.parent.mkdir(parents=True,exist_ok=True)
        with connect() as c:
            c.executescript('CREATE TABLE IF NOT EXISTS translations(id TEXT PRIMARY KEY,source_text TEXT,output TEXT,source_lang TEXT,target_lang TEXT,timestamp TEXT);CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY,translation_id TEXT REFERENCES translations(id),category TEXT,comment TEXT,suggested_translation TEXT,timestamp TEXT);')
        yield
    api=FastAPI(title='Catanduanes Bikol Translator',lifespan=lifespan)
    api.state.engine=engine
    @api.get('/')
    def home():return FileResponse(ROOT/'static/index.html')
    @api.get('/api/v1/health')
    def health():return {'status':'ok','model_loaded':api.state.engine is not None,'languages':LANGS,'directions':DIRECTIONS}
    @api.post('/api/v1/translate')
    def translate(request:Request):
        if (request.source_lang,request.target_lang) not in DIRECTIONS:raise HTTPException(422,'Choose English and one Bikol dialect.')
        with lock:
            if api.state.engine is None:
                try:
                    from ml_runtime import Engine
                    api.state.engine=Engine()
                except Exception as e:
                    logging.exception('Model loading failed')
                    raise HTTPException(503,'The model could not load. Check the server log and required model files.') from e
            try:result=api.state.engine.translate(request.source_text,request.source_lang,request.target_lang)
            except ValueError as e:raise HTTPException(422,str(e)) from e
            except Exception as e:
                logging.exception('Inference failed');raise HTTPException(503,'Translation failed. See the server log.') from e
        identifier=str(uuid4())
        with connect() as c:c.execute('INSERT INTO translations VALUES(?,?,?,?,?,?)',(identifier,request.source_text,result['translated_text'],request.source_lang,request.target_lang,datetime.now(timezone.utc).isoformat()))
        return {'status':'success','translation_id':identifier,**result,'confidence_description':'Mean generated-token probability; not probability of correct translation.'}
    @api.post('/api/v1/feedback',status_code=201)
    def feedback(request:Feedback):
        if request.category not in ['untranslated_tokens','morphology','word_order','meaning','other']:raise HTTPException(422,'Unknown error category.')
        with connect() as c:
            if not c.execute('SELECT id FROM translations WHERE id=?',(request.translation_id,)).fetchone():raise HTTPException(404,'Translate the sentence first.')
            row=c.execute('INSERT INTO feedback(translation_id,category,comment,suggested_translation,timestamp) VALUES(?,?,?,?,?)',(request.translation_id,request.category,request.comment,request.suggested_translation,datetime.now(timezone.utc).isoformat()))
        return {'status':'success','feedback_id':row.lastrowid}
    return api
app=create_app()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
