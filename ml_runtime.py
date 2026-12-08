"""Inference for the supplied, unchanged group checkpoint; no training on import."""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import json,os,math

ROOT=Path(__file__).resolve().parent
LANGS={'eng_Latn':'English','bcl_South':'Southern Catanduanes Bikol','bcl_North':'Northern Catanduanes Bikol'}
DIRECTIONS=[('bcl_South','eng_Latn'),('bcl_North','eng_Latn'),('eng_Latn','bcl_South'),('eng_Latn','bcl_North')]
def prepare(text,source,target):
    dialect=target if target!='eng_Latn' else source
    return ('[south] ' if dialect=='bcl_South' else '[north] ')+text

class Engine:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
        from peft import PeftModel
        self.torch=torch
        self.config=json.loads((ROOT/'runtime_config.json').read_text())
        torch.set_num_threads(int(self.config['torch_threads']))
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype=torch.float16 if self.device=='cuda' else torch.float32
        self.tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'adapter'),local_files_only=True)
        cached=ROOT/'runtime/base_model'
        default_location=str(cached) if (cached/'pytorch_model.bin').exists() else self.config['base_model']
        location=os.getenv('BIKOL_BASE_MODEL',default_location)
        options={'dtype':self.dtype,'low_cpu_mem_usage':True}
        if not Path(location).is_dir():options['revision']=self.config['base_revision']
        base=AutoModelForSeq2SeqLM.from_pretrained(location,**options)
        self.model=PeftModel.from_pretrained(base,str(ROOT/'adapter'),is_trainable=False)
        self.model.to(self.device).eval()
        self.language_ids={'eng_Latn':self.tokenizer.convert_tokens_to_ids('eng_Latn'),'bcl_South':self.tokenizer.unk_token_id,'bcl_North':self.tokenizer.unk_token_id}
        assert self.tokenizer.convert_tokens_to_ids('bcl_Latn')==self.tokenizer.unk_token_id

    def translate_batch(self,texts,source,target,baseline=False,score=False):
        if (source,target) not in DIRECTIONS:raise ValueError('Choose English and one Bikol dialect.')
        if not texts or any(not isinstance(t,str) or not t.strip() for t in texts):raise ValueError('Enter a sentence.')
        self.tokenizer.src_lang='eng_Latn' if source=='eng_Latn' else 'bcl_Latn'
        prepared=[prepare(t.strip(),source,target) for t in texts]
        lengths=[len(self.tokenizer(t)['input_ids']) for t in prepared]
        if max(lengths)>128:raise ValueError('The sentence is too long. Please split it into shorter sentences.')
        if self.device=='cuda':self.torch.cuda.synchronize()
        start=perf_counter()
        encoded=self.tokenizer(prepared,padding=True,truncation=False,return_tensors='pt').to(self.device)
        context=self.model.disable_adapter() if baseline else nullcontext()
        with context,self.torch.inference_mode():
            output=self.model.generate(**encoded,forced_bos_token_id=self.language_ids[target],num_beams=self.config['num_beams'],max_new_tokens=self.config['max_new_tokens'],return_dict_in_generate=True,output_scores=score)
            scores=[None]*len(texts)
            if score:
                transitions=self.model.compute_transition_scores(output.sequences,output.scores,normalize_logits=True)
                generated=output.sequences[:,-transitions.shape[1]:]
                for i in range(len(texts)):
                    values=transitions[i][generated[i]!=self.tokenizer.pad_token_id]
                    scores[i]=max(0.0,min(1.0,float(self.torch.exp(values.mean()).item()))) if values.numel() else None
        decoded=self.tokenizer.batch_decode(output.sequences,skip_special_tokens=True)
        if self.device=='cuda':self.torch.cuda.synchronize()
        elapsed=(perf_counter()-start)*1000
        return [{'translated_text':t.strip(),'confidence_score':scores[i],'source_tokens':lengths[i],'output_tokens':int((output.sequences[i]!=self.tokenizer.pad_token_id).sum().item()),'inference_latency_ms':elapsed,'batch_size':len(texts)} for i,t in enumerate(decoded)]

    def translate(self,text,source,target):return self.translate_batch([text],source,target,score=True)[0]
