"""Lazy OCR adapters. Models are loaded once and reused in the worker thread."""
from __future__ import annotations
import os, math, io, base64, json, urllib.request, traceback, threading, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mapping_core import ocr_code as code, valid_identifier, needs_review, primary_readings
from table_geometry import identifier_views
from photo_locator import find_rotated_red_code_candidates, iter_overlapping_search_tiles, find_white_card_candidates


def candidate(raw,score,engine):
    return dict(raw=str(raw),score=float(max(0.,min(1.,score))),engine=engine)


def cpu_plan(logical=None):
    """Bound native thread pools to a shared CPU budget; leave headroom for Tk."""
    logical=max(1,int(logical or (getattr(os,'process_cpu_count',os.cpu_count)() or 1)))
    budget=max(1,logical-(2 if logical>=8 else 1 if logical>=3 else 0))
    workers=max(1,min(8,budget//2 or 1))
    return logical,budget,workers,max(1,budget//workers)


_MODEL_INIT_LOCK=threading.Lock()

class Engines:
    def __init__(self, log=print):
        self.log=log; self.trocr=None; self.processor=None; self.rapid=None; self.paddle=None; self.rapid_hand=None
        self.failed=set()
        self.logical,self.cpu_budget,self.workers,self.ort_threads=cpu_plan()
        self._pool=None;self._local=threading.local()
        self.log(f'CPU plan: logical={self.logical}, budget={self.cpu_budget}, Rapid workers={self.workers}, ONNX threads/worker={self.ort_threads}')

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True);self._pool=None

    def _rapid_params(self):
        return {'EngineConfig.onnxruntime.intra_op_num_threads':self.ort_threads,
                'EngineConfig.onnxruntime.inter_op_num_threads':1}

    def _rapid_task(self, im):
        # Each worker owns its session. Serialize model construction/download only.
        if not hasattr(self._local,'engine'):
            with _MODEL_INIT_LOCK:
                child=Engines(lambda text:self.log(text) if not text.startswith('CPU plan:') else None)
                child.ort_threads=self.ort_threads
                child.workers=1
                # Warm model while locked; first input is also the first recognition.
                out=child.safe('RapidOCR',lambda:child.rapid_hand_line(im),None)
                self._local.engine=child
                return out
        child=self._local.engine
        return child.safe('RapidOCR',lambda:child.rapid_hand_line(im),None)

    def rapid_many(self, images):
        if not images:return []
        # Subclass adapters (including tests) keep their overridden single-line API.
        if type(self) is not Engines or self.workers==1:
            return [self.safe('RapidOCR',lambda im=im:self.rapid_hand_line(im),[]) for im in images]
        if self._pool is None:self._pool=ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix='RapidOCR')
        out=list(self._pool.map(self._rapid_task,images))
        if all(r is None for r in out):self.failed.add('RapidOCR')
        return [r or [] for r in out]

    def recover(self, images):
        """Run lightweight OCR on new source-page crops, not on upscaled fragments."""
        if not images:return []
        return [[dict(c,view='expanded') for c in row] for row in self.rapid_many(images)]


    def load_trocr(self):
        if self.trocr is not None: return
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(self.cpu_budget)
        try: torch.set_num_interop_threads(1)
        except RuntimeError: pass
        model=os.environ.get('MAPPING_TROCR_MODEL','microsoft/trocr-base-handwritten')
        self.log(f'Loading TrOCR: {model} ({self.device})')
        self.processor=TrOCRProcessor.from_pretrained(model)
        self.trocr=VisionEncoderDecoderModel.from_pretrained(model).to(self.device).eval()

    def trocr_batch(self, images, constrained=False):
        """Beam search preserves alternate whole-code hypotheses, not substrings."""
        import torch
        self.load_trocr()
        inputs=self.processor(images=images,return_tensors='pt').pixel_values.to(self.device)
        options={}
        if constrained:
            options['prefix_allowed_tokens_fn']=self._identifier_prefix_filter()
        beams=4 if constrained else 2
        with torch.inference_mode():
            out=self.trocr.generate(inputs,num_beams=beams,num_return_sequences=2,max_new_tokens=20,return_dict_in_generate=True,output_scores=True,**options)
            transitions=self.trocr.compute_transition_scores(out.sequences,out.scores,out.beam_indices,normalize_logits=True)
        texts=self.processor.batch_decode(out.sequences,skip_special_tokens=True)
        results=[]
        for i in range(len(images)):
            rows=[]
            for j in range(i*2,(i+1)*2):
                ts=transitions[j]; ts=ts[ts<0]
                score=math.exp(float(ts.mean().item())) if ts.numel() else 0.
                # Masked-token probabilities are not comparable to ordinary OCR scores.
                # A constrained-only result is deliberately capped and requires review.
                rows.append(candidate(texts[j],min(score,.74) if constrained else score,'TrOCR-constrained' if constrained else 'TrOCR'))
            results.append(rows)
        return results

    def _identifier_prefix_filter(self):
        """Permit only D at the start and decimal digits thereafter in beam search.

        TrOCR uses a BPE tokenizer: tokens can represent multiple digits. Check
        actual decoded pieces, rather than assuming one token per character.
        The decoder start token is excluded from the prefix text.
        """
        if hasattr(self,'_prefix_filter'):return self._prefix_filter
        tokenizer=self.processor.tokenizer
        pieces={}
        specials=set(tokenizer.all_special_ids)
        for token,idx in tokenizer.get_vocab().items():
            if idx in specials or not re.fullmatch(r'[Ġ▁]?D?[0-9]*',token) or not token.strip('Ġ▁'):continue
            part=tokenizer.decode([idx],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if re.fullmatch(r' ?D?[0-9]*',part) and part.strip():pieces[idx]=part
        eos=self.trocr.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else list(eos or [])
        if not eos or not any(re.fullmatch(r'[0-9]+',v) for v in pieces.values()):
            raise RuntimeError('Tokenizer does not expose compatible identifier tokens')
        def allowed(batch_id,ids):
            prefix=tokenizer.decode(ids.tolist()[1:],skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
            out=[]
            for idx,part in pieces.items():
                if prefix and (part.startswith(' ') or 'D' in part):continue
                combined=(prefix+part).strip()
                if len(combined)<=16 and re.fullmatch(r'D?[0-9]*',combined):out.append(idx)
            if valid_identifier(prefix):out.extend(eos)
            # A malformed prefix should stop, not generate arbitrary characters.
            return out or eos
        self._prefix_filter=allowed
        return allowed

    def final_review(self, images, candidates, inventory, use_paddle=True, use_trocr=True):
        """Exhaust bounded alternate-view rescue for difficult rows only.

        First use Paddle on the recovered/wider image, then constrained TrOCR
        if still unresolved. A final hypothesis is never a verified identifier.
        """
        out=[[] for _ in images]
        weak=[i for i,rs in enumerate(candidates) if needs_review(rs,inventory)]
        if not weak:return out
        views={i:identifier_views(images[i]) for i in weak}
        if use_paddle and 'Paddle' not in self.failed:
            # Avoid a second heavy pass for easy agreements. The broader crop can
            # restore a missing leading/trailing digit even if first Paddle failed.
            ps=self.safe('Paddle',lambda:self.paddle_batch([views[i][1] for i in weak]),[[] for _ in weak])
            for i,rs in zip(weak,ps):out[i].extend(dict(c,view='deep-broad') for c in rs)
        # Only force the identifier alphabet when the crop has an ink cluster or
        # the other engines saw a number-like string. Never manufacture a result
        # from a completely blank crop merely to fill a CSV cell.
        last=[]
        for i in weak:
            rs=candidates[i]+out[i]
            good=[c for c in rs if code(c['raw']) and (len(code(c['raw']))>=4 or code(c['raw']) in inventory) and c['score']>=.85]
            ink=views[i][2] or any(re.search(r'[0-9]',str(c['raw'])) for c in rs)
            if not good and ink:last.append(i)
        if use_trocr and last and 'TrOCR' not in self.failed:
            ts=self.safe('TrOCR constrained',lambda:self.trocr_batch([views[i][1] for i in last],constrained=True),[[] for _ in last])
            for i,rs in zip(last,ts):out[i].extend(dict(c,view='deep-constrained') for c in rs)
        self.log(f'Deep review: {len(weak)} difficult rows; Paddle enabled={use_paddle}; constrained TrOCR rows={len(last) if use_trocr else 0}')
        return out

    def rapid_line(self, im):
        """Keep the established photo-inventory model unchanged."""
        if self.rapid is None:
            from rapidocr import RapidOCR
            self.log('Loading RapidOCR / ONNX Runtime')
            self.rapid=RapidOCR(params=self._rapid_params())
        return self._read_rapid(self.rapid,im,'RapidOCR')

    def _read_rapid(self, model, im, name):
        arr=np.ascontiguousarray(np.asarray(im.convert('RGB'))[:,:,::-1])
        result=model(arr,use_det=False,use_cls=False,use_rec=True)
        texts=getattr(result,'txts',None); scores=getattr(result,'scores',None)
        if texts is None or scores is None: return []
        return [candidate(t,float(s),name) for t,s in zip(texts,scores)]

    def rapid_hand_line(self, im):
        """Prefer the English/numeric recognizer; retain the installed default as fallback."""
        if self.rapid_hand is None:
            try:
                from rapidocr import RapidOCR, LangRec, OCRVersion, ModelType
                self.log('Loading English PP-OCRv5 mobile recognition (ONNX)')
                self.rapid_hand=RapidOCR(params={**self._rapid_params(),'Rec.lang_type':LangRec.EN,
                    'Rec.ocr_version':OCRVersion.PPOCRV5,'Rec.model_type':ModelType.MOBILE,
                    'Global.use_det':False,'Global.use_cls':False,'Global.text_score':0.0})
            except Exception as ex:
                self.log(f'English recognizer unavailable; using existing RapidOCR model: {ex}')
                self.rapid_hand=False
        if self.rapid_hand is False:return self.rapid_line(im)
        try:return self._read_rapid(self.rapid_hand,im,'RapidOCR-EN')
        except Exception as ex:
            self.log(f'English recognition failed; using default model: {ex}')
            self.rapid_hand=False
            return self.rapid_line(im)

    def paddle_batch(self, images):
        if self.paddle is None:
            os.environ.setdefault('PADDLE_PDX_MODEL_SOURCE','BOS')
            from paddleocr import TextRecognition
            self.log('Loading PP-OCRv5_server_rec')
            self.paddle=TextRecognition(model_name='PP-OCRv5_server_rec',device='cpu')
        arrays=[np.ascontiguousarray(np.asarray(im.convert('RGB'))[:,:,::-1]) for im in images]
        output=[]
        for r in self.paddle.predict(input=arrays,batch_size=min(8,len(arrays))):
            data=r.json
            if callable(data): data=data()
            if isinstance(data,str): data=json.loads(data)
            data=data.get('res',data)
            output.append([candidate(data.get('rec_text',''),float(data.get('rec_score',0)),'Paddle')])
        if len(output)!=len(images): raise RuntimeError('Paddle returned unexpected result count')
        return output

    def safe(self, name, fn, default):
        if name in self.failed: return default
        try: return fn()
        except Exception as ex:
            self.failed.add(name); self.log(f'{name} failed; disabled for this run: {type(ex).__name__}: {ex}\n{traceback.format_exc()}')
            return default

    def recognize(self, images, inventory, use_paddle=True, use_trocr=True):
        """Fast recognition first, heavy model at most once for ambiguous rows.

        Scores are not calibrated probabilities. An inventory hit alone is never
        enough to confirm a row. Distinct views of one model are not independent.
        """
        inventory={code(c) for c in inventory if code(c)}
        views=[identifier_views(im) for im in images]
        results=[]; weak=[]; rapid_calls=0
        def best(rows):
            return max(rows,key=lambda r:r['score'],default=None)
        def plausible(a):
            return a and bool(code(a['raw'])) and (len(code(a['raw']))>=4 or code(a['raw']) in inventory)
        firsts=self.rapid_many([v[0] for v in views]);rapid_calls+=len(firsts)
        need=[]
        for i,(first,(_,_,located)) in enumerate(zip(firsts,views)):
            results.append(list(first));a=best(first)
            if located and plausible(a) and a['score']>=.95 and code(a['raw']) in inventory:continue
            need.append(i)
        seconds=self.rapid_many([views[i][1] for i in need]);rapid_calls+=len(seconds)
        for i,second in zip(need,seconds):
            a=best(results[i]);results[i].extend(second);b=best(second)
            if views[i][2] and plausible(a) and plausible(b) and code(a['raw'])==code(b['raw']) and min(a['score'],b['score'])>=.88 and (not inventory or code(a['raw']) in inventory):continue
            weak.append(i)
        heavy=0;paddle_count=0
        if use_trocr and weak and 'TrOCR' not in self.failed:
            heavy=len(weak)
            rescued=self.safe('TrOCR',lambda:self.trocr_batch([views[i][0] for i in weak]),[[] for _ in weak])
            for i,rs in zip(weak,rescued):results[i].extend(rs)
        if use_paddle and weak and 'Paddle' not in self.failed:
            unresolved=[i for i in weak if needs_review(results[i],inventory)]
            if unresolved:
                paddle_count=len(unresolved)
                rescued=self.safe('Paddle',lambda:self.paddle_batch([views[i][0] if views[i][2] else views[i][1] for i in unresolved]),[[] for _ in unresolved])
                for i,rs in zip(unresolved,rescued):results[i].extend(rs)
        enabled={'RapidOCR'}|({'TrOCR'} if use_trocr else set())|({'Paddle'} if use_paddle else set())
        if enabled<=self.failed:raise RuntimeError('All configured OCR engines failed; see log.')
        self.log(f'Cascade: {len(images)} rows; Rapid calls={rapid_calls}; TrOCR rows={heavy}; Paddle rows={paddle_count}; compact crops={sum(v[2] for v in views)}')
        return results

    def read_photo(self, im):
        """Build inventory without any mapping-dependent fuzzy match or forced answer."""
        evidence=[]
        def read(lines):
            for line,_ in lines:
                for view in (line,line.rotate(180)):
                    rs=self.safe('RapidOCR',lambda:self.rapid_line(view),[])
                    evidence.extend(rs)
            good={code(r['raw']) for r in evidence if r['score']>=.85 and code(r['raw'])}
            return good
        good=read(find_rotated_red_code_candidates(im,max_candidates=3,max_side=1900))
        if not good:
            for tile,_ in iter_overlapping_search_tiles(im):
                good=read(find_rotated_red_code_candidates(tile,max_candidates=2,max_side=1750))
                # Examine all tiles to avoid arbitrarily choosing a different visible tag.
        if not good:
            for card,_,_ in find_white_card_candidates(im,max_cards=4):
                good=read(find_rotated_red_code_candidates(card,max_candidates=2,max_side=1600))
        if 'RapidOCR' in self.failed: raise RuntimeError('RapidOCR unavailable; see log')
        return sorted(good),evidence


def cloud_read(crop,model):
    """Optional, explicit per-cell request. The key is read from the environment only."""
    key=os.environ.get('OPENAI_API_KEY','').strip()
    if not key: raise RuntimeError('Set OPENAI_API_KEY before starting the app.')
    buf=io.BytesIO();crop.convert('RGB').save(buf,format='PNG')
    data='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')
    payload={'model':model,'store':False,'input':[{'role':'user','content':[{'type':'input_text','text':'Transcribe only the handwritten alphanumeric equipment identifier in this cell. Ignore printed text. Valid identifiers are decimal digits, optionally preceded by a single D. Read O, I, L as 0, 1, 1. No other letters are permitted. Preserve length and leading zeros. If ambiguous, use ?. Return only the identifier or ?.'},{'type':'input_image','image_url':data,'detail':'high'}]}],'max_output_tokens':128}
    req=urllib.request.Request('https://api.openai.com/v1/responses',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=90) as r: response=json.load(r)
    text=' '.join(c.get('text','') for item in response.get('output',[]) for c in item.get('content',[]) if c.get('type')=='output_text').strip()
    # The API does not return a calibrated OCR confidence; do not fabricate one.
    return candidate(text,0.,'Cloud review')
