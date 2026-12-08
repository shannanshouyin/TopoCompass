"""Read-only lexical retrieval. Input is the agent instruction, never scoring GT."""
import json,re,sqlite3
from .common import ROOT,read,sha
STOP=set('the a an and or to of in on at is it this that then you your go walk move please from with for into until through as by be are take make towards toward'.split())
class Library:
 def __init__(self,root=None):
  self.root=root or ROOT/'library';self.manifest=read(self.root/'manifest.json')
  if self.manifest.get('status')!='frozen' or self.manifest.get('source_split')!='train' or self.manifest.get('language')!='English':raise ValueError('Only frozen English train library may be evaluated')
  if self.manifest.get('episodes')!=30815:raise ValueError('Incomplete English corpus')
  path=self.root/'experience.sqlite'
  if sha(path)!=self.manifest['sqlite_sha256']:raise ValueError('Library content changed')
  self.db=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
 def search(self,instruction,k=3,max_chars=4200):
  words=list(dict.fromkeys(w for w in re.findall(r'[a-z]+',instruction.lower()) if w not in STOP and len(w)>2))[:48]
  if not words:return []
  query=' OR '.join('"'+w+'"' for w in words)
  hits=self.db.execute('SELECT id,bm25(search) FROM search WHERE search MATCH ? ORDER BY bm25(search) LIMIT 60',(query,)).fetchall();selected=[];routes=set();budget=0
  for key,score in hits:
   r=json.loads(self.db.execute('SELECT payload FROM rules WHERE id=?',(key,)).fetchone()[0]);source_routes={e['route_key'] for e in r['evidence']}
   if routes & source_routes:continue
   visible={key:r[key] for key in ['id','condition','action','caveat','theme']};size=len(json.dumps(visible))
   if budget+size>max_chars:continue
   selected.append(visible);budget+=size;routes.update(source_routes)
   if len(selected)>=k:break
  return selected
GUIDANCE='These are fallible priors extracted from separate TRAIN expert demonstrations, not current observations or goal coordinates. Use a rule only when its condition matches the current instruction and actual visual/movement evidence. Current evidence and the full instruction take priority. Never stop solely because a retrieved rule suggests a landmark or a training endpoint. No training quote, coordinate or source trajectory authorizes an action here.'
