from .common import ROOT,read
import json
if __name__=='__main__':
 s=read(ROOT/'summary.json') if (ROOT/'summary.json').exists() else {}
 print(json.dumps({'status':read(ROOT/'status.json') if (ROOT/'status.json').exists() else 'not started','completed':s.get('episodes',20),'target':1839,'new_actual_usage':s.get('new_actual_usage',{}),'complete':s.get('complete',False)},indent=2,ensure_ascii=False))
