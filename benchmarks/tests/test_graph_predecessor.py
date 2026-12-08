"""Regression: a return via a corner must not create a diagonal shortcut."""
import ast,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph import BoundGraphMap

def graph(prev):
 g=BoundGraphMap(False,.5,True,0)
 for predecessor,node,point in [(None,'corner',[0,0,0]),('corner','old',[2,0,0]),(prev,'new',[0,0,2])]:
  g.update_graph(predecessor,1,node,np.array(point,dtype=float),np.zeros(1),[],[],[],None)
 return g
fixed=graph('corner');broken=graph('old')
assert fixed.shortest_path['old']['new']==['old','corner','new']
assert fixed.shortest_dist['old']['new']==4
assert broken.shortest_dist['old']['new']<3
assert not fixed.graph_nx.has_edge('old','new')
# Confirm the production branches actually use the tested predecessor contract.
p=Path(__file__).resolve().parents[1]/'run_benchmark.py';tree=ast.parse(p.read_text())
f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_case')
assignments=[n.value.id for n in ast.walk(f) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='previous' for t in n.targets) and isinstance(n.value,ast.Name)]
assert assignments==['front','target'],assignments
print('PASS: routed graph preserves corner; no untraversed diagonal; production move/STOP predecessors checked')
