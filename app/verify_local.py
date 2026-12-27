from server import Engine,default_path,SRC
import torch,json
print(torch.__version__,torch.version.cuda)
print(torch.cuda.get_device_name(0),torch.ones(1,device='cuda').item())
print(default_path())
engine=Engine(default_path())
refs=json.loads((SRC/'references.json').read_text())
for k in ('direct_25','direct_12_5','direct_6'):
    out=engine.predict(dict(key=k,a='Brian Parker',b='Laura Johnson',giver=0,place='office'))
    got=[r['ids'] for r in out['results']]
    print(k,got)
    if got!=[refs['baseline'][2],refs[k][2],refs[k][2]]:
        raise RuntimeError('第3题与参考预测不一致')
print('PASS')
