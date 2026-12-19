import ast,torch,types
from pathlib import Path
s=Path('vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni.py').read_text()
tree=ast.parse(s)
fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='thinker_to_talker_decode')
exec(ast.unparse(fn))
torch.manual_seed(729)
n=0
with torch.inference_mode():
    for dtype in [torch.bfloat16,torch.float16,torch.float32]:
        embed=torch.nn.Embedding(8448,3584,dtype=dtype,device='cuda')
        obj=types.SimpleNamespace(talker=types.SimpleNamespace(embed_input_ids=embed))
        for length in [1,2,7,137,1024]:
            reply=torch.randn(length,3584,device='cuda',dtype=dtype)
            cpu=reply.cpu()
            for offset in sorted(set([0,length-1,length,length+1,4095])):
                for count in [1,2,7]:
                    ids=torch.randint(0,8448,(count,),device='cuda')
                    _,a,_=thinker_to_talker_decode(obj,ids,None,cpu,offset)
                    _,b,_=thinker_to_talker_decode(obj,ids,None,reply,offset)
                    assert torch.equal(a,b)
                    n+=1
            assert torch.equal(cpu,reply.cpu())
print('Equal decode row cases:',n)
