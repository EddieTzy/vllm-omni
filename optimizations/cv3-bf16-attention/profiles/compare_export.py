import hashlib, onnx, pathlib, sys
from vllm_omni.model_executor.models.cosyvoice3.flow_estimator_trt import _estimator_onnx_bytes
base=pathlib.Path(sys.argv[1])
exp=pathlib.Path(sys.argv[2])
def sha(buf):return hashlib.sha256(buf).hexdigest()
for p in (base,exp):print(p.name,sha(p.read_bytes()),flush=True)
for dynamic in (False,True):
    blob=_estimator_onnx_bytes(str(base),dynamic_batch=dynamic,bf16_attention=True)
    result=onnx.load_from_string(blob)
    print('dynamic',dynamic,'bytes',len(blob),'sha256',sha(blob),'value_info',len(result.graph.value_info),flush=True)
    del blob
    orig=onnx.load(str(base))
    delta=[n.name for n in result.graph.node if n.op_type=='Cast' and any(a.name=='to' and a.i==16 for a in n.attribute)]
    print('BF16 casts',len(delta),'on blocks',sorted(set(n.split('/')[1] for n in delta if n)),flush=True)
    assert len(delta)==45
    assert orig.graph.initializer==result.graph.initializer
    del orig
    expected=onnx.load(str(exp))
    assert result.graph.node==expected.graph.node and result.graph.initializer==expected.graph.initializer
    if not dynamic:
        del result.graph.value_info[:]
        assert result==expected
    else:
        assert all(t.type.tensor_type.shape.dim[0].dim_param=='cfg_batch' for t in [*result.graph.input,*result.graph.output])
    print('PASS: all nodes and initializers identical to the measured BF16 export',flush=True)
    del result,expected
