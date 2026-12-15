import sys,onnx
m=onnx.load(sys.argv[1]);blocks=[2,3,4,5,7,17,18,19,20];nodes=[]
for n in m.graph.node:
 eligible=any(n.name.startswith(f'/transformer_blocks.{i}/attn/') for i in blocks)
 if eligible and n.op_type=='Cast' and ('cast_to_fp32' in n.name or 'Softmax_output_0_cast_to_fp16' in n.name):
  for a in n.attribute:
   if a.name=='to':a.i=onnx.TensorProto.BFLOAT16
 if eligible and n.name.endswith('/MatMul_1'):
  v=n.input[1];nv=v+'_bf16';nodes.append(onnx.helper.make_node('Cast',[v],[nv],to=onnx.TensorProto.BFLOAT16));n.input[1]=nv
  out=n.output[0];n.output[0]=out+'_bf16';nodes.append(n);nodes.append(onnx.helper.make_node('Cast',[n.output[0]],[out],to=onnx.TensorProto.FLOAT16));continue
 nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:];onnx.checker.check_model(m);onnx.save(m,sys.argv[2])
