from pathlib import Path
p=Path(__file__).resolve().parent
s=(p.parent/'q4-dense-short'/'diagnostic.py').read_text()
a=s.index('        if proposal is not None:')
b=s.index('    def forward(',a)
s=s[:a]+'''        # Single request, no prefix reuse. Sample real positions on the stock trajectory.
        import os
        if proposal is not None and cu.shape[0]==2 and os.path.exists("/work/oracle-item"):
            import json
            with open("/work/oracle-item") as file:
                item=file.read()
            for row in sorted({num_tokens//4,num_tokens//2,num_tokens-1}):
                pos=int(selected_positions[row].item())
                assert pos==row
                ratio=self.indexer.compress_ratio
                nblocks=(pos+1)//ratio
                actual=selected[row,:nblocks].long()
                coverage=torch.equal(actual.sort().values,torch.arange(nblocks,device=query.device))
                ids=torch.arange(pos+1,device=query.device)
                page_size=keys.shape[1]
                phys=main_metadata.block_table[0,ids//page_size].long()
                ks=keys[phys,ids%page_size].double()
                vs=values[phys,ids%page_size].double()
                groups=query.shape[1]//ks.shape[1]
                qs=query[row].double().view(ks.shape[1],groups,-1)
                scores=torch.einsum('hgd,thd->hgt',qs,ks)*qs.shape[-1]**-0.5
                val=torch.einsum('hgt,thd->hgd',scores.softmax(-1),vs).reshape_as(query[row])
                target=(val.to(torch.bfloat16).float()*gate[row].float().sigmoid()).to(output.dtype).double()
                stock=output[:num_tokens].view_as(proposal)[row].double()
                cand=proposal[row].double()
                def rel(x):
                    return float((x-target).norm()/target.norm().clamp_min(1e-12))
                with open('/work/oracle.jsonl','a') as file:
                    print(json.dumps(dict(item=item,layer=self.layer_name,pos=pos,coverage=coverage,stock_rel=rel(stock),dense_rel=rel(cand))),file=file)

'''+s[b:]
(p/'oraclemodel.py').write_text(s)
