from pathlib import Path
import json
root=Path(__file__).resolve().parent
prev=root.parent/'q4-validation'
cases=set()
for pair in ('1','2'):
    a,b=[{r['id']:r for r in map(json.loads,(prev/(arm+pair+'-quality.jsonl')).read_text().splitlines())} for arm in ('a','b')]
    cases.update(k for k in a if a[k]['pred']!=b[k]['pred'])
(root/'review-ids.json').write_text(json.dumps(sorted(cases)))
s=(root.parent/'q4-dense-short'/'candidate.py').read_text()
needle='            from vllm.vllm_flash_attn import flash_attn_varlen_func\n            keys, values'
assert s.count(needle)==1
s=s.replace('        if (cu is not None and self.index_group', '''        # One synchronous generate call at a time. Diagnostics only.
        import os
        mode = os.environ.get("FIXED_MODE_FILE")
        if mode and cu is not None:
            with open(mode) as f:
                tag = f.read().strip()
            if self.layer_name == "language_model.model.layers.3.self_attn.attn":
                with open("/work/steps.tsv", "a") as f:
                    print(tag, num_tokens, main_metadata.block_table.shape[0], main_metadata.max_query_len, sep="\\t", file=f)
        else:
            tag = "stock"
        if (tag.endswith("B") and cu is not None and self.index_group''')
(root/'switch.py').write_text(s)
