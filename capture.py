
def install_capture():
    from pathlib import Path
    import json
    cls=Qwen2_5OmniToken2WavModel
    orig=cls.forward
    def f(self,*args,**kwargs):
        if not Path('/tmp/mode').exists():return orig(self,*args,**kwargs)
        ident,seed=Path('/tmp/mode').read_text().split()
        dest=Path('/out')
        if not (dest/'state.pt').exists():
            torch.save(self.state_dict(),dest/'state.pt')
            (dest/'config.json').write_text(self.config.to_json_string(use_diff=False))
        pack={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()}
        torch.save((tuple(v.cpu() for v in args),pack),dest/(ident+'.pt'))
        torch.cuda.manual_seed(int(seed))
        return orig(self,*args,**kwargs)
    cls.forward=f
install_capture()
