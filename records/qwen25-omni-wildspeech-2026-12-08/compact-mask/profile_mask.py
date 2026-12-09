from pathlib import Path
source=Path('/study/profile_decode.py').read_text()
source=source.replace('impl=replay if enabled else original','''make_diff=type(dit)._create_block_diff
            dit._create_block_diff=lambda h: make_diff(dit,h)[:1,:1] if enabled else make_diff(dit,h)
            impl=original''').replace("'/study/dit-'","'/study/diffmask-'").replace("'graph' if enabled","'compact' if enabled").replace("'profile-only.jsonl'","'mask-profile.jsonl'")
exec(compile(source,'diagnostic','exec'))
