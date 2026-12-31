from pathlib import Path
import yaml
r=Path(__file__).resolve().parent
p=r/'native/LIBERO/libero/libero'
assert (p/'bddl_files').exists() and (p/'assets').exists()
(p.parent/'datasets').mkdir(exist_ok=True)
c=r/'native/config'; c.mkdir(parents=True,exist_ok=True)
(c/'config.yaml').write_text(yaml.safe_dump({'benchmark_root':str(p),'bddl_files':str(p/'bddl_files'),'init_states':str(p/'init_files'),'datasets':str(p.parent/'datasets'),'assets':str(p/'assets')}))
