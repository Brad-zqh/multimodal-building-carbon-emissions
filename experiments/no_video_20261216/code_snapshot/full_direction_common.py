from pathlib import Path
import json,hashlib,time,os
A=Path(__file__).resolve().parents[1];W=A.parent
I=W/'CO2_MFIntegration_20261215';V=W/'CO2_FacadeDetail_20261215';S=W/'CO2_AerialContext_2019_20261216'
ARMS='Full Regress Compact Shuffle Image Text FullFG N'.split()
PAIRS='Full:N Full:prior Full:FG Full:Shuffle Full:Compact Full:Regress Full:Image Full:Text FullFG:FG FullFG:prior N:FG'.split()
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);q=p.with_suffix(p.suffix+'.pending');q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');q.replace(p)
def proof():return {k:sha(A/k)for k in ['PROTOCOL.md','Code/common.py','Code/fit.py','Code/score.py']}

Q=W/'CO2_FootprintSignal_20261215';T=W/'CO2_HistoricalControls_20261215';L=W/'CO2_OperatingContrast_20261215';M=W/'CO2_MFScale_20261214/Radius500/sites.parquet'

U=W/'CO2_UseGuided_20261216';E=W/'CO2_EndUse_20261215'
