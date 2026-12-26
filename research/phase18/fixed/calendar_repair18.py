"""Additional immutable version checks for the original-role service adapter."""
from pathlib import Path
import hashlib,builtins,dis,types
HERE=Path(__file__).resolve().parent
RECEIPT='8e43574d369939aff0322758f459262b0872450116eaa9227f5d072b7f75b640'
MANIFEST='9af0a88f7f5147def0729f7f37cc22bac85df1b156ac22b1f566f5795160c77c'
PINS={
 'calendar_numeric18.py':'4bcbdb924dbde89de2a6bed9b68684d7c10989673b5adc8dcae8921b8aa06130',
 'calendar_service18.py':'f06a98b7be43516042e8a3ae362f8808a2405f7dec0cc358d3c448a467664314',
 'calendar_numeric_v2.py':'5a76e9f9fdf9e65bef7aab4c4220059b9a7df0a5f176b8c2acb3342484c3d013',
 'calendar_service_v2.py':'e0d966eb7fb0b89529b01be7f43e492a1c67170e35bbf3fcd292a7c1a1d09e24',
 'series_service18.py':'268f67b352cc9750da729cf65d4dc6af7d546e09e40204c1354fe1943016d597'}
def sha(f):
 with open(f,'rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(t,label):
 if not t:raise ValueError('historical service integrity '+label)
def signatures():
 for f,h in PINS.items():check(sha(HERE/f)==h,f)
 code=(HERE/'calendar_numeric18.py').read_bytes()
 expected=code.replace(b'from series_service18 import require,observe,positions,fn\n',b'from series_service18 import require,observe,positions,fn,sha\n')
 check(expected!=code and expected==(HERE/'calendar_numeric_v2.py').read_bytes(),'one import')
 return {**PINS,'calendar_repair18.py':sha(Path(__file__))}
def authenticated(path,expected):
 signatures()
 check(expected==MANIFEST==sha(Path(path)/'service.json'),'sealed manifest')
def symbols(module):
 def references(code):
  out={s.argval for s in dis.get_instructions(code)if s.opname=='LOAD_GLOBAL'}
  for value in code.co_consts:
   if isinstance(value,types.CodeType):out.update(references(value))
  return out
 code=compile(Path(module.__file__).read_text('utf8'),module.__file__,'exec')
 return sorted(references(code)-set(vars(module))-set(dir(builtins)))
