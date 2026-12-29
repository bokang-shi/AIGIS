"""Batch several inference-only latent spaces or issue a completed ensemble."""
from pathlib import Path
import sys,os,subprocess
HERE=Path(__file__).resolve().parent
def run(what,series,labels,output,fingerprint,projector):
    def launch(name,*args):
        subprocess.run([sys.executable,'-B',str(HERE/(name+'.py')),*args],check=True)
    if what=='compute':
        for label in labels.split(','):launch('latent22',series,label)
    elif what=='read':
        launch('latent_issue22',series,labels,output,fingerprint)
        launch('latent_read22',output,projector)
    else:raise ValueError('Unknown stage')
if __name__=='__main__':run(*sys.argv[1:])
