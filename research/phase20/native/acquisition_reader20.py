"""Optional isolated neural votes for the full historical F endpoint.

This module only replaces the learned reader's evaluation shape. The
molecule embeddings, donor bank, receptor competition, retrieval, admission
and subsequent consensus still use the same inputs and model versions.
"""
from pathlib import Path
from copy import copy
from contract20 import check, need
from witness_partition20 import Single,ARCH,WITNESS
import acquisition_live20 as ordinary
from acquisition_live20 import (OPERATION, check_smiles, check_encoder, metadata, SOURCES,
        RDKIT, ALGORITHM, POPULATION, STAGED, contract, bridge)

CPU_METHOD='reconstructed-acquisition-row-reader'
SOURCE='0b8978e375d08c06d675e219d8bad302a807716626dcedc3ce7fa53bf6b66f6d'
READER='d481c144eb374efbc690f7ab96bcb5a7624d02b4863525222770ad6763b0d7fd'


def separate(models):
    from aigis.phase15.witness import reader
    check(Path(__file__).with_name('witness_partition20.py'),READER)
    check(reader.__file__,ARCH,lf=True)
    check(Path(reader.__file__).with_name('predict.py'),WITNESS,lf=True)
    result={}
    for name,model in models.items():
        need(type(model)is reader.Reader and type(model.net)is reader.Reading
              and not model.net.training,'Unexpected fitted reader')
        result[name]=copy(model)
        result[name].net=Single(model.net)
    return result


class Session(ordinary.Session):
    """Same raw input, frozen weights and output fields as acquisition_live20."""
    def __init__(self,config):
        check(ordinary.__file__,SOURCE)
        super().__init__(config)
        witness=self.capture.witness
        need(list(witness.readers)==['donor'],'Unexpected serving witness policy')
        witness.readers=separate(witness.readers)
