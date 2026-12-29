"""Persistent CPU worker for H. One session per worker, one request at a time.

Only reference molecular data and model parameters persist. This version
trades additional memory and startup for fewer repeated donor projections.
"""
import acquisition_tile20 as baseline
from acquisition_tile20 import (OPERATION, check_smiles, check_encoder, metadata,
    SOURCES, RDKIT, ALGORITHM, POPULATION, STAGED, contract, bridge)
from contract20 import check,need
import fixed_views20 as views
import packed_service20 as packed

CPU_METHOD='acquisition-resident-donors'
BASELINE='58611e59dae4a15a24e2181a09f4dabde58d147aeebb65a69051cd31d43bec8b'
VIEWS='db8d1590cf38abb83b7de69db3cc04adba8c6ca6b05a269440db6f19fbd07ec5'
PACKED='082d0c676620c63c8fa2b25c7d67d75af7fc78ef07ebe225b275297a53f4a8ee'


class Session(baseline.Session):
    def __init__(self,config):
        for module,pin in [(baseline,BASELINE),(views,VIEWS),(packed,PACKED)]:
            check(module.__file__,pin,lf=True)
        super().__init__(config)
        self.fast=packed.install(self,self.threads)
        self.donors=views.activate(self)
        need(self.donors.bytes>0,'Uninitialized historical projections')
