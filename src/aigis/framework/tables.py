"""Explicitly map supplied metadata or representations to a target universe."""
import numpy as np
from .artifacts import Artifact, order_digest, write_artifact

class TargetTable:
    def __init__(self, target_ids, values, available, column_names, *, provenance):
        self.target_ids=tuple(target_ids);order_digest(self.target_ids)
        self.values=np.asarray(values,float);self.available=np.asarray(available,bool);self.column_names=tuple(column_names)
        if not self.column_names or len(set(self.column_names))!=len(self.column_names) or any(not isinstance(s,str) or not s for s in self.column_names): raise ValueError('Unique named target columns required')
        if self.values.shape!=(len(self.target_ids),len(self.column_names)) or self.available.shape!=(len(self.target_ids),) or not np.isfinite(self.values).all(): raise ValueError('Target table dimensions/values do not align')
        if not provenance: raise ValueError('Target table provenance required')
        if (self.values[~self.available]!=0).any(): raise ValueError('Unavailable target rows must be zero with a separate availability mask')
        self.provenance=provenance

    @classmethod
    def from_mapping(cls, target_ids, rows, column_names, *, provenance):
        """Require every target explicitly; None declares missing evidence."""
        ids=tuple(target_ids);names=tuple(column_names)
        if set(rows)!=set(ids): raise ValueError('Mapping must cover exactly the target universe; use None for missing rows')
        values=np.zeros((len(ids),len(names)));available=np.zeros(len(ids),bool)
        for i,t in enumerate(ids):
            if rows[t] is not None:
                row=np.asarray(rows[t],float)
                if row.shape!=(len(names),): raise ValueError('Target row width mismatch')
                values[i]=row;available[i]=True
        return cls(ids,values,available,names,provenance=provenance)

    def gather(self, target_columns):
        ix=np.asarray(target_columns)
        if ix.ndim!=1 or ix.dtype.kind not in 'iu' or (ix<0).any() or (ix>=len(self.target_ids)).any(): raise ValueError('Invalid target positions')
        return self.values[ix],self.available[ix]

    def save(self, directory):
        return write_artifact(directory,'target_table',{'values':self.values,'available':self.available},self.target_ids,provenance=self.provenance,metadata={'column_names':self.column_names},maturity='experimental')

    @classmethod
    def load(cls, directory):
        a=Artifact(directory,expected_kind='target_table');z=a.arrays()
        return cls(a.target_ids,z['values'],z['available'],a.manifest['metadata']['column_names'],provenance=a.manifest['provenance'])
