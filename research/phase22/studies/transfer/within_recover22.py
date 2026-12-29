"""Close the 2023 packet with serial CPU fits and read both completed years."""
import sys,os,subprocess
from pathlib import Path
from threadpoolctl import threadpool_limits
import within22 as train
import within_read22 as audit

def main():
    assert train.sha(train.__file__)==audit.FIT
    first=train.ROOT/'withinA/2022.json'
    train.pin(first,'e2c0af7510902473bf932883e3a4e787e74b63033ec522cdcf1a495f24c94f9b')
    # Do not alter the training code, label clock, seeds or per-model thread count.
    # Force a single LightGBM fit in flight and reuse every valid 2023 checkpoint.
    train.THREADS=2
    with threadpool_limits(1,user_api='blas'):
        train.run('withinA','depthA',2023)
    # Use the final reading recipe once both issue receipts exist.
if __name__=='__main__':main()
