# Replay the F5 opportunity study

Complete the score verification in [RECOVERY.md](RECOVERY.md) with the same private environment, files and reviewed development source. Use the reciprocal seal computed in that local replay. Keep the original folder. The following supplement writes to a fresh `reciprocal/budget_audit` under the same private `F5_KM` root.

The [budget rule](OPPORTUNITY.md) was specified after the earlier regular budgets had been reviewed. The update reuses all forecasts without refitting or modifying any original threshold.

```sh
unset F5_REVIEW
python -B opportunity_audit22.py sources
python -B test_opportunity22.py
digest() {
  python -c 'import hashlib,pathlib,sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
root="$F5_KM/reciprocal"
python -B opportunity22.py --parent "$(digest "$root/locked/lock.json")"
python -B opportunity_audit22.py scores
export F5_REVIEW="$PRIVATE/reviewed-F5"
python -B review_opportunity22.py --seal "$(digest "$root/budget_audit/lock.json")"
unset F5_REVIEW
python -B opportunity_audit22.py tables
```

The reader first reconstructs all 360 allocations and checks each unrestricted policy against the prior sealed decisions. It then grades only the corresponding reviewed outcomes and verifies the unrestricted and proportional bootstrap calculations on unit weights. Source and original numerical digests appear in [opportunity_sources.json](opportunity_sources.json). Full aggregate results are [available separately](../../evidence/f5_receptor/komet/opportunity/README.md).
