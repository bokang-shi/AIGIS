"""Seal supplementary development policies before the new model fits."""
from vault import *
import datetime
FILES=('conditioned_net22.py conditioned_fit22.py conditioned_orders22.py '
       'conditioned_replay22.py conditioned_study22.py extended_material22.py '
       'extended_fit22.py extended_net22.py extended_replay22.py extended_eval22.py '
       'extended_strata22.py extended_blindread22.py readout.py bridge_graph22.py').split()

def prepare():
    root=OUT/'retrospective'
    folder=root/'conditioned'
    card=folder/'forecast_lock.json'
    p=root/'menus/orders_v14.json'
    assert sha(p)=='d303099cf8bd10b7f17cad2c4336629574b62ab5723b293dfb5a9ec32fd2bda9'
    assert not card.exists()
    for arm in ('aligned','permuted','omitted'):
        assert not (root/('contrast_'+arm)).exists()
    previous={}
    for name in ('common','conditional'):
        header=folder/(name+'.json')
        article=file(header)
        assert article['apparatus']==sha(HERE/'conditioned_orders22.py')
        assert not article['measured']and article['input']==sha(p)
        previous[name]=sha(header)
    doc=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        programs={f:sha(HERE/f)for f in FILES},code=sha(Path(__file__)),preexisting=previous,
        cohort=dict(later=OBS,master=BANK,query_count=18323,mixed=6119,opposed=10753,
          eligible=2117,ignored=15874,carrier=sha(p),inference=file(p)['packet']),
        labels_in_inference=False,anticipated_history=dict(records=1913005,ungraded=59523,molecules=934782),
        architectures=['contrast_aligned','contrast_permuted','contrast_omitted'],
        final_epoch=15,seed=151298,
        primary='Macro within-query measured preference using C/P sign logit plus 0.4 dose',
        comparators=['aligned vs. permuted','aligned vs. static omitted','aligned vs. common sign plus 0.5 dose'],
        inference='Static controls refit all parameters. Receptor identities, assay priors and ligand evidence remain.',
        statistics='Paired chemistry groups. Evaluate the rare, reversible, distant and KIT-group omitted masks separately.',
        secondary='Standalone combined retrieval. Transfer to fixed v14 ten via strict single-swap. Preserve the leader.',
        exploratory='Other swap and tail variants, per-group findings and logit ensembles.',
        scope='Previously used development outcomes. The lock concerns the supplementary fit and reader only.')
    report(card,doc)
    log('sealed',sha(card),doc['created_utc'])
if __name__=='__main__':prepare()
