"""Create a separate W&B project view. No run history or existing views are edited."""
import os, argparse
from pathlib import Path
import wandb_workspaces.workspaces as ws
from wandb_workspaces.reports.v2 import LinePlot

ENTITY='shuoyuan-university-of-california-berkeley'
PROJECT='granite-math-rl'
BASE={
    'Optimization':[
        ('Policy entropy','train/entropy'),('Gradient norm before clipping','train/grad_norm'),
        ('GRPO loss','train/loss'),('Mean log probability','train/logprob_mean'),
        ('Response tokens per update','train/response_tokens'),('Finished responses used','train/rollouts')],
    'Rollouts':[
        ('Reward across draws','rollout/reward'),('Accuracy on finished responses','rollout/reward_mean_finished'),
        ('Truncation fraction','rollout/share_truncated'),('Mean completion length','rollout/response_tokens_mean'),
        ('Reward on finished responses used','rollout/reward_trained'),('Fraction of mixed groups','rollout/share_informative')],
    'AIME 2025 and 2026':[
        ('Both years, pass@1 (%)','aime/avg@5'),('Both years, pass@5 (%)','aime/pass@5'),
        ('Pass@1 by year (%)','aime25/pass@1','aime26/pass@1'),
        ('Pass@1 within 32K (%)','aime25/pass@1_cap32k','aime26/pass@1_cap32k'),
        ('Truncation fraction by year','aime25/truncated_frac','aime26/truncated_frac'),
        ('Mean completion length by year','aime25/mean_completion_tokens','aime26/mean_completion_tokens')],
    'Async and TIS':[
        ('Token ESS fraction','tis/ess_fraction'),('Mean importance weight','tis/mean'),
        ('Fraction of weights at cap','tis/capped_fraction'),('Mean absolute log probability gap','tis/abs_logdiff'),
        ('Selected groups one version behind','rollout/age_one_groups'),('Expired draws','rollout/expired')],
    'Sampling and compute':[
        ('Drawn, mixed and selected groups','rollout/groups_sampled','rollout/groups_informative','rollout/groups_trained'),
        ('Uniform groups','rollout/groups_all_wrong','rollout/groups_all_correct'),
        ('Training step, excluding eval (s)','time/total_s'),('Rollout wait (s)','rollout/seconds'),
        ('Forward and update time (s)','time/old_logprobs_s','time/updates_s'),('Peak memory on rank 0 (GiB)','mem/peak_gib')]}
EXTRA={
    'Learning signal':[
        ('Learning rate','train/lr'),('Positive-only groups after masking','signal/positive_only_groups'),
        ('Groups with finished correct and wrong','signal/contrast_groups'),
        ('Positive token share','signal/positive_token_share'),('Advantage standard deviation','signal/adv_std'),
        ('Gradient clipped','train/grad_clipped')],
    'Generation lengths':[
        ('Length percentiles','length/p50','length/p90','length/p99'),
        ('Correct and incorrect finished answers','length/correct_mean','length/wrong_mean'),
        ('Share above 32K','length/over_32k'),('All responses truncated','signal/all_cut_groups'),
        ('Mixed groups lost to age','async/expired_mixed_fraction'),('Mean version lag','async/age_mean')],
    'Policy and dispatch':[
        ('Weight standard deviation','tis/weight_std'),('Mean advantage after masking','signal/adv_mean'),
        ('Expired mixed groups','async/expired_mixed_groups'),('Local worker jobs',*[f'dispatch/local{i}' for i in range(4)]),
        ('Remote worker jobs',*[f'dispatch/remote{i}' for i in range(8)]),('Third node worker jobs',*[f'dispatch/extra{i}' for i in range(8)]),
        ('Generated tokens','rollout/tokens_generated')],
    'Throughput':[
        ('Consumed tokens per step second','speed/consumed_tokens_s'),
        ('Training response tokens per update second','speed/update_tokens_s'),
        ('Training tokens as share of all tokens','speed/token_yield'),
        ('Group selection rate','async/selected_fraction'),
        ('Cumulative jobs per worker','async/min_worker_jobs','async/max_worker_jobs'),
        ('Step time spent waiting','speed/wait_fraction')]}
FILTER={'Screening':[
    ('Prompts processed','screen/prompts'),('Sample pass rate','screen/reward'),
    ('Accuracy excluding truncations','screen/finished_accuracy'),('Truncation fraction','screen/cut_fraction'),
    ('Mixed groups','screen/mixed_fraction'),('Finished correct and wrong','screen/contrast_fraction'),
    ('All correct','screen/all_right_fraction'),('No correct answers','screen/no_right_fraction'),
    ('Mean generated tokens','screen/mean_length'),('Generated tokens per second','screen/tokens_s'),
    ('Failed workers','screen/worker_errors'),('Progress','screen/progress')]}
def add_sources():
    import csv
    stats=Path(__file__).resolve().parents[2]/'analysis/cpu_filter/v1/sources.csv'
    with stats.open(encoding='utf-8-sig') as fp:
        keys=['source/'+row['source'].replace('/','_') for row in csv.DictReader(fp)]
    FILTER['Data sources']=[(title,*[k+'_'+metric for k in keys]) for title,metric in
          [('Pass rate by source','reward'),('Truncation by source','cut'),('Prompts by source','prompts')]]
def make(kind):
    if kind=='filter':add_sources()
    axis='screen/prompts' if kind=='filter' else 'rl_step'
    name,query,charts={
        'training':('Granite RL9 RL10 Training and AIME',r'^granite41-3b-RL(9|10)-math-grpo-',BASE),
        'rl10':('Granite RL10 Training diagnostics','granite41-3b-RL10-math-grpo-',{**BASE,**EXTRA}),
        'filter':('Granite mix 11B Screening','screen-mix11b-',FILTER)}[kind]
    sections=[ws.Section(name=k,is_open=True,panels=[LinePlot(title=title,x=axis,y=list(fields))
                    for title,*fields in plots]) for k,plots in charts.items()]
    return ws.Workspace(entity=ENTITY,project=PROJECT,name=name,sections=sections,
        settings=ws.WorkspaceSettings(x_axis=axis,group_by_prefix='first'),
        runset_settings=ws.RunsetSettings(query=query,regex_query=kind=='training'))

def axes(view):
    def key(m): return getattr(m,'name',m)
    return [[(key(x.x),[key(y) for y in x.y]) for x in section.panels] for section in view.sections]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['training','rl10','filter'])
    p.add_argument('--save-new',action='store_true')
    args=p.parse_args()
    view=make(args.kind)
    print(view.name,sum(len(s.panels) for s in view.sections),flush=True)
    if args.save_new:
        key=Path('/root/.wandb_key')
        if key.is_file():os.environ.setdefault('WANDB_API_KEY',key.read_text().strip())
        view.save_as_new_view()
        print(view.url,flush=True)
        verified=ws.Workspace.from_url(view.url)
        assert verified.name==view.name and verified.runset_settings.query==view.runset_settings.query
        assert axes(verified)==axes(view)
        print('Verified remote axes, filters and panels')
