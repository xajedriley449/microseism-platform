"""Small separated DEV/A/B calendars for integration tests only."""
import pandas as pd
from ._base.synthetic import make_stage


def make_stages():
    stages=[]
    for name,seed,start in [('DEV',9,'2020-01-01'),('A',19,'2023-01-01'),('B',29,'2023-07-01')]:
        s=make_stage(name,seed)
        s.dates=pd.date_range(start,periods=len(s.dates)).strftime('%Y-%m-%d').to_numpy().astype(str)
        s.events['date']=s.dates[s.events.day_index.to_numpy(int)]
        stages.append(s)
    return stages
