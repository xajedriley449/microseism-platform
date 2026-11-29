import unittest
import numpy as np
import torch

from fouryear_data import count_history_features, prior_recent_rate
from fouryear_model import EnergyConvLSTMCountHeadV2, energy_poisson_terms


class CountHeadV2Tests(unittest.TestCase):
    def sample_counts(self):
        counts=np.zeros((12,4,2,2),np.int16)
        for day in range(12):
            for level in range(4): counts[day,level,0,0]=day+level+1
        return counts

    def test_r1_r3_r7_are_from_raw_daily_counts(self):
        counts=self.sample_counts(); f=count_history_features(counts); i=8
        totals=counts.sum((2,3))
        expected=np.r_[totals[i-1],totals[i-3:i].sum(0)/3,totals[i-7:i].sum(0)/7]
        np.testing.assert_allclose(f[i],expected)

    def test_target_and_future_cannot_change_features_or_base(self):
        counts=self.sample_counts(); train=np.arange(0,6); i=8
        f1=count_history_features(counts)[i].copy();b1,m1=prior_recent_rate(counts,train)
        altered=counts.copy();altered[i:]+=100
        f2=count_history_features(altered)[i];b2,m2=prior_recent_rate(altered,train)
        np.testing.assert_array_equal(f1,f2);np.testing.assert_array_equal(b1[i],b2[i]);np.testing.assert_array_equal(m1,m2)

    def test_training_mean_only_uses_declared_training_days(self):
        counts=self.sample_counts();train=np.arange(0,6)
        _,means=prior_recent_rate(counts,train)
        expected=counts[train].sum((2,3)).mean(0)
        np.testing.assert_allclose(means,expected)

    def test_zero_delta_equals_base_and_zero_history_is_finite(self):
        area=np.array([[25,0],[10,5]],np.float32);model=EnergyConvLSTMCountHeadV2(2,area)
        sequence=torch.zeros(3,7,4,2,2);history=torch.zeros(3,12)
        base=torch.tensor([[.25,.5,.1,.01]]).repeat(3,1)
        mu,logp=model(sequence,history,base)
        torch.testing.assert_close(mu,base);self.assertTrue(torch.isfinite(mu).all())
        y=torch.zeros(3,4,2,2);count,position=energy_poisson_terms(mu,logp,y)
        self.assertTrue(torch.isfinite(count).all());self.assertTrue(torch.isfinite(position).all())


if __name__=="__main__":unittest.main()