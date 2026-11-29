"""不依赖GPU硬件的CUDA入口回归；模拟查询/选择，不冒充GPU训练验证。"""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from stage09_sixviews.run import configure_device

class DeviceTests(unittest.TestCase):
    def test_bare_cuda_becomes_index_zero(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),\
             patch('torch.cuda.set_device') as select,patch('torch.cuda.set_per_process_memory_fraction') as memory:
            device=configure_device('cuda',.8)
            self.assertEqual(device,torch.device('cuda:0'))
            select.assert_called_once_with(0);memory.assert_called_once_with(.8,device=0)

    def test_explicit_device_keeps_index(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=2),\
             patch('torch.cuda.set_device') as select,patch('torch.cuda.set_per_process_memory_fraction') as memory:
            self.assertEqual(configure_device('cuda:1',.75),torch.device('cuda:1'))
            select.assert_called_once_with(1);memory.assert_called_once_with(.75,device=1)

    def test_cpu_does_not_initialize_cuda(self):
        with patch('torch.cuda.is_available') as available,patch('torch.cuda.set_device') as select:
            self.assertEqual(configure_device('cpu',.8),torch.device('cpu'))
            available.assert_not_called();select.assert_not_called()

    def test_bad_index_fails_before_selection(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),\
             patch('torch.cuda.set_device') as select:
            with self.assertRaisesRegex(ValueError,'只看到1张'):configure_device('cuda:1',.8)
            select.assert_not_called()

    def test_no_cuda_has_clear_error(self):
        with patch('torch.cuda.is_available',return_value=False),patch('torch.cuda.set_device') as select:
            with self.assertRaisesRegex(RuntimeError,'未检测到CUDA'):configure_device('cuda',.8)
            select.assert_not_called()

if __name__=='__main__':unittest.main()
