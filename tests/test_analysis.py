import unittest
from analysis.phase_report import union_duration,category
from analysis.steady_report import request_flops

class AnalysisTests(unittest.TestCase):
    def test_overlap_union(self):
        self.assertEqual(union_duration([(8,12),(1,5),(2,3),(4,9),(15,16)]),12)
        self.assertEqual(union_duration([]),0)
    def test_low_rank_controller_is_not_expert_routing(self):
        self.assertEqual(category('_k_group_kernel'),'other_gemm_and_reduction')
        self.assertEqual(category('_k_group_tma_kernel'),'other_gemm_and_reduction')
    def test_native_fp8_attention_is_classified(self):
        self.assertEqual(category('_rel_attention_native_fp8_kernel'),'attention_core')
    def test_recurrent_flops_count(self):
        f=request_flops(2048,512)
        self.assertEqual((f['effective_layers'],f['local_layers'],f['full_layers']),(48,40,8))
        self.assertGreater(request_flops(32768,512)['total'],16*f['total']*.8)
