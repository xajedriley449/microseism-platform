import csv,importlib.util,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[1]/"scripts/run_input_bandwidth_selection.py"
spec=importlib.util.spec_from_file_location("bandwidth_runner",SCRIPT);runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

class FinalizeOnlyTests(unittest.TestCase):
 def test_ordered_union_restval_bom_and_zero(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"x.csv";runner.write_summary_csv(p,[{"candidate":"A","zero":0,"seeds":"42,43,44"},{"candidate":"C+D","peak_f1":.25}]);raw=p.read_bytes();self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
   with p.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f));self.assertEqual(list(rows[0]),["candidate","zero","seeds","peak_f1"]);self.assertEqual(rows[0]["zero"],"0");self.assertEqual(rows[0]["peak_f1"],"NA");self.assertEqual(rows[1]["zero"],"NA");self.assertEqual(rows[0]["seeds"],"42,43,44")
 def test_finalize_source_has_pre_setup_dispatch_and_zero_compute_contract(self):
  text=SCRIPT.read_text(encoding="utf8");dispatch=text.rfind("finalize_only() if args.finalize_only else main()")
  self.assertGreater(dispatch,text.rfind("parser.parse_args()"));self.assertIn('"new_training_runs_this_finalize":0',text);self.assertIn('"optimizer_steps":0',text);self.assertIn('"forward_calls":0',text);self.assertIn('"kde_field_generations":0',text)
  # finalize-only函数体不得引用任何完整计算入口。
  body=text[text.index("def finalize_only():"):text.index("\ndef setup():")]
  for forbidden in ("setup(","load_or_train(","evaluate_group(","evaluate_kde_group(","predict_model(","kde_predictions(","evaluate_predictions(","make_model(","train_one("):
   self.assertNotIn(forbidden,body)
 def test_evaluation_module_hash_unchanged(self):
  self.assertEqual(runner.evaluation_impl_hash(),runner.EXPECTED_EVALUATION_SHA)

if __name__=="__main__":unittest.main()