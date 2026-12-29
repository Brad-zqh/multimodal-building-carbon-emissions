from pathlib import Path
import ast,csv,unittest
import numpy as np
from mf_gtnnwr.figures import concentration,upper_share
from mf_gtnnwr.colours import QuantileNorm,SignedQuantileNorm
ROOT=Path(__file__).resolve().parents[1]
class ReleaseChecks(unittest.TestCase):
    def test_concentration_known_values(self):
        x,y=concentration([1,1,2,4]);np.testing.assert_array_equal(x,[0,.25,.5,.75,1]);np.testing.assert_array_equal(y,[0,.125,.25,.5,1])
    def test_tail_uses_explicit_ceiling(self):
        n,v=upper_share([1,2,3,4,5],.25);self.assertEqual(n,2);self.assertAlmostEqual(v,.6)
    def test_invalid_emissions_are_rejected(self):
        for v in[[],[0,0],[1,np.nan],[-1,2]]:
            with self.assertRaises(ValueError):concentration(v)
    def test_equal_values_same_colour_rank(self):
        n=QuantileNorm([1,1,4,9]);self.assertEqual(float(n(1)),float(n([1,1])[0]))
    def test_signed_zero_stays_centre(self):self.assertEqual(float(SignedQuantileNorm([-3,-1,0,1,5])(0)),.5)
    def test_feature_dictionary_is_individual(self):
        with (ROOT/'metadata/feature_dictionary.csv').open(encoding='utf-8-sig') as source:
            rows=list(csv.DictReader(source))
        self.assertEqual(len(rows),234)
        self.assertEqual(len({r['feature_key']for r in rows}),234)
    def test_original_model_sources_parse(self):
        for name,fn in[('development_model.py','model_type'),('application_model.py','modules')]:
            tree=ast.parse((ROOT/'mf_gtnnwr'/name).read_text());self.assertTrue(any(isinstance(n,ast.FunctionDef)and n.name==fn for n in tree.body))
if __name__=='__main__':unittest.main()
