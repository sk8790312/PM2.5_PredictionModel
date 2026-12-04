import unittest

from run_final import select


class FinalSelectionChecks(unittest.TestCase):
    def test_peak_improvement_requires_overall_guardrail(self):
        rows = []
        for model, rmse, rise in [('transformer', 25, 60), ('rise_x2', 25.2, 55),
                                  ('rise_x4', 26, 45), ('high_x2', 24, 59)]:
            rows.extend([dict(model=model, group='all', RMSE=rmse),
                         dict(model=model, group='large_rise', MAE=rise)])
        self.assertEqual(select(rows), 'rise_x2')

    def test_no_rise_evidence_retains_control(self):
        rows = [dict(model=name, group='all', RMSE=24 if name != 'transformer' else 25)
                for name in ('transformer', 'lstm', 'rise_x2', 'rise_x4', 'high_x2')]
        self.assertEqual(select(rows), 'transformer')
