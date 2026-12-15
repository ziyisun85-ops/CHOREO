import importlib.util
from pathlib import Path
import unittest


path=Path(__file__).resolve().parents[1]/"scripts/tools/report_transition_study.py"
spec=importlib.util.spec_from_file_location("transition_study_report",path)
report=importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class TransitionReportTest(unittest.TestCase):
    def test_planned_denominator_rejects_and_missing_prefixes(self):
        rows=[dict(trial_key="choreo|a|11",method="choreo",task_id="a",seed=11,
                   sequence_length=2,success=False,fall=False,failure_category="transition_or_tracking",
                   metrics={},boundaries=[dict(index=1,attempted=True,success=False,rejected=True)]),
              dict(trial_key="choreo|b|11",method="choreo",task_id="b",seed=11,
                   sequence_length=2,success=False,fall=True,failure_category="physical",
                   metrics={},boundaries=[dict(index=1,attempted=False,success=False)])]
        summary,episodes,boundaries,edges=report.tables(rows)
        row=next(r for r in summary if r["method"]=="choreo" and r["length"]==2)
        self.assertEqual(row["planned"],500)
        self.assertEqual(row["completed"],2)
        self.assertEqual(row["transitions_attempted"],1)
        self.assertEqual(row["transitions_rejected"],1)
        self.assertEqual(row["transitions_not_reached"],1)
        self.assertEqual(row["FR_pct"],.2)
        self.assertEqual(row["FR_observed_pct"],50.)
        self.assertEqual(row["SSR_observed_pct"],0.)
        self.assertIsNone(row["sequence_mpjpe_m"])
        self.assertIsNone(row["SSR_cluster_ci95_low_pct"])
        self.assertEqual(len(episodes),2)

    def test_fixed_sequence_cluster_interval(self):
        rows=[dict(task_id=f"t{i//5}",success=True) for i in range(500)]
        self.assertEqual(report.cluster_ci(rows),(1.,1.))


if __name__=="__main__":
    unittest.main()
